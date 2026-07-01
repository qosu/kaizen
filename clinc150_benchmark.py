#!/usr/bin/env python3
"""
CLINC150 continual-learning benchmark for KAIZEN.

Standard NLP-CL benchmark: CLINC150 (150 in-scope intents, generative intent detection).
Task split: 15 tasks × 10 intents, 5 train utterances + 3 test utterances per intent.
Format: Q="Classify intent: [utterance]" → A="[intent name with spaces]"

Tests TWO properties simultaneously:
  (1) CL forgetting: BWT/AA/Fgt across 15 sequential tasks
  (2) Semantic generalization: test utterances differ from training utterances → g-space
      routing must generalize across same-intent phrasings

Three conditions:
  KAIZEN     : per-utterance adapters + CLINC150-trained semantic head (g-space routing)
  SHARED     : single shared adapter, no regularization
  EWC-SHARED : single shared adapter + EWC (Kirkpatrick 2017, λ=1000)

Expected: KAIZEN BWT≈0 (structural isolation) > EWC BWT (regularization approx) > SHARED BWT.
Semantic generalization is KAIZEN-specific — SHARED/EWC generate from one adapter regardless.
"""
import collections, json, os, random, time
from pathlib import Path
import numpy as np
import faiss
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from tokenizers import Tokenizer
from huggingface_hub import hf_hub_download

from lora import KaizenWithLoRA, LoRAAdapter
from task_memory import TaskMemory
from eval_benchmark import (
    build_prompt_ids, clean_ids, generate, token_f1, BLOCK_SIZE, MAX_GEN,
)
from online_learner import (
    HF_TOKEN, HF_TOK_REPO, TOP_K, LORA_RANK, LORA_ALPHA,
    ATTEMPT_THRESHOLD, STORE_THRESHOLD, LOSS_EARLY_STOP, ONLINE_STEPS, ONLINE_LR,
    build_update_seq, online_update,
)
from forgetting_benchmark import cl_metrics
from ewc import EWC

# ── Config ───────────────────────────────────────────────────────────────────
N_TASKS      = 15       # sequential tasks
N_INTENTS    = 10       # intents per task (15 × 10 = 150 total)
N_TRAIN      = 5        # train utterances per intent
N_TEST       = 3        # test utterances per intent
LAMBDA_EWC   = 1000.0
SEED         = 42
OOS_IDX      = 42       # ClassLabel index for out-of-scope in clinc_oos dataset

KAIZEN_STORE = os.path.join(os.path.expanduser('~'), '.kaizen', 'clinc150_memory')
HEAD_PATH    = os.path.join(os.path.expanduser('~'), '.kaizen', 'clinc150_head.pt')
HEAD_DIM     = 128
HEAD_EPOCHS  = 300
HEAD_LR      = 1e-3
HEAD_TEMP    = 0.07

def _get_default_ckpt():
    from online_learner import HF_TOKEN
    from huggingface_hub import hf_hub_download
    return hf_hub_download('qoa/kaizen-42m', 'phase4_latest.pt', token=HF_TOKEN)

DEFAULT_CKPT = _get_default_ckpt()


# ── Semantic head ─────────────────────────────────────────────────────────────
class LinearHead(nn.Module):
    def __init__(self, d_in: int = 512, d_out: int = HEAD_DIM):
        super().__init__()
        self.proj = nn.Linear(d_in, d_out, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.proj(x), dim=-1)


def infonce_loss(emb_a: torch.Tensor, emb_b: torch.Tensor,
                 temp: float = HEAD_TEMP) -> torch.Tensor:
    """Bidirectional InfoNCE. emb_a, emb_b: [B, D] L2-normalized."""
    sim = emb_a @ emb_b.T / temp          # [B, B]
    labels = torch.arange(sim.shape[0])
    return (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels)) / 2


# ── Data loading ──────────────────────────────────────────────────────────────
def load_clinc150(seed: int = SEED):
    """Download CLINC150 and return structured tasks.

    Returns:
        tasks_train : list of N_TASKS lists, each = [(question, answer, intent_name)]
        tasks_test  : same structure for test utterances
        intent_names: sorted list of 150 in-scope intent name strings
    """
    rng = random.Random(seed)
    ds  = load_dataset('clinc_oos', 'plus')
    label_names = ds['train'].features['intent'].names   # 151 entries, oos at OOS_IDX

    # Group utterances by in-scope intent
    by_intent_train = collections.defaultdict(list)
    by_intent_test  = collections.defaultdict(list)

    for split, store in [('train', by_intent_train), ('test', by_intent_test)]:
        for row in ds[split]:
            if row['intent'] == OOS_IDX:
                continue
            name = label_names[row['intent']]
            store[name].append(row['text'])

    # Sort deterministically → 150 in-scope intents
    in_scope = sorted(by_intent_train.keys())
    assert len(in_scope) == 150, f'Expected 150 in-scope intents, got {len(in_scope)}'

    # Split into N_TASKS × N_INTENTS groups
    assert N_TASKS * N_INTENTS == 150

    tasks_train = []
    tasks_test  = []

    for t in range(N_TASKS):
        grp = in_scope[t * N_INTENTS : (t + 1) * N_INTENTS]
        tr_rows = []
        te_rows = []
        for intent_name in grp:
            answer = intent_name.replace('_', ' ')   # generation target
            tr_utts = by_intent_train[intent_name][:]
            te_utts = by_intent_test.get(intent_name, [])[:]
            rng.shuffle(tr_utts)
            rng.shuffle(te_utts)
            for utt in tr_utts[:N_TRAIN]:
                tr_rows.append((f'Classify intent: {utt}', answer, intent_name))
            for utt in te_utts[:N_TEST]:
                te_rows.append((f'Classify intent: {utt}', answer, intent_name))
        tasks_train.append(tr_rows)
        tasks_test.append(te_rows)

    return tasks_train, tasks_test, in_scope


# ── Embedding ─────────────────────────────────────────────────────────────────
def embed_questions(model: KaizenWithLoRA, tokenizer,
                    questions: list) -> torch.Tensor:
    """Embed list of question strings via model.embed_task. Returns [N, 512]."""
    vecs = []
    with torch.no_grad():
        for q in questions:
            pids = build_prompt_ids(tokenizer, q)[:BLOCK_SIZE - MAX_GEN]
            x    = torch.tensor([pids], dtype=torch.long)
            vecs.append(model.embed_task(x, adapter=None))   # [512]
    return torch.stack(vecs)   # [N, 512]


# ── Head training ─────────────────────────────────────────────────────────────
def build_intent_pairs(embs: torch.Tensor,
                       intent_ids: list) -> tuple:
    """All (anchor, positive) pairs where anchor and positive share intent.

    Args:
        embs:       [N, 512] raw embeddings
        intent_ids: [N] integer intent id per embedding (0-indexed over all intents)

    Returns:
        anchors:   [M, 512]
        positives: [M, 512]
    """
    by_intent = collections.defaultdict(list)
    for i, iid in enumerate(intent_ids):
        by_intent[iid].append(i)

    anchors, positives = [], []
    for idxs in by_intent.values():
        for i in range(len(idxs)):
            for j in range(i + 1, len(idxs)):
                anchors.append(embs[idxs[i]])
                positives.append(embs[idxs[j]])

    if not anchors:
        raise RuntimeError('No same-intent pairs found — check intent_ids')

    return torch.stack(anchors), torch.stack(positives)


def train_head(anchors: torch.Tensor, positives: torch.Tensor) -> LinearHead:
    """Train InfoNCE linear head from (anchor, positive) pairs."""
    head      = LinearHead()
    optimizer = torch.optim.Adam(head.parameters(), lr=HEAD_LR)
    N         = anchors.shape[0]

    print(f'  Head training: {N} same-intent pairs, {HEAD_EPOCHS} epochs...')
    for ep in range(HEAD_EPOCHS):
        perm      = torch.randperm(N)
        a_s, p_s  = anchors[perm], positives[perm]
        optimizer.zero_grad()
        loss = infonce_loss(head(a_s), head(p_s))
        loss.backward()
        optimizer.step()
        if (ep + 1) % 100 == 0:
            print(f'    epoch {ep+1}/{HEAD_EPOCHS}  loss={loss.item():.4f}')

    return head


def calibrate_tau(head: LinearHead, embs: torch.Tensor,
                  intent_ids: list) -> float:
    """τ = midpoint of (same-intent max dist, cross-intent min dist) in g-space."""
    rng_cal = random.Random(0)
    by_intent = collections.defaultdict(list)
    for i, iid in enumerate(intent_ids):
        by_intent[iid].append(i)
    intent_list = list(by_intent.items())

    with torch.no_grad():
        g = head(embs)   # [N, 128] L2-normalized

    same_max   = 0.0
    cross_min  = float('inf')

    # Same-intent max distance
    for iid, idxs in intent_list:
        gi = g[idxs]
        for a in range(len(gi)):
            for b in range(a + 1, len(gi)):
                d = ((gi[a] - gi[b]) ** 2).sum().item()
                same_max = max(same_max, d)

    # Cross-intent min distance (sampled)
    for _ in range(1000):
        (iid1, idxs1), (iid2, idxs2) = rng_cal.sample(intent_list, 2)
        d = ((g[rng_cal.choice(idxs1)] - g[rng_cal.choice(idxs2)]) ** 2).sum().item()
        cross_min = min(cross_min, d)

    tau = (same_max + cross_min) / 2
    overlap = same_max >= cross_min
    print(f'  Calibration: same_max={same_max:.4f}  cross_min={cross_min:.4f}'
          f'  τ={tau:.4f}  overlap={overlap}')
    if overlap:
        print('  WARNING: intents not perfectly separable in g-space — '
              'expect some routing errors')
    return tau


# ── G-space index ─────────────────────────────────────────────────────────────
def build_g_index(head: LinearHead, memory: TaskMemory) -> faiss.IndexFlatL2:
    g_idx = faiss.IndexFlatL2(HEAD_DIM)
    n = len(memory)
    if n == 0:
        return g_idx
    vecs = []
    with torch.no_grad():
        for i in range(n):
            raw = torch.tensor(memory.index.reconstruct(i)).unsqueeze(0)
            vecs.append(head(raw).squeeze(0).numpy())
    g_idx.add(np.stack(vecs).astype('float32'))
    return g_idx


def add_to_g_index(head: LinearHead, raw_emb: torch.Tensor,
                   g_index: faiss.IndexFlatL2) -> None:
    """Incremental update: add one new embedding to existing g_index."""
    with torch.no_grad():
        g = head(raw_emb.unsqueeze(0)).squeeze(0).numpy().astype('float32')
    g_index.add(g.reshape(1, -1))


def retrieve_by_g(raw_emb: torch.Tensor, head: LinearHead,
                  g_index: faiss.IndexFlatL2, memory: TaskMemory,
                  tau: float) -> tuple:
    """Return (adapter|None, g_dist). None when g_dist > τ."""
    if g_index.ntotal == 0:
        return None, float('inf')
    with torch.no_grad():
        g = head(raw_emb.unsqueeze(0)).numpy().astype('float32')
    D, I = g_index.search(g, 1)
    g_dist = float(D[0, 0])
    if g_dist > tau:
        return None, g_dist
    path  = memory._adapter_path(int(I[0, 0]))
    ckpt  = torch.load(path, map_location='cpu', weights_only=True)
    adp   = LoRAAdapter(memory.N_LAYERS, memory.DIM, memory.RANK, memory.ALPHA)
    adp.load_state_dict(ckpt['state_dict'])
    return adp, g_dist


# ── Evaluation ────────────────────────────────────────────────────────────────
@torch.no_grad()
def eval_task(model, tokenizer, task_rows,
              memory=None, head=None, g_index=None, tau=None,
              shared_adapter=None) -> float:
    """Mean token-F1 on test rows.

    KAIZEN:  memory + head + g_index + tau (g-space retrieval on TEST utterances)
    SHARED/EWC: shared_adapter (single adapter regardless of utterance)
    """
    f1_sum = 0.0
    for question, answer, _ in task_rows:
        prompt_ids = build_prompt_ids(tokenizer, question)[:BLOCK_SIZE - MAX_GEN]
        ref_ids    = clean_ids(tokenizer, answer)

        if memory is not None:
            x       = torch.tensor([prompt_ids], dtype=torch.long)
            raw_emb = model.embed_task(x, adapter=None)
            adapter, _ = retrieve_by_g(raw_emb, head, g_index, memory, tau)
        else:
            adapter = shared_adapter

        gen_ids = generate(model, tokenizer, prompt_ids, adapter=adapter)
        f1_sum += token_f1(gen_ids, ref_ids)

    return f1_sum / max(len(task_rows), 1)


# ── Training loops ────────────────────────────────────────────────────────────
def kaizen_train_task(model, tokenizer, memory, task_rows,
                      head, g_index, tau) -> tuple:
    """Train KAIZEN on one task; returns (n_stored, updated_g_index).

    g_index is updated incrementally (no full rebuild per example).
    """
    n_stored = 0
    for question, answer, _ in task_rows:
        prompt_ids = build_prompt_ids(tokenizer, question)[:BLOCK_SIZE - MAX_GEN]
        ref_ids    = clean_ids(tokenizer, answer)
        x          = torch.tensor([prompt_ids], dtype=torch.long)

        with torch.no_grad():
            raw_emb = model.embed_task(x, adapter=None)

        existing, _ = retrieve_by_g(raw_emb, head, g_index, memory, tau)

        if existing is not None:
            with torch.no_grad():
                gen_ids = generate(model, tokenizer, prompt_ids, adapter=existing)
            if token_f1(gen_ids, ref_ids) >= ATTEMPT_THRESHOLD:
                continue

        new_adp = LoRAAdapter(model.N_LAYERS, model.D_MODEL, LORA_RANK, LORA_ALPHA)
        if existing is not None:
            new_adp.load_state_dict(existing.state_dict())

        x_upd, y_upd = build_update_seq(tokenizer, question, answer)
        online_update(model, new_adp, x_upd, y_upd)

        with torch.no_grad():
            post_gen = generate(model, tokenizer, prompt_ids, adapter=new_adp)
        if token_f1(post_gen, ref_ids) >= STORE_THRESHOLD:
            memory.add(raw_emb, new_adp, {'q': question[:60]})
            add_to_g_index(head, raw_emb, g_index)
            n_stored += 1

    return n_stored, g_index


def shared_train_task(model, tokenizer, shared_adapter, task_rows) -> None:
    for question, answer, _ in task_rows:
        prompt_ids = build_prompt_ids(tokenizer, question)[:BLOCK_SIZE - MAX_GEN]
        ref_ids    = clean_ids(tokenizer, answer)
        with torch.no_grad():
            gen_ids = generate(model, tokenizer, prompt_ids, adapter=shared_adapter)
        if token_f1(gen_ids, ref_ids) >= ATTEMPT_THRESHOLD:
            continue
        x_upd, y_upd = build_update_seq(tokenizer, question, answer)
        online_update(model, shared_adapter, x_upd, y_upd)


def ewc_online_update_fn(model, adapter, x, y, ewc: EWC) -> float:
    for p in model.parameters():
        p.requires_grad_(False)
    for p in adapter.parameters():
        p.requires_grad_(True)
    optimizer = torch.optim.Adam(adapter.parameters(), lr=ONLINE_LR)
    last_task_loss = float('inf')
    for _ in range(ONLINE_STEPS):
        optimizer.zero_grad()
        _, task_loss = model(x, targets=y, adapter=adapter)
        total_loss = task_loss + ewc.penalty(adapter)
        total_loss.backward()
        optimizer.step()
        last_task_loss = task_loss.item()
        if last_task_loss < LOSS_EARLY_STOP:
            break
    return last_task_loss


def ewc_train_task(model, tokenizer, shared_adapter, task_rows, ewc: EWC) -> None:
    for question, answer, _ in task_rows:
        prompt_ids = build_prompt_ids(tokenizer, question)[:BLOCK_SIZE - MAX_GEN]
        ref_ids    = clean_ids(tokenizer, answer)
        with torch.no_grad():
            gen_ids = generate(model, tokenizer, prompt_ids, adapter=shared_adapter)
        if token_f1(gen_ids, ref_ids) >= ATTEMPT_THRESHOLD:
            continue
        x_upd, y_upd = build_update_seq(tokenizer, question, answer)
        ewc_online_update_fn(model, shared_adapter, x_upd, y_upd, ewc)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    t0 = time.time()
    print('CLINC150 three-way continual-learning benchmark')
    print(f'{N_TASKS} tasks × {N_INTENTS} intents × {N_TRAIN} train + {N_TEST} test utterances')
    print('=' * 70)

    # Tokenizer + model
    tok_file  = hf_hub_download(HF_TOK_REPO, 'tokenizer.json',
                                 token=HF_TOKEN, cache_dir=None)
    tokenizer = Tokenizer.from_file(tok_file)
    model     = KaizenWithLoRA()
    model.load_base(DEFAULT_CKPT)
    model.eval()
    print(f'Model loaded ({time.time()-t0:.0f}s)')

    # Data
    print('Loading CLINC150...')
    tasks_train, tasks_test, intent_names = load_clinc150()
    print(f'  {sum(len(t) for t in tasks_train)} train rows, '
          f'{sum(len(t) for t in tasks_test)} test rows')
    print(f'  Task 1 intents: {[r[2] for r in tasks_train[0][::5]]}')

    # Embed all training utterances for head training
    print(f'Embedding {N_TRAIN*N_INTENTS*N_TASKS} train utterances for head training...')
    all_qs = [row[0] for task in tasks_train for row in task]
    all_inames = [row[2] for task in tasks_train for row in task]
    intent_to_id = {n: i for i, n in enumerate(intent_names)}
    all_iids = [intent_to_id[n] for n in all_inames]

    t_emb = time.time()
    all_embs = embed_questions(model, tokenizer, all_qs)   # [750, 512]
    print(f'  Embedding done ({time.time()-t_emb:.0f}s)')

    # Train semantic head
    print('Training CLINC150 semantic head (InfoNCE on same-intent pairs)...')
    anchors, positives = build_intent_pairs(all_embs, all_iids)
    head = train_head(anchors, positives)
    tau  = calibrate_tau(head, all_embs, all_iids)
    torch.save(head.state_dict(), HEAD_PATH)
    head.eval()
    print(f'  Head saved to {HEAD_PATH}')

    # ── KAIZEN ──────────────────────────────────────────────────────────────
    print(f'\n── KAIZEN (per-utterance adapters + g-space semantic routing) ──')
    memory  = TaskMemory(KAIZEN_STORE, top_k=TOP_K)
    g_index = faiss.IndexFlatL2(HEAD_DIM)   # starts empty
    R_k = [[0.0] * N_TASKS for _ in range(N_TASKS)]
    for j in range(N_TASKS):
        n_stored, g_index = kaizen_train_task(
            model, tokenizer, memory, tasks_train[j], head, g_index, tau
        )
        # Rebuild g_index after task j to pick up all stored adapters
        g_index = build_g_index(head, memory)
        for i in range(j + 1):
            R_k[j][i] = eval_task(
                model, tokenizer, tasks_test[i],
                memory=memory, head=head, g_index=g_index, tau=tau
            )
        row = ' '.join(f'T{i+1}={R_k[j][i]:.3f}' for i in range(j + 1))
        print(f'  task {j+1:2d}: +{n_stored:2d} stored  mem={len(memory):3d} | {row}')
    kaizen_aa, kaizen_bwt, kaizen_fgt = cl_metrics(R_k, N_TASKS)
    print(f'  → AA={kaizen_aa:.4f}  BWT={kaizen_bwt:+.4f}  Fgt={kaizen_fgt:.4f}'
          f'  mem={len(memory)}  elapsed={time.time()-t0:.0f}s')

    # ── SHARED ──────────────────────────────────────────────────────────────
    print(f'\n── SHARED (single adapter, no regularization) ──')
    shared = LoRAAdapter(model.N_LAYERS, model.D_MODEL, LORA_RANK, LORA_ALPHA)
    R_s = [[0.0] * N_TASKS for _ in range(N_TASKS)]
    for j in range(N_TASKS):
        shared_train_task(model, tokenizer, shared, tasks_train[j])
        for i in range(j + 1):
            R_s[j][i] = eval_task(
                model, tokenizer, tasks_test[i], shared_adapter=shared
            )
        row = ' '.join(f'T{i+1}={R_s[j][i]:.3f}' for i in range(j + 1))
        print(f'  task {j+1:2d}: | {row}')
    shared_aa, shared_bwt, shared_fgt = cl_metrics(R_s, N_TASKS)
    print(f'  → AA={shared_aa:.4f}  BWT={shared_bwt:+.4f}  Fgt={shared_fgt:.4f}'
          f'  elapsed={time.time()-t0:.0f}s')

    # ── EWC-SHARED ──────────────────────────────────────────────────────────
    print(f'\n── EWC-SHARED (single adapter + EWC λ={LAMBDA_EWC:.0f}) ──')
    ewc        = EWC(lambda_ewc=LAMBDA_EWC)
    shared_ewc = LoRAAdapter(model.N_LAYERS, model.D_MODEL, LORA_RANK, LORA_ALPHA)
    R_e = [[0.0] * N_TASKS for _ in range(N_TASKS)]
    for j in range(N_TASKS):
        ewc_train_task(model, tokenizer, shared_ewc, tasks_train[j], ewc)
        for i in range(j + 1):
            R_e[j][i] = eval_task(
                model, tokenizer, tasks_test[i], shared_adapter=shared_ewc
            )
        fisher_norm = ewc.update(model, shared_ewc, tasks_train[j], tokenizer)
        row = ' '.join(f'T{i+1}={R_e[j][i]:.3f}' for i in range(j + 1))
        print(f'  task {j+1:2d}: Fisher={fisher_norm:.2f} | {row}')
    ewc_aa, ewc_bwt, ewc_fgt = cl_metrics(R_e, N_TASKS)
    print(f'  → AA={ewc_aa:.4f}  BWT={ewc_bwt:+.4f}  Fgt={ewc_fgt:.4f}'
          f'  elapsed={time.time()-t0:.0f}s')

    # ── Summary ──────────────────────────────────────────────────────────────
    print()
    print('=' * 70)
    print(f'{"Condition":28s}  {"AA":>8s}  {"BWT":>8s}  {"Fgt":>8s}')
    print('-' * 58)
    print(f'{"KAIZEN + g-space routing":28s}  {kaizen_aa:8.4f}  {kaizen_bwt:+8.4f}'
          f'  {kaizen_fgt:8.4f}')
    print(f'{"EWC-SHARED λ=1000":28s}  {ewc_aa:8.4f}  {ewc_bwt:+8.4f}'
          f'  {ewc_fgt:8.4f}')
    print(f'{"SHARED adapter":28s}  {shared_aa:8.4f}  {shared_bwt:+8.4f}'
          f'  {shared_fgt:8.4f}')
    print()

    cl_ordering = kaizen_bwt > ewc_bwt > shared_bwt
    print(f'CL ordering confirmed (K > EWC > Shared): {cl_ordering}')
    print(f'  KAIZEN BWT={kaizen_bwt:+.4f}  EWC BWT={ewc_bwt:+.4f}'
          f'  SHARED BWT={shared_bwt:+.4f}')
    print(f'Note: KAIZEN AA measures semantic generalization (test ≠ train utterances).')
    print(f'Total runtime: {time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()
