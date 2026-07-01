#!/usr/bin/env python3
"""
clinc150_er_benchmark.py — 5-way CL benchmark: adds Experience Replay baseline.

Conditions (all same seed, same data, same model — reviewer-grade comparison):
  KAIZEN     : per-utterance adapters + g-space semantic routing (parameter isolation)
  ER-K1      : single shared adapter + replay buffer K=1 utterance/intent/past-task
  ER-K5      : single shared adapter + replay buffer K=5 utterances/intent/past-task (full)
  EWC-SHARED : single shared adapter + EWC regularization λ=1000
  SHARED     : single shared adapter, no regularization, no replay (reference)

Memory footprint at task 15 (14 past tasks × 10 intents):
  KAIZEN  : ~493 adapters × 8K params ≈ 4MB adapter weights (no raw data stored)
  ER-K1   : 140 raw utterances (trivial text — but raw training data retained)
  ER-K5   : 700 raw utterances (trivial text — but raw training data retained)
  EWC/SHR : 0 buffer (single shared adapter params only)

Key research question: can ER (with raw-data buffer) match or exceed KAIZEN's
zero-forgetting + AA? Outcome determines whether privacy-preserving structural
isolation outperforms data-retaining replay.
"""
import random, sys, time
import faiss
import torch
from tokenizers import Tokenizer
from huggingface_hub import hf_hub_download

from lora import KaizenWithLoRA, LoRAAdapter
from task_memory import TaskMemory
from eval_benchmark import (
    build_prompt_ids, clean_ids, generate, token_f1, BLOCK_SIZE, MAX_GEN,
)
from online_learner import (
    HF_TOKEN, HF_TOK_REPO, TOP_K, LORA_RANK, LORA_ALPHA,
    ATTEMPT_THRESHOLD, LOSS_EARLY_STOP, ONLINE_STEPS, ONLINE_LR,
    build_update_seq, online_update,
)
from forgetting_benchmark import cl_metrics
from ewc import EWC

# Import all shared logic — main() never runs because of __name__ guard in source
from clinc150_benchmark import (
    load_clinc150, embed_questions, build_intent_pairs,
    train_head, calibrate_tau, build_g_index,
    eval_task, kaizen_train_task, shared_train_task, ewc_train_task,
    N_TASKS, N_INTENTS, N_TRAIN, N_TEST, SEED, LAMBDA_EWC,
    HEAD_DIM, DEFAULT_CKPT,
)

# Separate KAIZEN store — clinc150_benchmark.py's clinc150_memory left intact
KAIZEN_STORE_ER = os.path.join(os.path.expanduser('~'), '.kaizen', 'clinc150_er_memory')


# ── ER functions ──────────────────────────────────────────────────────────────

def er_train_task(model, tokenizer, adapter: LoRAAdapter,
                  task_rows: list, replay_buffer: list,
                  rng: random.Random) -> None:
    """Single-pass interleaved training on shuffle(current_task + replay_buffer).

    Interleaving prevents catastrophic sequential overwriting: neither current
    nor replay dominates the gradient stream.
    ATTEMPT_THRESHOLD skip applied identically to SHARED baseline.
    """
    combined = list(task_rows) + list(replay_buffer)
    rng.shuffle(combined)
    for question, answer, _ in combined:
        prompt_ids = build_prompt_ids(tokenizer, question)[:BLOCK_SIZE - MAX_GEN]
        ref_ids    = clean_ids(tokenizer, answer)
        with torch.no_grad():
            gen_ids = generate(model, tokenizer, prompt_ids, adapter=adapter)
        if token_f1(gen_ids, ref_ids) >= ATTEMPT_THRESHOLD:
            continue
        x_upd, y_upd = build_update_seq(tokenizer, question, answer)
        online_update(model, adapter, x_upd, y_upd)


def update_replay_buffer(replay_buffer: list, task_rows: list, K: int) -> list:
    """After training task j, add K utterances per intent to replay buffer.

    Buffer updated AFTER training — ensures task j's adapatation is complete
    before its samples become replay material for task j+1.
    Takes first K per intent (deterministic given fixed SEED in load_clinc150).
    """
    by_intent: dict = {}
    for q, a, intent in task_rows:
        by_intent.setdefault(intent, []).append((q, a, intent))
    new_samples: list = []
    for samples in by_intent.values():
        new_samples.extend(samples[:K])
    return replay_buffer + new_samples


def run_er(model, tokenizer, tasks_train: list, tasks_test: list,
           K: int, t0: float) -> tuple:
    """Run one ER condition. Returns (AA, BWT, Fgt, final_buffer_len)."""
    label = f'ER-K{K} (replay K={K}/intent/past-task)'
    print(f'\n── {label} ──')
    adapter        = LoRAAdapter(model.N_LAYERS, model.D_MODEL, LORA_RANK, LORA_ALPHA)
    replay_buffer  = []
    rng            = random.Random(SEED + K)   # deterministic, distinct per K
    R = [[0.0] * N_TASKS for _ in range(N_TASKS)]

    for j in range(N_TASKS):
        er_train_task(model, tokenizer, adapter,
                      tasks_train[j], replay_buffer, rng)
        for i in range(j + 1):
            R[j][i] = eval_task(
                model, tokenizer, tasks_test[i], shared_adapter=adapter
            )
        # Update buffer AFTER eval (eval is read-only, no state change)
        replay_buffer = update_replay_buffer(replay_buffer, tasks_train[j], K)
        row = ' '.join(f'T{i+1}={R[j][i]:.3f}' for i in range(j + 1))
        print(f'  task {j+1:2d}: buf={len(replay_buffer):4d} | {row}')

    aa, bwt, fgt = cl_metrics(R, N_TASKS)
    print(f'  → AA={aa:.4f}  BWT={bwt:+.4f}  Fgt={fgt:.4f}'
          f'  buf={len(replay_buffer)}  elapsed={time.time()-t0:.0f}s')
    return aa, bwt, fgt, len(replay_buffer)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    t0 = time.time()
    print('CLINC150 5-way CL benchmark (KAIZEN + ER-K1 + ER-K5 + EWC + SHARED)')
    print(f'{N_TASKS} tasks × {N_INTENTS} intents × {N_TRAIN} train + {N_TEST} test')
    print('=' * 70)

    # ── Model + tokenizer ────────────────────────────────────────────────────
    tok_file  = hf_hub_download(HF_TOK_REPO, 'tokenizer.json',
                                 token=HF_TOKEN, cache_dir=None)
    tokenizer = Tokenizer.from_file(tok_file)
    model     = KaizenWithLoRA()
    model.load_base(DEFAULT_CKPT)
    model.eval()
    print(f'Model loaded ({time.time()-t0:.0f}s)')

    # ── Data ─────────────────────────────────────────────────────────────────
    print('Loading CLINC150...')
    tasks_train, tasks_test, intent_names = load_clinc150()
    print(f'  {sum(len(t) for t in tasks_train)} train / '
          f'{sum(len(t) for t in tasks_test)} test rows')

    # ── Semantic head (shared across all conditions) ──────────────────────────
    # Embed all training utterances once — reused for KAIZEN routing head
    print(f'Embedding {N_TRAIN*N_INTENTS*N_TASKS} train utterances for head...')
    all_qs     = [row[0] for task in tasks_train for row in task]
    all_inames = [row[2] for task in tasks_train for row in task]
    intent_to_id = {n: i for i, n in enumerate(intent_names)}
    all_iids   = [intent_to_id[n] for n in all_inames]
    all_embs   = embed_questions(model, tokenizer, all_qs)
    print(f'  Done ({time.time()-t0:.0f}s)')

    print('Training semantic head (InfoNCE on same-intent pairs)...')
    anchors, positives = build_intent_pairs(all_embs, all_iids)
    head = train_head(anchors, positives)
    tau  = calibrate_tau(head, all_embs, all_iids)
    head.eval()
    print(f'  τ={tau:.4f}  ({time.time()-t0:.0f}s)')

    # ── KAIZEN ───────────────────────────────────────────────────────────────
    print(f'\n── KAIZEN (per-utterance adapters + g-space routing) ──')
    memory  = TaskMemory(KAIZEN_STORE_ER, top_k=TOP_K)
    g_index = faiss.IndexFlatL2(HEAD_DIM)
    R_k = [[0.0] * N_TASKS for _ in range(N_TASKS)]
    for j in range(N_TASKS):
        n_stored, g_index = kaizen_train_task(
            model, tokenizer, memory, tasks_train[j], head, g_index, tau
        )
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

    # ── ER-K1 and ER-K5 ──────────────────────────────────────────────────────
    er1_aa, er1_bwt, er1_fgt, er1_buf = run_er(
        model, tokenizer, tasks_train, tasks_test, K=1, t0=t0
    )
    er5_aa, er5_bwt, er5_fgt, er5_buf = run_er(
        model, tokenizer, tasks_train, tasks_test, K=N_TRAIN, t0=t0
    )

    # ── EWC-SHARED ───────────────────────────────────────────────────────────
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

    # ── SHARED ───────────────────────────────────────────────────────────────
    print(f'\n── SHARED (single adapter, no regularization, no replay) ──')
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

    # ── Summary table ─────────────────────────────────────────────────────────
    print()
    print('=' * 70)
    print(f'{"Condition":32s}  {"AA":>8s}  {"BWT":>8s}  {"Fgt":>8s}  {"Memory":>12s}')
    print('-' * 70)
    print(f'{"KAIZEN + g-space":32s}  {kaizen_aa:8.4f}  {kaizen_bwt:+8.4f}'
          f'  {kaizen_fgt:8.4f}  {len(memory):>4d} adapters')
    print(f'{"ER-K1 (K=1/intent/task)":32s}  {er1_aa:8.4f}  {er1_bwt:+8.4f}'
          f'  {er1_fgt:8.4f}  {er1_buf:>4d} samples')
    print(f'{"ER-K5 (K=5, full replay)":32s}  {er5_aa:8.4f}  {er5_bwt:+8.4f}'
          f'  {er5_fgt:8.4f}  {er5_buf:>4d} samples')
    print(f'{"EWC-SHARED λ=1000":32s}  {ewc_aa:8.4f}  {ewc_bwt:+8.4f}'
          f'  {ewc_fgt:8.4f}  {"0 (no buffer)":>12s}')
    print(f'{"SHARED (no defense)":32s}  {shared_aa:8.4f}  {shared_bwt:+8.4f}'
          f'  {shared_fgt:8.4f}  {"0 (no buffer)":>12s}')
    print()

    # Ordering checks (for paper claims)
    kaizen_bwt_wins = (kaizen_bwt >= er1_bwt and kaizen_bwt >= er5_bwt
                       and kaizen_bwt >= ewc_bwt and kaizen_bwt >= shared_bwt)
    print(f'KAIZEN BWT ≥ all baselines: {kaizen_bwt_wins}')
    print(f'ER-K5 AA vs KAIZEN AA: {er5_aa:.4f} vs {kaizen_aa:.4f}'
          f'  → {"ER-K5 higher (discuss privacy tradeoff)" if er5_aa > kaizen_aa else "KAIZEN higher (structural isolation wins)"}')
    print(f'ER-K1 vs EWC (minimal-memory comparison): AA {er1_aa:.4f} vs {ewc_aa:.4f}'
          f'  BWT {er1_bwt:+.4f} vs {ewc_bwt:+.4f}')
    print(f'\nTotal runtime: {time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()
