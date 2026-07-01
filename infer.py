#!/usr/bin/env python3
"""
infer.py — Phase 7 inference CLI (upgraded from Phase 5/6).

SEMANTIC EPISODIC RECALL:
  Phase 7 upgrade: retrieval uses g-space (LinearHead 512→128, τ=0.6162)
  instead of raw-embedding FAISS. This recovers adapters for paraphrase
  phrasings of memorized questions (recall@1=1.0000 on held-out paraphrases).

  Phase 5/6 raw retrieval: correct only for exact-same-token questions (F1≈0.99
  on exact repeats; F1=0.00 on paraphrases — 0/50 adapters retrieved).
  Phase 7 g-space retrieval: correct for both exact and paraphrase questions
  (F1=0.00→0.6625 on paraphrase tasks; exact-match F1 unchanged at 1.0000).

  Still NOT zero-shot generalisation. Memorized = in phase5_memory (or --store-dir).
  Unseen tasks: g_dist > τ → no adapter → base model likely echoes → ABSTAIN.

Modes:
  Recall only:
    python3 infer.py --question "Who wrote Romeo and Juliet?"

  Recall + report F1 against ground truth:
    python3 infer.py --question "..." --answer "William Shakespeare"

  Recall, and if not memorized, online-update + store (MUTATES --store-dir):
    python3 infer.py --question "..." --answer "..." --learn

  --learn defaults to --store-dir=phase5_memory, the validated 50-task store
  used by run_phase5.py. Pass --store-dir to a scratch directory to avoid
  mutating it.
"""
import argparse
import os
import faiss
import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from huggingface_hub import hf_hub_download

from lora import KaizenWithLoRA, LoRAAdapter
from task_memory import TaskMemory
from eval_benchmark import (
    build_prompt_ids, clean_ids, generate, token_f1, BLOCK_SIZE, MAX_GEN,
)
from online_learner import (
    HF_TOKEN, HF_TOK_REPO, STORE_DIR, TOP_K,
    LORA_RANK, LORA_ALPHA, ATTEMPT_THRESHOLD, STORE_THRESHOLD,
    build_update_seq, online_update,
)
from curiosity import decide, raw_nearest_dist, ANSWER, ABSTAIN, ABSTENTION_MESSAGE

def _get_default_ckpt():
    for name in ('phase4_latest.pt', 'phase3_latest.pt', 'phase2_latest.pt'):
        try:
            return hf_hub_download('qoa/kaizen-42m', name, token=HF_TOKEN)
        except Exception:
            continue
    raise RuntimeError('No checkpoint found in qoa/kaizen-42m')

DEFAULT_CKPT = None  # resolved lazily via _get_default_ckpt()

SEMANTIC_HEAD_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'semantic_head.pt')
_G_DIM = 128
_G_TAU = 0.6162   # calibrated in semantic_memory.py: same-task max=0.2429, cross-task min=0.9896


class _LinearHead(torch.nn.Module):
    """Production semantic projection head — must match architecture in semantic_memory.py."""
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(512, _G_DIM, bias=True)

    def forward(self, x):
        return F.normalize(self.proj(x), dim=-1)


def _rebuild_g_index(memory: TaskMemory, head: _LinearHead) -> faiss.IndexFlatL2:
    """Build g-space FAISS index from all raw embeddings currently in memory."""
    g_idx = faiss.IndexFlatL2(_G_DIM)
    n = len(memory)
    if n == 0:
        return g_idx
    vecs = []
    with torch.no_grad():
        for i in range(n):
            raw = torch.tensor(memory.index.reconstruct(i)).unsqueeze(0)  # [1, 512]
            g   = head(raw).squeeze(0).numpy()                             # [128]
            vecs.append(g)
    g_idx.add(np.stack(vecs).astype('float32'))
    return g_idx


def _load_semantic_head(memory: TaskMemory):
    """Load semantic head + build g-space index. Returns (head, g_index).

    If semantic_head.pt is absent (fresh install without Phase 7 training),
    returns (None, None) — caller falls back to raw-embedding retrieval.
    """
    if not os.path.exists(SEMANTIC_HEAD_PATH):
        return None, None
    head = _LinearHead()
    head.load_state_dict(torch.load(SEMANTIC_HEAD_PATH, map_location='cpu'))
    head.eval()
    return head, _rebuild_g_index(memory, head)


def _retrieve_by_g(raw_emb: torch.Tensor, head, g_index,
                   memory: TaskMemory):
    """Retrieve adapter via g-space proximity. Returns (adapter_or_None, g_dist).

    raw_emb: [512] 1D tensor (output of model.embed_task).
    Falls back to raw memory.retrieve_merged if head/g_index unavailable.
    """
    if head is None or g_index is None or g_index.ntotal == 0:
        # Graceful degradation to Phase 5/6 raw retrieval
        return memory.retrieve_merged(raw_emb), float('inf')

    with torch.no_grad():
        g = head(raw_emb.unsqueeze(0)).numpy().astype('float32')  # [1, 128]
    D, I = g_index.search(g, 1)
    g_dist = float(D[0, 0])

    if g_dist > _G_TAU:
        return None, g_dist

    path = memory._adapter_path(int(I[0, 0]))
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    adapter = LoRAAdapter(memory.N_LAYERS, memory.DIM, memory.RANK, memory.ALPHA)
    adapter.load_state_dict(ckpt['state_dict'])
    return adapter, g_dist


def main():
    p = argparse.ArgumentParser(description='Phase 7 semantic episodic-recall inference')
    p.add_argument('--question', required=True)
    p.add_argument('--answer', default=None,
                   help='ground truth (enables F1 reporting; required for --learn)')
    p.add_argument('--ckpt', default=None, help='Local .pt path; auto-downloads phase4_latest.pt if omitted')
    p.add_argument('--store-dir', default=STORE_DIR)
    p.add_argument('--learn', action='store_true',
                   help='if not memorized, online-update + store adapter '
                        'in --store-dir (MUTATES the store)')
    args = p.parse_args()

    if args.learn and not args.answer:
        p.error('--learn requires --answer')

    tok_file = hf_hub_download(HF_TOK_REPO, 'tokenizer.json',
                                token=HF_TOKEN, cache_dir=None)
    tokenizer = Tokenizer.from_file(tok_file)

    model = KaizenWithLoRA()
    ckpt_path = args.ckpt or _get_default_ckpt()
    model.load_base(ckpt_path)
    model.eval()

    memory = TaskMemory(args.store_dir, top_k=TOP_K)
    head, g_index = _load_semantic_head(memory)

    # Canonical prompt — IDENTICAL format to embed/train/eval (see .invariants.md)
    prompt_ids = build_prompt_ids(tokenizer, args.question)[:BLOCK_SIZE - MAX_GEN]
    x_prompt   = torch.tensor([prompt_ids], dtype=torch.long)

    task_emb = model.embed_task(x_prompt, adapter=None)  # unperturbed key [512]

    adapter, g_dist = _retrieve_by_g(task_emb, head, g_index, memory)
    recalled = adapter is not None

    with torch.no_grad():
        gen_ids = generate(model, tokenizer, prompt_ids, adapter=adapter)

    # Phase 6.1 — metacognitive abstention.
    # raw_d = raw nearest squared-L2 dist (for is_exact_known exact-dup check).
    # g_dist = g-space dist used for adapter retrieval routing.
    # is_echo fires when base model degenerately echoes question (its "I don't know").
    raw_d   = raw_nearest_dist(memory, task_emb)
    verdict = decide(raw_d, gen_ids, tokenizer, args.question)
    answer_text = ABSTENTION_MESSAGE if verdict == ABSTAIN else tokenizer.decode(gen_ids)

    print(f'recalled (memory hit): {recalled}')
    print(f'curiosity: {verdict} (raw_d={raw_d:.4f}, g_dist={g_dist:.4f})')
    print(f'answer: {answer_text}')

    if args.answer:
        ref_ids = clean_ids(tokenizer, args.answer)
        score   = token_f1(gen_ids, ref_ids)
        print(f'F1 vs ground truth: {score:.4f}')

        if args.learn:
            if score >= ATTEMPT_THRESHOLD:
                print('--learn skipped: already memorized '
                      f'(F1 {score:.4f} >= ATTEMPT_THRESHOLD {ATTEMPT_THRESHOLD})')
            else:
                new_adapter = LoRAAdapter(model.N_LAYERS, model.D_MODEL,
                                           LORA_RANK, LORA_ALPHA)
                if adapter is not None:
                    new_adapter.load_state_dict(adapter.state_dict())

                x_upd, y_upd = build_update_seq(tokenizer, args.question, args.answer)
                loss = online_update(model, new_adapter, x_upd, y_upd)

                with torch.no_grad():
                    post_gen_ids = generate(model, tokenizer, prompt_ids, adapter=new_adapter)
                post_score = token_f1(post_gen_ids, ref_ids)
                print(f'online update loss: {loss:.4f} | post-update F1: {post_score:.4f}')

                if post_score >= STORE_THRESHOLD:
                    task_id = memory.add(task_emb, new_adapter, {
                        'task_type':   'cli',
                        'question':    args.question[:100],
                        'pre_score':   score,
                        'post_score':  post_score,
                        'update_loss': loss,
                    })
                    memory.flush()
                    # Rebuild g-space index to include the newly stored adapter
                    if head is not None:
                        g_index = _rebuild_g_index(memory, head)
                    print(f'stored as task_id={task_id} in {args.store_dir} '
                          f'(memory size={len(memory)})')
                else:
                    print(f'NOT stored: post-update F1 {post_score:.4f} '
                          f'< STORE_THRESHOLD {STORE_THRESHOLD}')


if __name__ == '__main__':
    main()
