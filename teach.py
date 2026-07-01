#!/usr/bin/env python3
"""
teach.py — reliable teach interface for KAIZEN.

Fixes over infer.py --learn:
  1. Fresh adapter always (no warm-start bias from wrong retrieved adapter)
  2. Pre-training tokenization audit with actionable warnings
  3. Auto-retry with 2× steps on first failure before giving up
  4. Diagnostic output on failure (what was generated vs expected)

Usage:
  python3 teach.py "question" "answer"
  python3 teach.py "question" "answer" --steps 400
  python3 teach.py "question" "answer" --store-dir ./my_store
"""
import argparse, re, sys, time
import torch
from tokenizers import Tokenizer
from huggingface_hub import hf_hub_download

from lora import KaizenWithLoRA, LoRAAdapter
from task_memory import TaskMemory
from eval_benchmark import build_prompt_ids, clean_ids, generate, token_f1, BLOCK_SIZE, MAX_GEN
from online_learner import (
    HF_TOKEN, HF_TOK_REPO, LORA_RANK, LORA_ALPHA, TOP_K,
    ONLINE_LR, LOSS_EARLY_STOP, STORE_THRESHOLD, ATTEMPT_THRESHOLD,
    build_update_seq,
)

def _get_default_ckpt():
    for name in ('phase4_latest.pt', 'phase3_latest.pt'):
        try:
            return hf_hub_download('qoa/kaizen-42m', name, token=HF_TOKEN)
        except Exception:
            continue
    raise RuntimeError('No checkpoint found in qoa/kaizen-42m')

DEFAULT_CKPT  = None  # resolved lazily via _get_default_ckpt()
DEFAULT_STORE = os.path.join(os.path.expanduser('~'), '.kaizen', 'memory')
DEFAULT_STEPS = 200

# Thresholds for tokenization audit
MAX_CLEAN_TOKENS  = 8    # answers longer than this warn about steps
FRAGMENT_RATIO    = 0.70  # fraction of single/two-char tokens → fragmentation warning


# ── Tokenization audit ────────────────────────────────────────────────────────

def _audit_answer(tokenizer: Tokenizer, answer: str) -> dict:
    """
    Pre-training check: detect tokenization patterns likely to cause learn failure.

    Returns dict with 'warnings' list and 'n_content_tokens'.
    Does NOT modify the answer — only reports problems so the user can decide.
    """
    enc            = tokenizer.encode(answer)
    tokens         = enc.tokens   # includes <|bos|> / <|eos|>
    content_tokens = [t for t in tokens if not t.startswith('<|')]
    n_content      = len(content_tokens)

    # Fragment = token whose stripped form is ≤ 2 chars (e.g. 'N', 'am', 'i')
    fragments      = [t for t in content_tokens if len(t.lstrip('Ġ')) <= 2]
    frag_ratio     = len(fragments) / max(n_content, 1)

    # Internal-caps pattern: "VietNam", "HaNoi" → unusual subword splits
    has_internal_caps = bool(re.search(r'[a-z][A-Z]', answer))

    warnings: list[str] = []
    if n_content > MAX_CLEAN_TOKENS:
        warnings.append(
            f'Long answer ({n_content} tokens). Use --steps {DEFAULT_STEPS * 2}+ '
            f'or shorten the answer.'
        )
    if frag_ratio > FRAGMENT_RATIO and n_content > 2:
        frag_list = ', '.join(f'"{t}"' for t in fragments[:4])
        warnings.append(
            f'High token fragmentation ({len(fragments)}/{n_content} short tokens: '
            f'{frag_list}). Model may struggle to generate this sequence.'
        )
    if has_internal_caps:
        # Suggest simple fix: split at internal cap boundary
        normalized = re.sub(r'([a-z])([A-Z])', r'\1 \2', answer)
        warnings.append(
            f'Unusual internal capitalization. '
            f'Try: "{normalized}" instead of "{answer}".'
        )

    return {
        'n_content_tokens': n_content,
        'content_tokens':   content_tokens,
        'frag_ratio':       frag_ratio,
        'warnings':         warnings,
        'is_clean':         len(warnings) == 0,
    }


# ── Single training pass ──────────────────────────────────────────────────────

def _train_adapter(model: KaizenWithLoRA, x_upd, y_upd,
                   max_steps: int) -> tuple[LoRAAdapter, float]:
    """Fresh adapter, train for up to max_steps. Returns (adapter, final_loss)."""
    adapter = LoRAAdapter(model.N_LAYERS, model.D_MODEL, LORA_RANK, LORA_ALPHA)

    for p in model.parameters():
        p.requires_grad_(False)
    for p in adapter.parameters():
        p.requires_grad_(True)

    optimizer = torch.optim.Adam(adapter.parameters(), lr=ONLINE_LR)
    last_loss = float('inf')

    for step in range(1, max_steps + 1):
        optimizer.zero_grad()
        _, loss = model(x_upd, targets=y_upd, adapter=adapter)
        loss.backward()
        optimizer.step()
        last_loss = loss.item()
        if last_loss < LOSS_EARLY_STOP:
            print(f'  Converged at step {step}: loss={last_loss:.4f}')
            return adapter, last_loss

    print(f'  Ran all {max_steps} steps: loss={last_loss:.4f}')
    return adapter, last_loss


# ── Main teach function ───────────────────────────────────────────────────────

def teach(question: str, answer: str,
          store_dir: str = DEFAULT_STORE,
          max_steps: int = DEFAULT_STEPS) -> bool:
    t0 = time.time()

    tok_file  = hf_hub_download(HF_TOK_REPO, 'tokenizer.json',
                                 token=HF_TOKEN, cache_dir=None)
    tokenizer = Tokenizer.from_file(tok_file)
    model     = KaizenWithLoRA()
    model.load_base(_get_default_ckpt())
    model.eval()

    memory = TaskMemory(store_dir, top_k=TOP_K)
    print(f'Memory: {len(memory)} tasks in {store_dir}')

    # ── Tokenization audit ────────────────────────────────────────────────────
    audit = _audit_answer(tokenizer, answer)
    if audit['warnings']:
        print(f'[AUDIT] Answer tokens: {audit["content_tokens"]}')
        for w in audit['warnings']:
            print(f'[WARN]  {w}')
        print()

    # ── Check if already memorized ────────────────────────────────────────────
    prompt_ids = build_prompt_ids(tokenizer, question)[:BLOCK_SIZE - MAX_GEN]
    x_prompt   = torch.tensor([prompt_ids], dtype=torch.long)
    ref_ids    = clean_ids(tokenizer, answer)
    task_emb   = model.embed_task(x_prompt, adapter=None)

    # Lazy import to avoid circular deps
    from infer import _load_semantic_head, _retrieve_by_g
    head, g_index = _load_semantic_head(memory)

    with torch.no_grad():
        existing, g_dist = _retrieve_by_g(task_emb, head, g_index, memory)
        if existing is not None:
            gen_ids = generate(model, tokenizer, prompt_ids, adapter=existing)
            cur_f1  = token_f1(gen_ids, ref_ids)
            print(f'Existing hit (g_dist={g_dist:.4f}): '
                  f'"{tokenizer.decode(gen_ids)}"  F1={cur_f1:.4f}')
            if cur_f1 >= ATTEMPT_THRESHOLD:
                print('Already memorized. Nothing to do.')
                return True
        else:
            print('No memory hit — learning from scratch.')

    # ── Training ──────────────────────────────────────────────────────────────
    x_upd, y_upd = build_update_seq(tokenizer, question, answer)

    print(f'Training (max_steps={max_steps}, lr={ONLINE_LR})...')
    adapter, final_loss = _train_adapter(model, x_upd, y_upd, max_steps)

    with torch.no_grad():
        post_gen  = generate(model, tokenizer, prompt_ids, adapter=adapter)
    post_f1   = token_f1(post_gen, ref_ids)
    post_text = tokenizer.decode(post_gen)
    print(f'  Generated: "{post_text}"  F1={post_f1:.4f}')

    # ── Auto-retry if first attempt failed ────────────────────────────────────
    if post_f1 < STORE_THRESHOLD and final_loss > LOSS_EARLY_STOP:
        retry_steps = max_steps * 2
        print(f'F1={post_f1:.4f} < {STORE_THRESHOLD}. '
              f'Auto-retry with {retry_steps} steps...')
        adapter, final_loss = _train_adapter(model, x_upd, y_upd, retry_steps)
        with torch.no_grad():
            post_gen  = generate(model, tokenizer, prompt_ids, adapter=adapter)
        post_f1   = token_f1(post_gen, ref_ids)
        post_text = tokenizer.decode(post_gen)
        print(f'  Generated: "{post_text}"  F1={post_f1:.4f}')

    # ── Store or report failure ────────────────────────────────────────────────
    if post_f1 >= STORE_THRESHOLD:
        task_id = memory.add(task_emb, adapter, {
            'task_type':  'teach',
            'question':   question[:100],
            'answer':     answer[:100],
            'post_score': post_f1,
        })
        memory.flush()
        print(f'STORED task_id={task_id}  memory={len(memory)}  '
              f'({time.time()-t0:.1f}s)')
        return True
    else:
        print(f'NOT stored: F1={post_f1:.4f} < {STORE_THRESHOLD}')
        print(f'  Expected tokens: {audit["content_tokens"]}')
        if audit['warnings']:
            print(f'  Fix the warnings above and retry.')
        else:
            print(f'  Answer is unusual — try a shorter or simpler phrasing.')
        return False


def main():
    p = argparse.ArgumentParser(description='Teach KAIZEN a new Q→A pair.')
    p.add_argument('question')
    p.add_argument('answer')
    p.add_argument('--store-dir', default=DEFAULT_STORE)
    p.add_argument('--steps', type=int, default=DEFAULT_STEPS)
    args = p.parse_args()
    ok = teach(args.question, args.answer, args.store_dir, args.steps)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
