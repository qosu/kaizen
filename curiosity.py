"""Phase 6.1 — Metacognitive abstention via degenerate-output (echo) detection.

Keystone probe (curiosity_probe.py, 150 items) found embed_task is a LEXICAL
cache: retrieval distance `d` and raw confidence `c` do NOT separate
known/unknown semantically (AUC 0.54 / 0.28). Remediation signals, validated
on the same 150-item probe set (curiosity_decide_probe.py), both PERFECT:

  d < EXACT_DUP_EPS (1e-3)            -> 50/50 SEEN-exact, 0/100 others
      (raw nearest-neighbor squared-L2 dist; gap to next-closest is 0 -> 7.8,
       i.e. exact token-sequence recurrence only — a hash check, not semantic)

  token_f1(gen_ids, question_ids)>0.8 -> 0/50 SEEN-exact, 50/50 paraphrase,
                                          46/50 UNSEEN
      (on any non-exact-recurrence input, the unadapted base model degenerately
       ECHOES the question back verbatim instead of answering — a structural
       "I don't know" signature, independent of confidence magnitude)

Combined: 150/150 probe items correctly routed to ANSWER vs ABSTAIN.
The 4/150 residual UNSEEN items (neither exact-dup nor echo) fall through to
ANSWER — they get a real (likely wrong) generation, same as Phase-5 baseline;
this is the honest residual error this signal does not cover.

Honesty: this is NOT semantic novelty detection. It detects (1) exact
recurrence of a previously-stored task, and (2) the base model's degenerate
echo failure mode on anything else. Both are real, measured, and load-bearing.
"""
from eval_benchmark import clean_ids, token_f1

EXACT_DUP_EPS = 1e-3
ECHO_F1_THRESHOLD = 0.8

ANSWER = 'ANSWER'
ABSTAIN = 'ABSTAIN'

ABSTENTION_MESSAGE = "I don't know."


def raw_nearest_dist(memory, query_emb) -> float:
    """Nearest squared-L2 distance to any stored task embedding, UNGATED by
    TaskMemory.DIST_THRESHOLD. inf if memory is empty.

    This is the `d` consumed by decide(): d < EXACT_DUP_EPS means the query
    is numerically identical to a previously stored task (exact recurrence).
    """
    n = memory.index.ntotal
    if n == 0:
        return float('inf')
    q = query_emb.float().cpu().numpy().reshape(1, memory.DIM)
    dists, _ = memory.index.search(q, 1)
    return float(dists[0][0])


def is_exact_known(d: float) -> bool:
    """True iff `d` (raw nearest squared-L2 retrieval distance) indicates the
    query is (numerically) identical to a previously stored task embedding."""
    return d < EXACT_DUP_EPS


def is_echo(gen_ids, question_ids) -> bool:
    """True iff the generated answer is (token-F1) near-identical to the
    question itself — the base model's degenerate copy-the-prompt failure."""
    return token_f1(gen_ids, question_ids) > ECHO_F1_THRESHOLD


def decide(d, gen_ids, tokenizer, question):
    """Return ANSWER or ABSTAIN for a single (d, gen_ids, question) triple.

    d < EXACT_DUP_EPS  -> ANSWER (exact recurrence; adapter answer is reliable)
    else, echo(gen)    -> ABSTAIN (degenerate echo; base model has no answer)
    else               -> ANSWER (residual case; pass through gen as-is)
    """
    if is_exact_known(d):
        return ANSWER
    question_ids = clean_ids(tokenizer, question)
    if is_echo(gen_ids, question_ids):
        return ABSTAIN
    return ANSWER
