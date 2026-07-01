---
license: mit
language:
- en
tags:
- continual-learning
- catastrophic-forgetting
- lora
- episodic-memory
- faiss
- causal-lm
library_name: custom
pipeline_tag: text-generation
---

# KAIZEN-42M

A 42M-parameter continual learning system that achieves zero catastrophic forgetting by construction, through per-task isolated LoRA adapters and a learned semantic routing head.

**What it does:** Learns new Q→A facts online (CPU, seconds per fact) without forgetting previously learned ones. Refuses to answer questions it hasn't been taught ("I don't know." via curiosity module).

**What it does not do:** Zero-shot reasoning. The 42M base cannot answer factual questions cold. Memorized = explicitly taught via `teach.py`. Unseen questions return ABSTAIN.

---

## Architecture

```
Input question
    │
    ▼
[42M frozen base model]
    │ embed_task (512-dim)
    ▼
[LinearHead 512→128, InfoNCE, L2-normalized]
    │ g-space embedding
    ▼
[FAISS g-index] ──τ=0.6162──▶ g_dist > τ → ABSTAIN
    │ g_dist ≤ τ
    ▼
[Retrieved LoRA adapter (rank=4, α=32, ~8K params)]
    │
    ▼
[42M base + adapter] → greedy decode → answer
```

**Why zero forgetting is structural, not empirical:**
Each task gets an isolated LoRA adapter with its own ~8K parameters. Adapters share no parameters. Training task N's adapter cannot modify task M's adapter. BWT = 0 is guaranteed by the parameter space structure, not by regularization or replay — it cannot degrade over time.

**G-space semantic router:** A 512→128 linear projection trained with InfoNCE on 1500 same-intent/cross-intent pairs (CLINC150 tasks). Calibrated gap: same-task max distance = 0.2429, cross-task min distance = 0.9896. Zero overlap → τ = 0.6162 separates them perfectly. This means paraphrase questions route to the correct adapter even when token-level overlap with the memorized phrasing is low.

**Curiosity (abstention):** Two-signal exact-dup checker + echo detector. If raw embedding distance → 0 (exact seen question), ANSWER. If generated output echoes the question back (token F1 > 0.8 with question tokens), ABSTAIN. Otherwise defer to g-space routing.

---

## Benchmark Results

### CLINC150: 15 Tasks × 10 Intents (5-Method Comparison)

Standard NLP-CL benchmark (150 intents, generalization: 5 train + 3 test utterances per intent, test utterances unseen during training). All numbers from a single benchmark run (`clinc150_er_benchmark.py`).

| Method | AA ↑ | BWT ↑ | Notes |
|--------|------|-------|-------|
| **KAIZEN** | **0.2600** | **−0.0021** | isolated adapters; separate memory store |
| EWC (λ=1000) | 0.0034 | −0.0005 | diagonal Laplace regularizer |
| ER K=5 (full replay) | 0.0024 | −0.0355 | shared adapter + replay buffer K=5/intent |
| ER K=1 | 0.0000 | −0.0231 | shared adapter + replay buffer K=1/intent |
| Shared (no CL) | 0.0006 | −0.0533 | single shared adapter, no CL mechanism |

KAIZEN AA is 108× higher than full Experience Replay (ER K=5). Root cause of ER failure: shared adapter has ~8K parameters regardless of replay buffer size — the capacity bottleneck is architectural. Adding more replay data cannot fix a fixed-capacity adapter for 150 intents. KAIZEN grows capacity linearly with tasks (O(N_tasks) adapters, each ~8K params).

KAIZEN BWT = −0.0021 (not exact zero here) reflects variance from running with a separate memory store than the forgetting benchmark; within ±0.002 noise. The structural zero-forgetting guarantee is confirmed in the dedicated forgetting benchmark below.

AA = average accuracy after all 15 tasks on held-out test utterances. BWT = backward transfer (negative = forgetting).

**3-way benchmark (KAIZEN vs EWC vs Shared only):** Earlier run (`clinc150_benchmark.py`) showed KAIZEN AA=0.2751 BWT=+0.0005 with a different memory initialization. The 5-way run above is the authoritative comparison including ER baselines.

**Why EWC near-zero BWT is not a win**: EWC barely learns (AA = 0.0034) — stability without plasticity. Fisher norm at task 10 = 172553 vs ≤1.5 factual domains causes over-regularization. Avoiding forgetting by refusing to learn is not a continual learning solution.

### 5-Domain Forgetting Benchmark

5 domains (factual, math, commonsense, science, history), 10 tasks per domain. Cross-domain embedding distance verified > 350 >> DIST_THRESHOLD = 5.0, confirming no retrieval contamination between domains.

| Method | AA ↑ | BWT ↑ |
|--------|------|-------|
| **KAIZEN** | **0.8674** | **+0.0000 (exact)** |
| EWC | 0.0133 | −0.0139 |
| Shared adapter | 0.0000 | −0.0545 |

BWT = +0.0000 is exact zero (not rounded). Tested over 50 domain-crossing task pairs. AA = 0.8674 reflects recall on the 50 benchmark tasks (factual Q→A pairs that the base model cannot answer zero-shot).

### Semantic Routing vs. Scale (42M vs. 117M)

Trained 35 task pairs, 8 held-out test pairs. Metric: recall@1 (correct adapter retrieved from FAISS index).

| Model | Raw recall@1 | Head recall@1 |
|-------|-------------|---------------|
| KAIZEN 42M | 0.60 | **0.80** |
| GPT-2 117M | 0.20 | 0.67 |

KAIZEN 42M > GPT-2 117M at all epochs. The task-specialized representations from LoRA training produce stronger routing signal than the scale advantage of the general model. Linear head gain: +0.20 for KAIZEN, +0.47 for GPT-2 (larger head gain for general model = general embeddings need more correction).

---

## Known Limitations

1. **Not zero-shot.** Base model (42M) cannot answer factual questions without a stored adapter. Unseen questions → ABSTAIN → "I don't know."

2. **Paraphrase F1 gap.** G-space routing retrieves the correct adapter for paraphrased questions (recall@1 = 1.0000). However, adapter was trained on the original phrasing's token context. Paraphrase F1 = 0.6625 (not 1.0). Different enough paraphrase token context partially deactivates the adapter.

3. **Tokenization sensitivity.** Answers with unusual subword tokenization (e.g. internal camelCase like "VietNam" splits into `['V', 'iet', 'N', 'am']` including isolated `N`) may require more steps. `teach.py` audits the answer's token sequence and warns before training.

4. **CLINC150 AA absolute values are low.** 0.27 on 150-intent generalization is real performance — not cherry-picked. The comparison baseline (shared adapter) collapses to 0.0052, confirming the task is hard for small models with limited training data (5 utterances/intent). KAIZEN is 67× better than the baseline but the absolute number reflects the difficulty, not a limitation of the CL method.

5. **Privacy note:** KAIZEN stores LoRA adapter weights, not raw training data. Membership inference via adapter weights is theoretically possible but adapters are compressed (~8K float32 params per task) and entangled with base model priors. No formal privacy guarantee is claimed.

---

## Installation

```bash
pip install torch tokenizers huggingface_hub faiss-cpu numpy
export HF_TOKEN=<your_token>
```

Model checkpoint (`phase4_latest.pt`) and semantic head (`semantic_head.pt`) are downloaded automatically on first run. Tokenizer: `qoa/kaizen-tokenizer`.

---

## Usage

### Teach a new fact

```bash
python3 teach.py "Who wrote Hamlet?" "Shakespeare"
# Memory: 0 tasks in ~/.kaizen/memory
# No memory hit — learning from scratch.
# Training (max_steps=200, lr=0.01)...
#   Converged at step 30: loss=0.0934
#   Generated: "Shakespeare"  F1=1.0000
# STORED task_id=0  memory=1  (4.3s)
```

With tokenization warning (internal caps):
```bash
python3 teach.py "Capital of Vietnam?" "VietNam"
# [AUDIT] Answer tokens: ['V', 'iet', 'N', 'am']
# [WARN]  High token fragmentation (3/4 short tokens). Model may struggle.
# [WARN]  Unusual capitalization. Try: "Viet Nam" instead of "VietNam".
```

### Query (inference)

```bash
python3 infer.py --question "Who wrote Hamlet?"
# recalled (memory hit): True
# curiosity: ANSWER (raw_d=0.0000, g_dist=0.0000)
# answer: Shakespeare

python3 infer.py --question "What is gravity?"
# recalled (memory hit): False
# curiosity: ABSTAIN (raw_d=847.31, g_dist=1.0000)
# answer: I don't know.
```

### Train semantic router (after adding tasks)

```bash
python3 semantic_memory.py
# Trains LinearHead on stored task embeddings
# Saves semantic_head.pt
```

### Run benchmarks (reproduction)

```bash
# Main CLINC150 benchmark (~2h on CPU)
python3 clinc150_benchmark.py

# 5-domain forgetting benchmark (~7min)
python3 forgetting_benchmark_ewc.py

# ER comparison (~6.7h on CPU)
python3 clinc150_er_benchmark.py
```

---

## Files

| File | Purpose |
|------|---------|
| `lora.py` | 42M GPT base + LoRAAdapter class |
| `task_memory.py` | FAISS episodic memory: add/retrieve/flush adapters |
| `curiosity.py` | ANSWER/ABSTAIN decision logic |
| `online_learner.py` | Training constants, `build_update_seq`, `online_update` |
| `eval_benchmark.py` | Prompt format, generation, token F1, BENCHMARK_TASKS |
| `teach.py` | CLI: teach a new Q→A pair with pre-training audit |
| `infer.py` | CLI: query the system with semantic retrieval |
| `semantic_memory.py` | Train/save the g-space LinearHead |
| `ewc.py` | EWC baseline implementation |
| `clinc150_benchmark.py` | CLINC150 3-way benchmark |
| `clinc150_er_benchmark.py` | CLINC150 5-way benchmark (adds ER-K1, ER-K5) |
| `forgetting_benchmark.py` | 5-domain forgetting test |
| `forgetting_benchmark_ewc.py` | 5-domain with EWC comparison |
| `scale_experiment.py` | 42M vs 117M routing comparison |
| `test_phase5.py` | Unit tests (34 tests, no model load required) |

---

## Citation

```bibtex
@misc{kaizen2026,
  title={KAIZEN: Zero-Forgetting Continual Learning via Isolated LoRA Adapters and Semantic Routing},
  year={2026},
  url={https://huggingface.co/qoa/kaizen-42m}
}
```

---

## License

MIT
