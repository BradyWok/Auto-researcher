# Auto Researcher — MacBook Air M2 Fork

Personal fork of [autoresearch-macos](https://github.com/miolini/autoresearch-macos) adapted to run on my MacBook Air M2 with 8 GB unified memory.

## My Hardware

| Component | Spec |
|-----------|------|
| Device | MacBook Air (Mac14,15) |
| Chip | Apple M2 |
| Cores | 8 (4 performance + 4 efficiency) |
| Memory | 8 GB unified |
| Acceleration | Metal (MPS) |

## Changes I Made

### Dataset
Switched from the large multi-shard `climbmix-400b-shuffle` dataset to the single-file [TinyStories GPT-4 clean](https://huggingface.co/datasets/karpathy/tinystories-gpt4-clean) dataset (~641 MB). Much more manageable on 8 GB RAM and trains a coherent model at small scale.

### Hyperparameters tuned for M2
- `MAX_SEQ_LEN`: 2048 → **256** (fits in MPS memory)
- `VOCAB_SIZE`: 8192 → **4096**
- `TOTAL_BATCH_SIZE`: 2^16 → **2^14** (~16K tokens/step)
- `DEVICE_BATCH_SIZE`: 16 → **1** (prevents MPS OOM)
- `EVAL_TOKENS`: 40 × 524288 → **2^17** (~131K tokens)

### Download simplification
Replaced the parallel multi-shard downloader (argparse + multiprocessing Pool) with a simple single-file download with progress output. No CLI flags needed — just run `uv run prepare.py`.

## Results Summary

**Current best: `val_bpb = 0.675431`** (commit `725f1d7`, Jun 25 2026)
Improvement over baseline: **−0.123 bpb (−15.4%)**

| Config | val_bpb | Steps | Notes |
|--------|---------|-------|-------|
| Baseline | 0.7981 | 154 | DEPTH=4, DEVICE_BATCH=1, MLP=4×, ns_steps=5 |
| **Best (overnight)** | **0.6754** | **445** | DEPTH=3, DEVICE_BATCH=8, MLP=3×, ns_steps=3 |

---

## Baseline Results

**Run 1 — Baseline (5 min, TinyStories, 7.3M params)**

| Metric | Value |
|--------|-------|
| val_bpb | 0.7981 |
| num_steps | 148 |
| total_tokens | 2.4M |
| peak tok/sec | ~10,800 |
| training_seconds | 301.5 |
| depth | 4 |
| n_embd | 256 |
| n_head | 2 |

Loss curve: 8.32 → 2.09 over 148 steps.

## Baseline Noise Floor

10 runs of the identical baseline config, seeds 1–10 (all other hyperparameters fixed).

| Stat | val_bpb |
|------|---------|
| mean | 0.8155 |
| stdev | 0.0215 |
| min | 0.7871 (seed 7) |
| max | 0.8642 (seed 2) |
| range | 0.0771 |

**Practical threshold:** a result must differ from baseline by more than ~0.04 bpb (~2σ) to be considered a real signal rather than seed noise.

---

## Overnight Autoresearch — Jun 24–25 2026

Autonomous experiment loop running ~8 hours on branch `autoresearch/jun24`. Each iteration: edit `train.py` → commit → `caffeinate -i uv run train.py` → evaluate → keep or revert.

### Key finding: this model is compute-limited, not capacity-limited

Every significant improvement came from **fitting more optimizer steps into the 300s time budget**, not from adding model capacity. The 256-dim, 3-layer model has plenty of parameters to express the task — the bottleneck is gradient update count. Reducing per-step GPU compute consistently beat increasing model expressiveness.

### Progression of kept experiments

| # | Commit | val_bpb | Δ | Steps | Change | Why it helped |
|---|--------|---------|---|-------|--------|---------------|
| 1 | `39d586d` | 0.7981 | — | 154 | Baseline | Starting point |
| 2 | `237741c` | 0.7977 | −0.0004 | 142 | MATRIX_LR 0.04→0.08 | Faster Muon gradient convergence |
| 3 | `7d936cd` | 0.7928 | −0.0049 | 154 | DEPTH 4→3 | Fewer layers = faster steps, same model_dim (256) |
| 4 | `84bafbc` | 0.7685 | −0.0243 | 182 | DEVICE_BATCH 1→2 | GPU was severely underutilized at batch=1 |
| 5 | `4275db1` | 0.7313 | −0.0372 | 236 | DEVICE_BATCH 2→4 | Continued GPU utilization scaling |
| 6 | `ec703bc` | 0.7257 | −0.0056 | 245 | DEVICE_BATCH 4→8 | Diminishing returns; batch=16 triggers MPS stalls |
| 7 | `599ca92` | 0.7199 | −0.0058 | 302 | ns_steps 5→3 | Less NS compute → +57 more optimizer steps in budget |
| 8 | `725f1d7` | **0.6754** | **−0.0445** | **445** | **MLP_EXPAND 4×→3×** | **Biggest gain: +143 steps, 17% faster per step** |

### Full experiment log

| Commit | val_bpb | Status | Description |
|--------|---------|--------|-------------|
| `39d586d` | 0.7981 | ✅ keep | Baseline — DEPTH=4, DEVICE_BATCH=1, MLP=4×, ns_steps=5 |
| — | 2.4036 | ❌ discard | Tied embeddings — LR asymmetry breaks training |
| `237741c` | 0.7977 | ✅ keep | MATRIX_LR=0.08 (2× Muon) — marginal improvement |
| `7039b14` | 0.8512 | ❌ discard | EMBEDDING_LR=1.0 — MPS stall at step 104 |
| `367f63c` | 0.9466 | ❌ discard | MATRIX_LR=0.12 — worse; 0.08 is the sweet spot |
| `afd6d29` | 0.8074 | ❌ discard | WINDOW_PATTERN=S — masked SDPA disables optimized MPS causal kernel |
| `7fc204a` | 0.8249 | ❌ discard | WEIGHT_DECAY=0.01 — no benefit over 0.2 |
| `7d936cd` | 0.7928 | ✅ keep | DEPTH=3 — 154 steps vs 142, same model_dim (256) |
| `91ebd5f` | 0.8111 | ❌ discard | WARMDOWN_RATIO=0.3 — longer warmdown needed |
| `1727848` | 0.8269 | ❌ discard | ADAM_BETAS=(0.9,0.95) — beta1=0.8 faster adaptation wins |
| `84bafbc` | 0.7685 | ✅ keep | DEVICE_BATCH=2 — 182 steps, GPU utilization breakthrough |
| `4275db1` | 0.7313 | ✅ keep | DEVICE_BATCH=4 — 236 steps, massive gain |
| `ec703bc` | 0.7257 | ✅ keep | DEVICE_BATCH=8 — 245 steps, safe MPS maximum |
| `d0b16ab` | 1.1229 | ❌ discard | DEVICE_BATCH=16 — MPS stall; 4096-token micro-batch too large |
| `a7a4164` | 0.8345 | ❌ discard | TOTAL_BATCH_SIZE=2^13 — noisier gradients hurt |
| `71036a4` | 0.8657 | ❌ discard | DEPTH=4+batch=8 — stalled (117 steps); DEPTH=3 faster |
| `82c92ce` | 1.4234 | ❌ discard | WARMDOWN_RATIO=0.4 — MPS stall (15 steps), GPU degraded |
| `4d44ef4` | 0.7672 | ❌ discard | MATRIX_LR=0.04 — worse (219 steps, stall) |
| `7e8ae8c` | 0.7953 | ❌ discard | Muon momentum step/200 — stalled (204 steps) |
| `f7223d3` | 0.8848 | ❌ discard | FINAL_LR_FRAC=0.05 — stalled (107 steps) |
| `599ca92` | 0.7199 | ✅ keep | ns_steps=3 — 302 steps, new best at the time |
| `5791881` | 0.8257 | ❌ discard | ns_steps=2 — worse; orthogonalization quality matters |
| `608cc88` | 0.7369 | ❌ discard | WARMDOWN_RATIO=0.4 at ns_steps=3 — worse (292 steps) |
| `c9edbc1` | 0.8423 | ❌ discard | EMBEDDING_LR=0.4 — MPS stall (158 steps) |
| `725f1d7` | **0.6754** | ✅ **keep** | **MLP_EXPAND=3 — 445 clean steps, biggest single gain** |
| `f80c7b1` | 0.6938 | ❌ discard | MLP_EXPAND=2 — worse (399 steps); 2× too little capacity |
| `da69ac2` | 0.6847 | ❌ discard | MATRIX_LR=0.06 — worse; 0.08 holds at 445-step regime |

### MPS stall behavior

The M2's Metal Performance Shaders (MPS) backend has an undocumented stall behavior where a single optimizer step freezes the GPU for 900–1000 seconds. Key findings:

- **Trigger**: `DEVICE_BATCH_SIZE=16` (4096 tokens/micro-step) reliably triggers stalls; batch=8 (2048 tokens) is the safe ceiling
- **Recovery**: The GPU state degrades across consecutive runs after a stall; it takes multiple clean runs to recover
- **Mitigation**: Reducing per-step GPU compute (ns_steps, MLP_EXPAND) delays stalls and may help avoid them entirely
- **Not caused by**: system sleep (caffeinate confirmed), batch size alone if micro-batch ≤ 2048 tokens

### Optimal config (as of Jun 25 2026)

```python
DEPTH = 3
DEVICE_BATCH_SIZE = 8   # 2048 tokens/micro-step — MPS safe ceiling
MLP_EXPAND = 3          # 256→768 hidden; 445 steps/budget vs 245 at 4×
MATRIX_LR = 0.08        # Muon LR — optimal across 245–445 step regimes
WARMDOWN_RATIO = 0.5
WEIGHT_DECAY = 0.2
ADAM_BETAS = (0.8, 0.95)
ns_steps = 3            # polar express iterations — sweet spot (2 too few, 5 too slow)
SEED = 42
```

---

## Earlier Experiments (pre-overnight)

### Why tied embeddings failed

Tying `wte` and `lm_head` to the same weight matrix is a common technique (GPT-2, etc.), but it conflicts with how this model is trained. The optimizer uses a **150× LR asymmetry** between the two weights on purpose:

- `wte` (input embedding): LR ≈ 1.04 — trained aggressively so token representations diverge quickly
- `lm_head` (output projection): LR ≈ 0.007 — trained conservatively so initial logits stay near-uniform

With tying, both must share one LR. Using the embedding LR destabilizes the output projection; using the lm_head LR starves the embedding. Training stalled at loss ~7 (random-chance level for 4096 tokens) and never recovered. The 1M parameter saving isn't worth redesigning the optimizer around.

### Why WINDOW_PATTERN=S is slower

The sliding window path uses `F.scaled_dot_product_attention(q, k, v, attn_mask=mask)` with a boolean mask instead of `is_causal=True`. This disables MPS's optimized causal flash-attention kernel, resulting in fewer steps per budget and worse val_bpb despite the theoretically smaller attention window.

## License

MIT
