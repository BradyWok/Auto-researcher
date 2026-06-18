# queue/

Drop hyperparameter config snippets here and run `./queue.sh` from the repo
root to test them sequentially, unattended.

Everything in this directory except this README is gitignored — configs are
personal/local run definitions, not part of the tracked repo.

## Format

Each file is the literal block that will replace `train.py`'s hyperparameter
section for that run. Copy `train.py`'s current block
(between the `# Hyperparameters` and `# Setup` banner comments) as a starting
template and tweak what you want to test.

The first line, `# desc: ...`, is used as the description in `results.tsv`
(falls back to the filename if omitted).

```python
# desc: depth=6, otherwise baseline hyperparams
# Model architecture
ASPECT_RATIO = 64
HEAD_DIM = 128
WINDOW_PATTERN = "L"

# Optimization
TOTAL_BATCH_SIZE = 2**14
EMBEDDING_LR = 0.6
UNEMBEDDING_LR = 0.004
MATRIX_LR = 0.04
SCALAR_LR = 0.5
WEIGHT_DECAY = 0.2
ADAM_BETAS = (0.8, 0.95)
WARMUP_RATIO = 0.0
WARMDOWN_RATIO = 0.5
FINAL_LR_FRAC = 0.0

# Model size
DEPTH = 6
DEVICE_BATCH_SIZE = 1

# Reproducibility
SEED = 42
```

Prefix filenames with numbers (`01_depth6.py`, `02_lr_sweep.py`, ...) to
control run order. Processed configs move to `queue/done/` so an interrupted
overnight run can resume without repeating finished ones.

See `program.md` ("Batch/queue mode") for what happens to the results.
