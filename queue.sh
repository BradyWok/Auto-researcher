#!/bin/zsh
#
# Runs every config in queue/*.py sequentially, unattended, logging each
# result to results.tsv. See program.md ("Batch/queue mode") for details.

setopt nullglob
set -uo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

if [[ -n "$(git status --porcelain -- train.py)" ]]; then
  echo "Error: train.py has uncommitted changes. Commit or stash them before running queue.sh" >&2
  echo "(queue.sh restores train.py with 'git checkout -- train.py' between runs, which would clobber uncommitted work)" >&2
  exit 1
fi

configs=(queue/*.py(N))
if [[ ${#configs[@]} -eq 0 ]]; then
  echo "Nothing queued: no .py files found in queue/"
  exit 0
fi

mkdir -p queue/done logs/queue

total=${#configs[@]}
n_crash=0
n_pending=0
i=0

for config in "${configs[@]}"; do
  i=$((i + 1))
  base="${config:t:r}"  # filename without dir or extension

  description=$(head -n 1 "$config")
  if [[ "$description" == \#\ desc:* ]]; then
    description="${description#\# desc: }"
  else
    description="$base"
  fi

  echo "[$i/$total] Running $base: $description"

  if ! python3 scripts/apply_config.py "$config"; then
    echo "  -> crash (invalid config, train.py not modified)"
    printf 'uncommitted\t0.000000\t0.0\tcrash\t%s\n' "$description" >> results.tsv
    n_crash=$((n_crash + 1))
    git checkout -- train.py
    mv "$config" queue/done/
    continue
  fi

  run_log="logs/queue/${base}.log"
  QUEUE_CONFIG_NAME="$base" uv run train.py > "$run_log" 2>&1
  exit_code=$?

  val_bpb=$(grep "^val_bpb:" "$run_log" | awk '{print $2}')
  peak_vram_mb=$(grep "^peak_vram_mb:" "$run_log" | awk '{print $2}')

  if [[ $exit_code -ne 0 || -z "$val_bpb" ]]; then
    echo "  -> crash (exit code $exit_code), see $run_log"
    printf 'uncommitted\t0.000000\t0.0\tcrash\t%s\n' "$description" >> results.tsv
    n_crash=$((n_crash + 1))
  else
    memory_gb=$(awk -v mb="$peak_vram_mb" 'BEGIN { printf "%.1f", mb / 1024 }')
    echo "  -> val_bpb=$val_bpb memory_gb=$memory_gb (pending review)"
    printf 'uncommitted\t%s\t%s\tpending\t%s\n' "$val_bpb" "$memory_gb" "$description" >> results.tsv
    n_pending=$((n_pending + 1))
  fi

  git checkout -- train.py
  mv "$config" queue/done/
done

echo "---"
echo "Queue finished: $total run, $n_pending pending review, $n_crash crashed."
echo "Review new rows in results.tsv, then hand-apply and commit any keepers."
