#!/usr/bin/env python3
"""
Quick pit-stop status check: recent results, baseline comparison, what's queued.
Usage: ./status.py
"""
import csv
import glob
import os
import statistics

ROOT = os.path.dirname(os.path.abspath(__file__))


def read_tsv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def main():
    os.chdir(ROOT)

    results = read_tsv("results.tsv")
    runs = read_tsv("runs.tsv")

    keep_rows = [r for r in results if r.get("status") == "keep"]
    baseline = keep_rows[-1] if keep_rows else None
    pending_count = sum(1 for r in results if r.get("status") == "pending")

    print("=== Last 5 results (runs.tsv) ===")
    recent = runs[-5:]
    if not recent:
        print("  (no runs logged yet)")
    else:
        for r in reversed(recent):
            val = r.get("val_bpb") or "CRASH"
            print(f"  {r['date']}  {r['config']:<20s}  val_bpb={val:<10s}  wall_time={r.get('wall_time', '?')}s  {r.get('git_hash', '')}")

    recent_vals = [float(r["val_bpb"]) for r in recent if r.get("val_bpb")]
    print()
    print("=== Stats (successful runs in last 5) ===")
    if recent_vals:
        mean = statistics.mean(recent_vals)
        sigma = statistics.stdev(recent_vals) if len(recent_vals) > 1 else 0.0
        print(f"  mean={mean:.6f}  sigma={sigma:.6f}  (n={len(recent_vals)})")
    else:
        print("  (no successful runs to compute stats)")

    print()
    print("=== Baseline (latest 'keep' in results.tsv) ===")
    if baseline:
        print(f"  {baseline['commit']}  val_bpb={baseline['val_bpb']}  {baseline['description']}")
    else:
        print("  (no baseline established yet)")

    print()
    print("=== Verdict ===")
    if baseline and recent_vals:
        baseline_val = float(baseline["val_bpb"])
        best = min(recent_vals)
        delta = best - baseline_val
        verb = "BEATING" if delta < 0 else "no improvement over"
        print(f"  {verb} baseline: best of last 5 = {best:.6f} vs baseline {baseline_val:.6f} (Δ={delta:+.6f})")
    else:
        print("  not enough data for a verdict yet")
    if pending_count:
        print(f"  {pending_count} pending row(s) in results.tsv awaiting triage")

    print()
    print("=== Queued ===")
    queued = sorted(glob.glob("queue/*.py"))
    if not queued:
        print("  (nothing queued)")
    else:
        for path in queued:
            with open(path) as f:
                first_line = f.readline().strip()
            desc = first_line[len("# desc: "):] if first_line.startswith("# desc:") else os.path.basename(path)
            print(f"  {os.path.basename(path)}: {desc}")


if __name__ == "__main__":
    main()
