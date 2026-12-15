"""
compare.py: one table of all finished runs under a harness.

    python -m harness.compare                 # results/main
    python -m harness.compare --harness-name smoke

Runs are grouped by model name and averaged over seeds (mean ± standard
deviation). Runs whose harness config or data hashes differ from the rest are
listed and left out, because they were not trained under the same rules.
"""

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def mean_std(values):
    if len(values) == 1:
        return f"{values[0]:.4f}"
    return f"{statistics.mean(values):.4f} ± {statistics.stdev(values):.4f}"


def fingerprint(r):
    return (r["harness"]["hash"], r["data"]["tokenizer_sha256"],
            tuple(sorted(r["data"]["splits"].items())))


def main():
    p = argparse.ArgumentParser(description="Compare finished runs.")
    p.add_argument("--harness-name", default="main")
    args = p.parse_args()

    files = sorted(Path("results", args.harness_name).glob("*.json"))
    runs = [json.loads(f.read_text()) for f in files]
    if not runs:
        print(f"no results in results/{args.harness_name}/")
        return

    common = Counter(fingerprint(r) for r in runs).most_common(1)[0][0]
    for r in runs:
        if fingerprint(r) != common:
            print(f"left out {r['run']}: different harness config or data")
    runs = [r for r in runs if fingerprint(r) == common]

    groups = defaultdict(list)
    for r in runs:
        groups[r["name"]].append(r)

    print(f"\nharness '{args.harness_name}' (config {common[0]})\n")
    print("| model | seeds | params | steps | test loss | test ppl | test bits/byte | train hours |")
    print("|---|---|---|---|---|---|---|---|")
    rows = sorted(groups.items(), key=lambda kv: statistics.mean(r["final"]["test"]["loss"] for r in kv[1]))
    for name, rs in rows:
        print(f"| {name} | {len(rs)} | {rs[0]['budget']['params']:,} | {rs[0]['budget']['steps']:,} "
              f"| {mean_std([r['final']['test']['loss'] for r in rs])} "
              f"| {mean_std([r['final']['test']['perplexity'] for r in rs])} "
              f"| {mean_std([r['final']['test']['bits_per_byte'] for r in rs])} "
              f"| {mean_std([r['train_seconds'] / 3600 for r in rs])} |")


if __name__ == "__main__":
    main()
