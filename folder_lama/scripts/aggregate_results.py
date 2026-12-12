"""Rekap hasil JSONL -> tabel mean±std per dataset, dibandingkan dengan angka paper + status ambang.

    python scripts/aggregate_results.py results/baseline.jsonl [--out results/baseline_summary.md]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from setfit_repro.targets import (  # noqa: E402
    AVG_DATASETS, PAPER_AVG_NO_AGNEWS, PAPER_TARGETS, achievement, status,
)

ORDER = ["sst5", "amazon_cf", "cr", "emotion", "enron_spam", "ag_news"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    scores: dict[tuple[int, str], list[float]] = defaultdict(list)
    for f in args.files:
        for line in Path(f).read_text().splitlines():
            r = json.loads(line)
            scores[(r["n"], r["dataset"])].append(r["score"])

    lines = []
    for n in sorted({k[0] for k in scores}):
        lines += [f"### N = {n} per kelas", "",
                  "| Dataset | #split | Hasil (mean ± std) | Paper | Capaian | Status |",
                  "|---|---|---|---|---|---|"]
        means = {}
        for d in ORDER:
            if (n, d) not in scores:
                continue
            v = np.array(scores[(n, d)])
            means[d] = v.mean()
            paper = PAPER_TARGETS[n][d]
            ach = achievement(v.mean(), paper)
            lines.append(f"| {d} | {len(v)} | {v.mean():.1f} ± {v.std():.1f} | {paper} | {ach:.1f}% | {status(ach)} |")
        if all(d in means for d in AVG_DATASETS):
            avg = float(np.mean([means[d] for d in AVG_DATASETS]))
            ach = achievement(avg, PAPER_AVG_NO_AGNEWS[n])
            lines.append(f"| **Rata-rata (tanpa AGNews)** | | {avg:.1f} | {PAPER_AVG_NO_AGNEWS[n]} | {ach:.1f}% | {status(ach)} |")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).write_text(text)


if __name__ == "__main__":
    main()
