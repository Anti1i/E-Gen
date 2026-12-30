"""Rebuild Table 1 and matched strict-first counts using only the standard library."""

import argparse
import csv
import json
import re
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
SCORES = ROOT / "results" / "scores.csv"
SEEDS = (99185, 96775, 39575, 57019, 34478)
DATASETS = tuple(json.loads((ROOT / "core" / "recipes.json").read_text()))
WIKI = ("Chameleon", "Squirrel")
METRICS = ("Accuracy", "Macro-F1", "Hete-F1", "Balanced-Acc")
BASELINES = (
    "FedAvg-GCN",
    "MOON",
    "FedGTA",
    "FedSage+",
    "AdaFGL",
    "FedTAD",
    "FairFGL",
    "BoostFGL",
    "RandomOS",
    "BalancedOS",
    "FedSig",
)
EXTRA = "FedAvg-GCN+correction"
CONTROLS = (
    "E2Gen-raw",
    "E2Gen-single",
    "E2Gen-no-synthetic-loss",
    "E2Gen-no-synthetic-loss-raw",
    EXTRA,
)
WIKI_CONTROLS = ("E2Gen-ignore-exact", "E2Gen-no-structure")
EPS = 1e-12


def read_scores(path=SCORES):
    scores, splits = {}, {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            seed, ds, method = int(row["seed"]), row["dataset"], row["method"]
            key = (seed, ds, method)
            digest = row["split_hash"]
            if (
                not re.fullmatch("[0-9a-f]{64}", digest)
                or splits.setdefault((seed, ds), digest) != digest
            ):
                raise ValueError(f"Invalid or inconsistent split for {key}")
            values = tuple(float(row[m]) for m in METRICS)
            if key in scores or not all(0 <= n <= 1 for n in values):
                raise ValueError(f"Duplicate or invalid scores for {key}")
            scores[key] = values
    expected = {
        (s, d, m)
        for s in SEEDS
        for d in DATASETS
        for m in BASELINES
        + ("E2Gen",)
        + CONTROLS
        + (WIKI_CONTROLS if d in WIKI else ())
    }
    if scores.keys() != expected:
        raise ValueError(
            f"Unexpected or missing results: {sorted(scores.keys() ^ expected)[:5]}"
        )
    return scores, splits


def table_rows(scores):
    for ds in DATASETS:
        for i, metric in enumerate(METRICS):
            for method in BASELINES + ("E2Gen",):
                values = [scores[s, ds, method][i] for s in SEEDS]
                yield ds, metric, method, 100 * mean(values), 100 * stdev(values)


def rank(scores, method="E2Gen", baselines=BASELINES, seed=None):
    """Return strict firsts and ties in each block. A missing seed requests ranks of means."""

    def value(ds, name, i):
        if name in WIKI_CONTROLS and ds not in WIKI:
            name = "E2Gen"
        if seed is None:
            return mean(scores[s, ds, name][i] for s in SEEDS)
        return scores[seed, ds, name][i]

    wins, ties = [0, 0], [0, 0]
    for ds in DATASETS:
        for i in range(4):
            diff = value(ds, method, i) - max(value(ds, b, i) for b in baselines)
            wins[i // 2] += int(diff > EPS)
            ties[i // 2] += int(abs(diff) <= EPS)
    return tuple(wins), tuple(ties)


def compare_run(path, scores, splits):
    """Compare a full local run with its recorded counterpart, without changing the table."""
    row = json.loads(path.read_text())
    seed, ds = row["seed"], row["dataset"]
    if row["rounds"] != 100 or splits.get((seed, ds)) != row["split_hash"]:
        raise ValueError(f"{path} does not match a recorded 100-round split")
    recipe = json.loads((ROOT / "core" / "recipes.json").read_text())[ds]
    if (
        list(row["training"]) != recipe["models"]
        or row["coeff"] != recipe["coeff"]
        or row["wiki_structure"] != "full"
        or any(model["config"]["syn"] == 0 for model in row["training"].values())
    ):
        raise ValueError("Expected the full model with the frozen inference settings")
    print(f"{ds} {seed}    local %   recorded %    difference (pp)")
    for m, ref in zip(METRICS, scores[seed, ds, "E2Gen"]):
        v = row["metrics"][m]
        print(f"{m:14} {v * 100:8.4f} {ref * 100:11.4f} {100 * (v - ref):+12.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--table", type=Path, help="Write the 336 means and sample SDs in percent"
    )
    parser.add_argument(
        "--compare",
        type=Path,
        nargs="+",
        help="Compare local full-run JSON files with recorded scores",
    )
    args = parser.parse_args()
    scores, splits = read_scores()
    if args.table:
        if args.table.resolve() == SCORES.resolve():
            parser.error("Choose a different path for the table")
        args.table.parent.mkdir(exist_ok=True, parents=True)
        with args.table.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(
                ("dataset", "metric", "method", "mean_pct", "sample_sd_pct")
            )
            writer.writerows(table_rows(scores))
    print("Strict firsts per seed, out of 14 per block")
    print("seed    prediction  fairness  ties (prediction/fairness)")
    for s in SEEDS:
        (p, f), (tp, tf) = rank(scores, seed=s)
        print(f"{s}   {p:10}  {f:8}  {tp}/{tf}")
    print("\nComparison                      wins /70   both >=13   ranks of means /14")
    for method in (
        ("E2Gen",) + CONTROLS + WIKI_CONTROLS + ("E2Gen vs extended baselines",)
    ):
        expanded = method == "E2Gen vs extended baselines"
        target = "E2Gen" if expanded else method
        refs = BASELINES + (EXTRA,) if expanded else BASELINES
        counts = [rank(scores, target, refs, seed=s)[0] for s in SEEDS]
        p, f = map(sum, zip(*counts))
        both = sum(min(pair) >= 13 for pair in counts)
        mp, mf = rank(scores, target, refs)[0]
        print(f"{method:31} {p:2},{f:2}       {both}/5          {mp:2},{mf:2}")
    for path in args.compare or []:
        compare_run(path, scores, splits)


if __name__ == "__main__":
    main()
