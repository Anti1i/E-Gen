"""Run the frozen E²Gen experiments and matched controls on CPU."""

import argparse
import json
import os
from pathlib import Path

for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"

import torch

from core.correction import correct
from core.protocol import RECIPES, measure, prepare_split, reseed
from core.robust_model import fit

SEEDS = (99185, 96775, 39575, 57019, 34478)
WIKI = ("Chameleon", "Squirrel")


def config(dataset, name):
    if name == "slow":
        return {
            "ego": 0.15,
            "hidden": 256,
            "dropout": 0.65,
            "wd": 0.002,
            "lr": 0.0015,
            "syn": 0.3,
        }
    if name == "regular":
        return {
            "ego": 0.08,
            "hidden": 128,
            "dropout": 0.65,
            "wd": 0.006,
            "lr": 0.001,
            "syn": 0.5,
        }
    if name not in ("standard", "default"):
        raise ValueError(f"Unknown training configuration: {name}")
    wiki = dataset in WIKI
    coauthor = dataset in ("CS", "Physics")
    return {
        "hidden": 128,
        "dropout": 0.35 if wiki else 0.55,
        "lr": 0.012 if dataset == "PubMed" else (0.008 if wiki or coauthor else 0.006),
        "wd": 0.0002 if wiki or coauthor else 0.0005,
        "ego": 0.0 if name == "standard" else (0.02 if wiki else 0.35),
        "syn": 0.2,
    }


def run(
    dataset,
    seed,
    rounds=100,
    *,
    single=False,
    no_synthetic_loss=False,
    no_correction=False,
    wiki_structure="full",
):
    recipe = RECIPES[dataset]
    clients, original, nc, nf, split_hash = prepare_split(dataset, seed)
    names = recipe.get("single", recipe["models"]) if single else recipe["models"]
    predictions, training = [], {}
    for name in names:
        cfg = config(dataset, name)
        if no_synthetic_loss:
            # Keep the draws used by the EBM and the sampler paired with the full run.
            cfg["syn"] = 0.0
        reseed(seed)

        def progress(step, score, name=name):
            print(
                f"{dataset} {seed} {name} round {step}/{rounds} best validation {score:.5f}",
                flush=True,
            )

        z, stats = fit(clients, nc, nf, cfg, rounds, progress)
        predictions.append(z)
        training[name] = dict(config=cfg, **stats)
    logits = [torch.stack(parts).mean(0) for parts in zip(*predictions)]
    mode = wiki_structure if dataset in WIKI else "full"
    output = (
        logits
        if no_correction
        else [correct(c, z, nc, recipe["coeff"], mode) for c, z in zip(clients, logits)]
    )
    return {
        "dataset": dataset,
        "seed": seed,
        "rounds": rounds,
        "split_hash": split_hash,
        "runtime_torch": str(torch.__version__),
        "training": training,
        "split": recipe["split"],
        "coeff": None if no_correction else recipe["coeff"],
        "wiki_structure": mode,
        "uncorrected": measure(original, logits, nc),
        "metrics": measure(original, output, nc),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets", nargs="+", choices=list(RECIPES), default=list(RECIPES)
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument(
        "--single", action="store_true", help="Use the standard single fit on Cora"
    )
    parser.add_argument(
        "--no-synthetic-loss",
        action="store_true",
        help="Keep the sampler and zero its loss",
    )
    parser.add_argument(
        "--no-correction", action="store_true", help="Evaluate the averaged raw logits"
    )
    parser.add_argument(
        "--wiki-structure",
        choices=["full", "ignore-exact", "off"],
        default="full",
        help="Change structural voting for Chameleon and Squirrel only",
    )
    args = parser.parse_args()
    if args.rounds < 2 or any(s < 0 or s >= 2**32 for s in args.seeds):
        parser.error("Use at least two rounds and unsigned 32-bit seeds")
    if args.wiki_structure != "full" and (
        args.no_correction or not set(args.datasets).intersection(WIKI)
    ):
        parser.error(
            "The structural control requires correction and a Wikipedia dataset"
        )
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    variant = ["single"] if args.single else []
    if args.no_synthetic_loss:
        variant.append("no-synthetic-loss")
    if args.no_correction:
        variant.append("raw")
    if args.wiki_structure != "full":
        variant.append("wiki-" + args.wiki_structure)
    folder = args.output / ("_".join(variant) or "full") / f"{args.rounds}-rounds"
    folder.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        for dataset in args.datasets:
            row = run(
                dataset,
                seed,
                args.rounds,
                single=args.single,
                no_synthetic_loss=args.no_synthetic_loss,
                no_correction=args.no_correction,
                wiki_structure=args.wiki_structure,
            )
            path = folder / f"{dataset}_{seed}.json"
            tmp = path.with_suffix(".part")
            tmp.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
            tmp.replace(path)
            print(path, row["metrics"], flush=True)


if __name__ == "__main__":
    main()
