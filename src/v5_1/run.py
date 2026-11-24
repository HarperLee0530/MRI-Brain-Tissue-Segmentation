"""Run the fixed V5.1 mask study and the conditional KNN benchmark."""
import argparse
from collections import Counter
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.data import load_data
from src.v5.masks import quality, select
from src.v5.run import ROOT, downstream
from src.v5_1.masks import Recipe, finish, prefix
from v3.run import configure_data, read, write

CONFIG = ROOT / "configs/v5_1/experiment.json"
CLASSES = ("Other", "CSF", "GM", "WM")


def operation_row(sid, name, operation, before, after, truth):
    added = np.bincount(truth[after & ~before], minlength=4)
    removed = np.bincount(truth[before & ~after], minlength=4)
    return dict(subject=sid, mask=name, operation=operation,
                **{f"{direction}_{cls}": int(count) for direction, counts in
                   (("added", added), ("removed", removed))
                   for cls, count in zip(CLASSES, counts)})


def mask_study(out, ids, config, historical):
    recipes = {name: Recipe(**values) for name, values in config["candidates"].items()}
    if len({(x.erosion_radius_mm, x.dilation_radius_mm) for x in recipes.values()}) != 1:
        raise ValueError("The fixed study must share a morphological prefix")
    snapshots = []
    for sid in ids:
        checkpoint = out / "checkpoints" / "mask" / f"{sid}.json"
        cache = out / "cache"
        cache.mkdir(parents=True, exist_ok=True)
        if checkpoint.exists() and all((cache / f"{sid}_{name}.npz").is_file() for name in recipes):
            snapshots.append(read(checkpoint))
            continue
        started = perf_counter()
        image, truth, spacing = load_data.load_subject(sid)
        previous = np.zeros_like(truth, dtype=bool)
        common = []
        for step, mask in prefix(image, spacing, recipes["M0"]):
            common.append(operation_row(sid, "M0", step, previous, mask, truth))
            previous = mask
        dilated = previous
        quality_rows, operations, overlaps = [], [], []
        baseline_slice_added = None
        for name, recipe in recipes.items():
            operations.extend(dict(row, mask=name) for row in common)
            previous = dilated
            for step, mask in finish(dilated, spacing, recipe):
                operations.append(operation_row(sid, name, step, previous, mask, truth))
                if name == "M0" and step == "slice_fill":
                    baseline_slice_added = mask & ~previous
                if step == "volume_fill":
                    additions = mask & ~previous
                    overlaps.append(dict(subject=sid, mask=name, volume_added=int(additions.sum()),
                                         m0_slice_added=int(baseline_slice_added.sum()),
                                         overlap=int((additions & baseline_slice_added).sum())))
                previous = mask
            if mask.dtype != bool or mask.shape != image.shape or image.shape != truth.shape:
                raise ValueError(f"Invalid mask geometry for {sid} {name}")
            if name == "M0":
                np.testing.assert_array_equal(mask, load_data.foreground_mask(image, spacing))
                original = historical / "cache" / f"{sid}_M0.npz"
                if original.exists():
                    with np.load(original, allow_pickle=False) as stored:
                        np.testing.assert_array_equal(mask, stored["mask"])
            quality_rows.append(dict(subject=sid, mask=name, **quality(mask, truth, spacing)))
            path = cache / f"{sid}_{name}.npz"
            temporary = path.with_suffix(".tmp")
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, mask=mask)
            os.replace(temporary, path)
        part = dict(quality=quality_rows, operations=operations, overlaps=overlaps,
                    seconds=perf_counter() - started)
        write(checkpoint, part)
        snapshots.append(part)
        print(f"Mask-only {sid}: {part['seconds']:.1f}s", flush=True)
    table = pd.DataFrame([r for part in snapshots for r in part["quality"]])
    index = table.set_index(["mask", "subject"])
    for filename, field in (("mask_operation_diagnostics", "operations"), ("volume_fill_overlap", "overlaps")):
        pd.DataFrame([r for part in snapshots for r in part[field]]).to_csv(out / f"{filename}.csv", index=False)
    table.to_csv(out / "mask_quality_per_subject.csv", index=False)
    table.groupby("mask").mean(numeric_only=True).to_csv(out / "mask_quality_summary.csv")
    pd.concat({name: index.loc[name] - index.loc["M0"] for name in recipes},
              names=["mask"]).to_csv(out / "mask_paired_deltas.csv")
    return index, sum(part["seconds"] for part in snapshots)


def historical_operations(historical, out):
    frame = pd.read_csv(historical / "mask_operation_diagnostics.csv").query("mask == 'M0'")
    rows = []
    for step, group in frame.groupby("operation", sort=False):
        row = {"operation": step}
        for direction in ("added", "removed"):
            counts = np.asarray(group[direction].map(json.loads).tolist()).sum(axis=0)
            row.update({f"{direction}_{cls}": int(n) for cls, n in zip(CLASSES, counts)})
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "historical_operation_totals.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["audit", "benchmark", "full"])
    parser.add_argument("--data-root", type=Path, default=ROOT)
    args = parser.parse_args()
    config = read(CONFIG)
    configure_data(args.data_root.resolve())
    historical = ROOT / "results/v5" / config["baseline_run"]
    v3 = ROOT / "results/v3/full" / config["v3_run"]
    v4 = ROOT / "results/v4/full" / config["v4_run"]
    folds = read(historical / "manifest.json")["folds"]
    ids = load_data.subjects()
    if Counter(sid for fold in folds for sid in fold["test"]) != Counter(ids):
        raise ValueError("Archived outer folds do not match IBSR subjects")
    inputs = [CONFIG, *Path(__file__).parent.glob("*.py"), *load_data.RAW.glob("*/*"),
              load_data.ROOT / "data/metadata/alignment_verified.json",
              *(ROOT / "src/v5").glob("*.py"), *(ROOT / "v3").glob("*.py"),
              *(ROOT / "v4").glob("*.py"), ROOT / "src/data/load_data.py",
              ROOT / "src/v2/metrics.py", ROOT / "v3/config.json", ROOT / "v4/config.json",
              *historical.glob("*.csv"), historical / "manifest.json",
              *historical.glob("selection/*.json"), *v3.glob("selection/*.json"),
              *v4.glob("selection/*.json"), v3 / "per_subject.csv", v4 / "per_subject.csv"]
    hashes = {}
    for path in sorted(inputs):
        if path.is_file():
            with path.open("rb") as stream:
                hashes[path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT)
                       else "external/" + "/".join(path.parts[-3:])] = file_digest(stream, "sha256").hexdigest()
    run_id = sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:12]
    out = ROOT / "results/v5_1" / run_id
    print("Run ID:", run_id, flush=True)
    with threadpool_limits(limits=1):
        if args.stage == "audit":
            index, runtime = mask_study(out, ids, config, historical)
            historical_operations(historical, out)
            reference = pd.read_csv(historical / "mask_quality_per_subject.csv").query("mask == 'M0'").set_index("subject")
            pd.testing.assert_frame_equal(index.loc["M0"], reference[index.columns], check_exact=False)
            choices = {}
            for fold in folds:
                f = fold["fold"]
                record = read(historical / "selection" / f"f{f}.json")
                train, val = record["train"], record["validation"]
                if fold != record["outer"] or set(train) & set(val) or set(train + val) != set(fold["train"]):
                    raise ValueError("Archived inner partition mismatch")
                decision = select(index, val, config)
                choices[f] = decision["selected"]
                write(out / "selection" / f"f{f}.json", dict(**decision, train=train, outer=fold))
            commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
            write(out / "manifest.json", dict(run_id=run_id, git_commit=commit, config=config,
                                              inputs=hashes, folds=folds))
            write(out / "mask_acceptance.json", dict(subjects=len(ids), candidate_rows=len(index),
                                                     historical_m0_equal=True, selection=choices,
                                                     mask_seconds=runtime))
            print("Selections:", choices, flush=True)
            return
        selection = read(out / "mask_acceptance.json")["selection"]
        eligible = [int(f) for f, name in selection.items() if name != "M0"]
        if args.stage == "benchmark":
            if not eligible:
                print("No eligible replacement; benchmark skipped.")
                return
            f = min(eligible)
            downstream(out, f, folds, v3, v4)
            timing = read(out / "checkpoints" / f"f{f}.json")["timing"]
            benchmark = dict(fold=f, mask=selection[str(f)], **timing,
                             eligible_folds=eligible, estimated_seconds=timing["seconds"] * len(eligible))
            write(out / "benchmark.json", benchmark)
            print(json.dumps(benchmark), flush=True)
        else:
            downstream(out, None, folds, v3, v4)


if __name__ == "__main__":
    main()
