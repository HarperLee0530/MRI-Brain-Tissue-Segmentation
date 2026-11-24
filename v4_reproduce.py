"""Verify archived V4 scores or fit the frozen G3 recipes in a separate output."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.data.load_data import load_subject
from src.v2.metrics import VERSION, confusion, from_confusion
from v3.run import Bank, ROOT, configure_data, fit, read, score, write
from v4.gate import GateSpec, combine, fit_gate, training_plan, vote_counts
from v4.run import spec_from

FORMAL = ROOT / "results/v4/full/938375f4829c"
POLICY = [(5, .15), None, (5, .25), (21, .50), (21, .35)]
FIELDS = ("macro_f1", "CSF_f1", "GM_f1", "WM_f1", "CSF_recall",
          "background_false_positive_rate", "tissue_recall")


def records():
    manifest = read(FORMAL / "manifest.json")
    config = manifest["config"]
    table = pd.read_csv(FORMAL / "per_subject.csv")
    folds = manifest["folds"]
    if len(folds) != 5 or len({s for f in folds for s in f["test"]}) != 20:
        raise ValueError("Unexpected archived folds")
    for fold, expected in zip(folds, POLICY, strict=True):
        f = fold["fold"]
        plan = read(FORMAL / "selection" / f"f{f}.json")
        gate = plan["G3"]
        policy = None if expected is None else dict(group="G2", sampling="natural", k=expected[0],
                                                     threshold=expected[1])
        if gate != policy or set(plan["test"]) != set(fold["test"]):
            raise ValueError(f"Archived policy mismatch in fold {f}")
        if set(plan["training"]) & set(plan["validation"]) or set(
                plan["training"] + plan["validation"]) != set(fold["train"]):
            raise ValueError(f"Archived inner split mismatch in fold {f}")
    return config, folds, table


def verify(out, config, folds, table):
    expected = {(f["fold"], sid, noise, group) for f in folds for sid in f["test"]
                for noise in config["v3"]["noise"]
                for group in (("G0", "G1", "G2", "G3") if noise == 0 else ("G0", "G3"))}
    keys = list(table[["fold", "subject", "noise", "group"]].itertuples(index=False, name=None))
    if len(keys) != len(expected) or set(keys) != expected or set(table.metric_version) != {VERSION}:
        raise ValueError("Archived result coverage or metric version mismatch")
    totals = {sid: np.bincount(load_subject(sid)[1].ravel(), minlength=4) for sid in table.subject.unique()}
    for row in table.itertuples(index=False):
        matrix = np.array(json.loads(row.confusion_matrix_4))
        np.testing.assert_array_equal(matrix.sum(axis=1), totals[row.subject])
        calculated = from_confusion(matrix)
        calculated["tissue_recall"] = matrix[1:, 1:].sum() / matrix[1:, :].sum()
        np.testing.assert_allclose([calculated[k] for k in FIELDS], [getattr(row, k) for k in FIELDS], atol=1e-12)
    summary = pd.read_csv(FORMAL / "summary.csv", header=[0, 1], index_col=[0, 1])
    for key, group in table.groupby(["group", "noise"]):
        for field in FIELDS:
            np.testing.assert_allclose(group[field].agg(["mean", "std"]),
                                       summary.loc[key, [(field, "mean"), (field, "std")]], atol=1e-12)
    clean = table[table.noise.eq(0)].pivot(index="subject", columns="group", values=list(FIELDS))
    g3 = clean.xs("G3", axis=1, level=1)
    delta = g3.macro_f1 - clean["macro_f1"]["G0"]
    result = dict(rows=len(keys), subjects=len(totals), run_id=FORMAL.name,
                  g3=g3.mean().to_dict(), paired_gain=float(delta.mean()),
                  improved=int((delta > 0).sum()), tied=int((delta == 0).sum()),
                  declined=int((delta < 0).sum()))
    write(out / "archived_verification.json", result)
    print(json.dumps(result, indent=2))


def replay(out, mode, fold, config, table):
    f = fold["fold"]
    v3 = config["v3"]
    root = ROOT / "results/v3/full" / config["v3_run"]
    recipe = read(root / "selection" / f"fold_{f}.json")
    spec = spec_from(recipe["specs"][recipe["selection"]["selected"]])
    policy = read(FORMAL / "selection" / f"f{f}.json")["G3"]
    gate = GateSpec(**policy) if policy else None
    bank = Bank(v3)
    train = fold["train"][:4] if mode == "smoke" else fold["train"]
    tests = fold["test"][:1] if mode == "smoke" else fold["test"]
    if set(train) & set(tests):
        raise ValueError("Training and testing overlap")
    seed = config["seed"] + f
    tissue = fit(bank, train, spec, v3["budget"][mode], seed, v3["k"])
    gate_fit = None
    if gate:
        samples = training_plan(bank, train, config["gate_budget"][mode], seed, gate.sampling)
        gate_fit = fit_gate(bank, samples, gate.group, max(config["k"]))
    archive = table.set_index(["fold", "subject", "noise", "group"])
    rows = []
    for sid in tests:
        _, truth, _, mask = bank.subject(sid)
        for level in ([0.] if mode == "smoke" else v3["noise"]):
            _, predictions, _ = score(bank, tissue, sid, spec, level, [None], keep=True)
            baseline = predictions[None]
            pred = baseline if not gate else combine(
                baseline, mask, vote_counts(bank, sid, gate.group, level, gate_fit,
                                            config["k"], v3["batch"])[gate.k], gate.k, gate.threshold)
            for group, volume in (("G0", baseline), ("G3", pred)):
                path = out / "predictions" / f"f{f}_{sid}_{level:.2f}_{group}.npz"
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(path, prediction=volume)
                with np.load(path, allow_pickle=False) as saved:
                    matrix = confusion(truth, saved["prediction"])
                exact = None
                if mode == "full":
                    row = archive.loc[(f, sid, level, group)]
                    exact = bool(np.array_equal(matrix, json.loads(row.confusion_matrix_4)))
                rows.append(dict(subject=sid, group=group, noise=level, archive_matrix_equal=exact,
                                 confusion=matrix.tolist(), macro_f1=from_confusion(matrix)["macro_f1"]))
    write(out / f"fold_{f}.json", dict(mode="smoke" if mode == "smoke" else "frozen_recipe_refit",
                                       fold=f, train=train, gate=policy, predictions=rows))
    print(f"{mode} fold {f}: saved and rescored {len(rows)} predictions", flush=True)
    for method in (bank.subject, bank.channels, bank.indices, bank.training_features):
        method.cache_clear()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["verify", "smoke", "replay"])
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fold", type=int, choices=range(5))
    args = parser.parse_args()
    out = args.output.resolve()
    if out.is_relative_to(ROOT / "results") or (out.exists() and any(out.iterdir())):
        parser.error("Use a new or empty output directory outside the tracked results tree")
    if args.stage == "smoke" and args.fold not in (None, 0):
        parser.error("Smoke uses the fixed fold 0")
    configure_data(args.data_root.resolve())
    config, folds, table = records()
    with threadpool_limits(limits=1):
        if args.stage == "verify":
            verify(out, config, folds, table)
        else:
            selected = [folds[args.fold if args.fold is not None else 0]] if (
                args.stage == "smoke" or args.fold is not None) else folds
            for fold in selected:
                replay(out, "smoke" if args.stage == "smoke" else "full", fold, config, table)


if __name__ == "__main__":
    main()
