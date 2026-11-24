"""Run the mask audit and clean downstream ablation in separate stages."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.data import load_data
from src.data.splits import make_folds
from src.v2.metrics import VERSION, confusion
from src.v5.masks import operations, quality, select
from v3.run import Bank, Spec, configure_data, fit, read, score, write
from v4.gate import GateSpec, combine, evaluate, fit_gate, training_plan, vote_counts

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/v5/experiment.json"


def audit(out, config, ids, folds, v4):
    rows, diagnostics = [], []
    for sid in ids:
        image, truth, spacing = load_data.load_subject(sid)
        baseline = load_data.foreground_mask(image, spacing)
        for name, radius in config["radii_mm"].items():
            previous = np.zeros_like(baseline)
            for operation, mask in operations(image, spacing, radius, name not in config["omit_dilation"]):
                added, removed = mask & ~previous, previous & ~mask
                diagnostics.append(dict(subject=sid, mask=name, operation=operation,
                                        added=np.bincount(truth[added], minlength=4).tolist(),
                                        removed=np.bincount(truth[removed], minlength=4).tolist()))
                previous = mask
            if name == "M0":
                np.testing.assert_array_equal(mask, baseline)
            rows.append(dict(subject=sid, mask=name, zero_intensity=int((mask & (image == 0)).sum()),
                             **quality(mask, truth, spacing)))
            target = out / "cache" / f"{sid}_{name}.npz"
            target.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(target, mask=mask)
        print("Mask audit:", sid, flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(out / "mask_quality_per_subject.csv", index=False)
    table.groupby("mask").mean(numeric_only=True).to_csv(out / "mask_quality_summary.csv")
    pd.DataFrame(diagnostics).to_csv(out / "mask_operation_diagnostics.csv", index=False)
    for fold in folds:
        f = fold["fold"]
        archive = read(v4 / "selection" / f"f{f}.json")
        train, val = archive["training"], archive["validation"]
        if (set(train) & set(val) or set(train + val) != set(fold["train"])
                or set(archive["test"]) != set(fold["test"])):
            raise ValueError("Archived inner split does not match outer folds")
        decision = select(table.set_index(["mask", "subject"]), val, config)
        write(out / "selection" / f"f{f}.json", dict(**decision, train=train, outer=fold))


class RefinedBank(Bank):
    def __init__(self, config, cache, name):
        super().__init__(config)
        self.cache, self.name = cache, name
        self.subjects = {}

    def subject(self, sid):
        if sid not in self.subjects:
            image, truth, spacing = load_data.load_subject(sid)
            with np.load(self.cache / f"{sid}_{self.name}.npz", allow_pickle=False) as stored:
                mask = stored["mask"]
            self.subjects[sid] = image, truth, spacing, mask
        return self.subjects[sid]

    def clear(self):
        for method in (self.channels, self.indices, self.training_features):
            method.cache_clear()
        self.subjects.clear()

def prediction_path(root, fold, sid, group):
    return root / "predictions" / f"f{fold}_{group}_{sid}.npz"


def generate(out, fold, v3, v4, cfg3, cfg4, name, groups):
    f = fold["fold"]
    recipe = read(v3 / "selection" / f"fold_{f}.json")
    gate = read(v4 / "selection" / f"f{f}.json")["G3"]
    frozen = recipe["specs"][recipe["selection"]["selected"]]
    spec = Spec(**dict(frozen, local=tuple(frozen["local"])))
    bank = RefinedBank(cfg3, out / "cache", name)
    started = time.perf_counter()
    try:
        fitted = fit(bank, fold["train"], spec, cfg3["budget"]["full"], cfg3["seed"] + f, cfg3["k"])
        gate_spec = GateSpec(**gate) if gate else None
        plan = (training_plan(bank, fold["train"], cfg4["gate_budget"]["full"],
                              cfg4["seed"] + f, gate_spec.sampling) if gate_spec else {})
        gate_fit = fit_gate(bank, plan, gate_spec.group, max(cfg4["k"])) if gate_spec else None
        rows = {}
        for sid in fold["test"]:
            _, truth, _, mask = bank.subject(sid)
            _, predicted, _ = score(bank, fitted, sid, spec, 0., [None], keep=True)
            base = predicted[None]
            gated = base if not gate_spec else combine(
                base, mask, vote_counts(bank, sid, gate_spec.group, 0., gate_fit, cfg4["k"],
                                        cfg3["batch"])[gate_spec.k], gate_spec.k, gate_spec.threshold)
            rows[sid] = {}
            for group, pred in zip(groups, (base, gated)):
                path = prediction_path(out, f, sid, group)
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(path, prediction=pred)
                with np.load(path, allow_pickle=False) as saved:
                    np.testing.assert_array_equal(confusion(truth, saved["prediction"]), confusion(truth, pred))
                rows[sid][group] = evaluate(truth, pred, base, mask)
        return rows, dict(seconds=time.perf_counter() - started, tissue=fitted[2],
                          gate=gate, gate_samples={sid: sample[2] for sid, sample in plan.items()},
                          tissue_inferences=len(rows), gate_inferences=len(rows) if gate else 0)
    finally:
        bank.clear()


def downstream(out, selected, folds, v3, v4):
    cfg3, cfg4 = read(ROOT / "v3/config.json"), read(ROOT / "v4/config.json")
    archived = pd.read_csv(v4 / "per_subject.csv")
    archived = archived[archived.noise.eq(0)].set_index(["fold", "subject", "group"])
    v3_rows = pd.read_csv(v3 / "per_subject.csv")
    v3_rows = v3_rows[v3_rows.noise.eq(0) & v3_rows.method.eq("selected")].set_index(["fold", "subject"])
    for fold in folds:
        f = fold["fold"]
        if selected is not None and selected != f:
            continue
        checkpoint = out / "checkpoints" / f"f{f}.json"
        if checkpoint.exists():
            continue
        name = read(out / "selection" / f"f{f}.json")["selected"]
        baseline = {}
        for sid in fold["test"]:
            _, truth, _ = load_data.load_subject(sid)
            a, c = [archived.loc[(f, sid, group)].to_dict() for group in ("G0", "G3")]
            if json.loads(a["confusion_matrix_4"]) != json.loads(v3_rows.loc[(f, sid), "confusion_matrix_4"]):
                raise ValueError(f"V3/V4 baseline mismatch for {sid}")
            for row in (a, c):
                np.testing.assert_array_equal(np.asarray(json.loads(row["confusion_matrix_4"])).sum(axis=1),
                                              np.bincount(truth.ravel(), minlength=4))
                if row["metric_version"] != VERSION:
                    raise ValueError("Historical metric version mismatch")
            baseline[sid] = dict(A=a, C=c)
        refined, timing = (generate(out, fold, v3, v4, cfg3, cfg4, name, ("B", "D"))
                           if name != "M0" else ({sid: dict(B=r["A"], D=r["C"])
                                                  for sid, r in baseline.items()},
                                                 dict(seconds=0, tissue_inferences=0, gate_inferences=0)))
        records = []
        for sid in fold["test"]:
            for group, row in (baseline[sid] | refined[sid]).items():
                matrix = row["confusion_matrix_4"]
                matrix = np.asarray(json.loads(matrix) if isinstance(matrix, str) else matrix)
                fields = {k: row[k] for k in ("macro_f1", "background_false_positive_rate", "tissue_recall",
                                               *(f"{t}_{m}" for t in ("CSF", "GM", "WM")
                                                 for m in ("precision", "recall", "f1")))}
                records.append(dict(fold=f, subject=sid, group=group,
                                    mask=name if group in ("B", "D") else "M0",
                                    confusion_matrix_4=matrix.tolist(), predicted_voxels=int(matrix[:, 1:].sum()),
                                    **fields))
        write(checkpoint, dict(rows=records, timing=timing))
        print(f"Fold {f}: {name}, {timing['seconds']:.1f} seconds", flush=True)
    completed = [read(p) for p in sorted((out / "checkpoints").glob("f*.json"))]
    table = pd.DataFrame([r for part in completed for r in part["rows"]])
    if len(completed) == 5 and len(table) == 80 and not table.duplicated(["subject", "group"]).any():
        table.to_csv(out / "per_subject.csv", index=False)
        metrics = table.select_dtypes("number").drop(columns="fold").columns
        table.groupby("group")[list(metrics)].agg(["mean", "std"]).to_csv(out / "summary.csv")
        wide = table.pivot(index=["fold", "subject"], columns="group", values=list(metrics))
        pd.concat({f"{b}_minus_{a}": wide.xs(b, axis=1, level=1) - wide.xs(a, axis=1, level=1)
                   for b, a in (("B", "A"), ("D", "C"), ("C", "A"), ("D", "B"))}, axis=1).to_csv(out / "paired.csv")
        write(out / "acceptance.json", dict(subjects=20, folds=5, rows=80, clean_only=True,
                                           metric_version=VERSION, timings=[p["timing"] for p in completed]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["audit", "benchmark", "full"])
    parser.add_argument("--data-root", type=Path, default=ROOT)
    args = parser.parse_args()
    config = read(CONFIG)
    configure_data(args.data_root.resolve())
    ids = load_data.subjects()
    folds = make_folds(ids)
    v3 = ROOT / "results/v3/full" / config["v3_run"]
    v4 = ROOT / "results/v4/full" / config["v4_run"]
    digest = hashlib.sha256()
    for path in sorted([CONFIG, *Path(__file__).parent.glob("*.py"),
                        *load_data.RAW.glob("*/*"), *sorted(v3.glob("selection/*.json")),
                        *sorted(v4.glob("selection/*.json")), ROOT / "v3/config.json",
                        ROOT / "v4/config.json"]):
        if path.is_file():
            digest.update(path.name.encode())
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    run_id = digest.hexdigest()[:12]
    out = ROOT / "results/v5" / run_id
    print("Run ID:", run_id, flush=True)
    with threadpool_limits(limits=1):
        if args.stage == "audit":
            audit(out, config, ids, folds, v4)
            write(out / "manifest.json", dict(run_id=run_id, folds=folds, config=config))
        else:
            if not (out / "manifest.json").exists():
                raise SystemExit("Run the audit stage first")
            downstream(out, 0 if args.stage == "benchmark" else None, folds, v3, v4)


if __name__ == "__main__":
    main()
