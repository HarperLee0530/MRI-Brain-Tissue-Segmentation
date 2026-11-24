"""Resolve and verify archived or frozen-recipe prediction volumes."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import load_data
from src.preprocessing.noise import add_noise, noise_seed, reference_intensity
from src.v2.metrics import confusion
from v3.run import Bank, ROOT, fit, read, score
from v4.gate import GateSpec, combine, fit_gate, training_plan, vote_counts
from v4.run import spec_from
from v4_reproduce import FORMAL, records

V1 = ROOT / "results/v2/rescored_v1/ded950afe508/per_subject.csv"
V2 = ROOT / "results/v2/experiments/full/36f4c55febf9/tables/per_subject.csv"
V41 = ROOT / "results/v4_1/full/f605e4f4f142"
NAMES = ("V1 K-Means", "V1 KNN", "V2 KNN", "V3", "V4 G3", "V4.1")
RUNS = ("db7ef88cac23", "db7ef88cac23", "36f4c55febf9", "667641b258c8",
        FORMAL.name, V41.name)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def included(table, **fields):
    for key, value in fields.items():
        table = table[table[key].eq(value)]
    return table


class Provider:
    def __init__(self, artifacts, output):
        self.artifacts, self.output = Path(artifacts), Path(output)
        self.cfg, self.folds, self.table = records()
        self.tables = [pd.read_csv(p) for p in (V1, V2, V41 / "per_subject.csv")]
        self.plans = read(V41 / "conservative_selection.json")
        self.evidence = {}
        self.output.mkdir(exist_ok=True, parents=True)

    def row(self, name, sid, level):
        if name.startswith("V1"):
            table = included(self.tables[0], algorithm="KNN" if name.endswith("KNN") else "KMeans", group="A")
        elif name == "V2 KNN":
            table = included(self.tables[1], phase="selected", algorithm="KNN", method="nested_selected")
        elif name == "V4.1":
            table = included(self.tables[2], group="R2")
        else:
            table = included(self.table, group="G0" if name == "V3" else "G3")
        match = included(table, subject=sid, noise=level)
        if len(match) != 1:
            raise ValueError(f"No unique formal score for {name}, {sid}, {level}")
        return match.iloc[0]

    def path(self, name, fold, sid, level):
        if name.startswith("V1"):
            alg = "KNN" if name.endswith("KNN") else "KMeans"
            return self.artifacts / f"results/full/{RUNS[0]}/predictions/f{fold}_{sid}_{alg}_A_{level:.2f}.npy"
        if name == "V2 KNN":
            return self.artifacts / f"results/v2/experiments/full/{RUNS[2]}/predictions/selected_f{fold}_KNN_nested_selected_{sid}_{level:.2f}.npy"
        return self.output / f"f{fold}_{sid}_{level:.2f}_{NAMES.index(name)}.npz"

    def checked(self, name, sid, level, truth, path):
        if path.suffix == ".npy":
            pred = np.load(path, allow_pickle=False)
        else:
            with np.load(path, allow_pickle=False) as store:
                pred = store["prediction"]
        row = self.row(name, sid, level)
        expected = np.asarray(json.loads(row.confusion_matrix_4))
        if pred.shape != truth.shape or not np.isin(pred, range(4)).all():
            raise ValueError(f"Invalid prediction geometry or labels: {path}")
        actual = confusion(truth, pred)
        same = bool(np.array_equal(actual, expected))
        sha = digest(path)
        archive_sha = row.get("prediction_sha256")
        matched = same and (not isinstance(archive_sha, str) or sha == archive_sha)
        self.evidence[(sid, level, name)] = dict(model=name, run=RUNS[NAMES.index(name)], fold=int(row.fold),
                                               path=str(path), sha256=sha, matrix_matched=same,
                                               matrix_delta=(actual-expected).tolist(),
                                               provenance=("verified original archive" if path.suffix == ".npy" else
                                                           "matrix-matched frozen-recipe refit") if matched else
                                               "isolated mismatch")
        return pred if matched else None

    def fetch(self, sid, level=0., models=NAMES):
        image, truth, spacing = load_data.load_subject(sid)
        mask = load_data.foreground_mask(image, spacing)
        f = next(f["fold"] for f in self.folds if sid in f["test"])
        result = {}
        for name in models:
            path = self.path(name, f, sid, level)
            if path.exists():
                checked = self.checked(name, sid, level, truth, path)
                if checked is not None:
                    result[name] = checked
        display_image = image if not level else add_noise(
            image, level, noise_seed(self.cfg["seed"], sid), reference_intensity(image, mask))
        return display_image, truth, spacing, mask, result

    def prepare(self, cases):
        """Fit once per requested fold and reuse vote prefixes for V4 and V4.1."""
        cfg = self.cfg
        for fold in self.folds:
            f = fold["fold"]
            pending = [(sid, dose) for sid, dose in cases if sid in fold["test"] and
                       not all(self.path(n, f, sid, dose).exists() for n in NAMES[3:])]
            if not pending:
                continue
            recipe = read(ROOT / f"results/v3/full/{cfg['v3_run']}/selection/fold_{f}.json")
            spec = spec_from(recipe["specs"][recipe["selection"]["selected"]])
            plan = read(FORMAL / "selection" / f"f{f}.json")["G3"]
            newer = self.plans[str(f)]["new"]["spec"]
            bank = Bank(cfg["v3"])
            seed = cfg["seed"] + f
            train = fold["train"]
            tissue = fit(bank, train, spec, cfg["v3"]["budget"]["full"], seed, cfg["v3"]["k"])
            gate = GateSpec(**plan) if plan else None
            model = None
            if gate:
                samples = training_plan(bank, train, cfg["gate_budget"]["full"], seed, gate.sampling)
                model = fit_gate(bank, samples, gate.group, max(cfg["k"]))
            for sid, dose in pending:
                _, _, _, mask = bank.subject(sid)
                _, predictions, _ = score(bank, tissue, sid, spec, dose, [None], keep=True)
                base = predictions[None]
                votes = vote_counts(bank, sid, gate.group, dose, model, cfg["k"],
                                    cfg["v3"]["batch"]) if gate else {}
                output = [base]
                for policy in (plan, newer):
                    if policy:
                        assert gate and all(policy[k] == plan[k] for k in ("group", "k", "sampling"))
                        output.append(combine(base, mask, votes[policy["k"]], policy["k"], policy["threshold"]))
                    else:
                        output.append(base)
                for name, volume in zip(NAMES[3:], output):
                    path = self.path(name, f, sid, dose)
                    temp = path.with_suffix(".tmp")
                    with temp.open("wb") as stream:
                        np.savez_compressed(stream, prediction=volume)
                    temp.replace(path)
                print(f"Frozen fit: fold {f}, {sid}, noise={dose:.2f}", flush=True)
            for method in (bank.subject, bank.channels, bank.indices, bank.training_features):
                method.cache_clear()
