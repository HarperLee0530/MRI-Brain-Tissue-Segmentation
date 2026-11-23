"""Run frozen V3 candidates with subject-level nested validation and recovery."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from threadpoolctl import threadpool_limits

from src.data import load_data
from src.data.splits import inner_split, make_folds
from src.preprocessing.noise import add_noise, noise_seed, reference_intensity
from src.v2.experiment import fingerprint as v2_fingerprint
from src.v2.metrics import VERSION, confusion, from_confusion
from v3.methods import Spec, build_features, decide, fit_scale, sample_indices, scale_features

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "v3/config.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def configure_data(source):
    load_data.RAW = source / "data/raw/20Normals_T1_analyze"
    if (source / "data/metadata/alignment_verified.json").read_bytes() != (
            ROOT / "data/metadata/alignment_verified.json").read_bytes():
        raise ValueError("Data directory has different alignment evidence")
    load_data.ROOT = source
    load_data._MASK_CACHE.clear()


def partition(fold, seed):
    train, test = set(fold["train"]), set(fold["test"])
    if not test or train & test or len(test) != len(fold["test"]):
        raise ValueError("Invalid outer partition")
    inner, val = inner_split(fold["train"], seed + fold["fold"])
    if set(inner) & set(val) or set(inner + val) != train:
        raise ValueError("Invalid inner partition")
    return inner, val


class Bank:
    def __init__(self, config):
        self.config = config

    @lru_cache(maxsize=20)
    def subject(self, sid):
        x, y, spacing = load_data.load_subject(sid)
        mask = load_data.foreground_mask(x, spacing)
        return x, y, spacing, mask

    @lru_cache(maxsize=40)
    def channels(self, sid, normalization, level):
        image, _, spacing, mask = self.subject(sid)
        if level:
            image = add_noise(image, level, noise_seed(self.config["seed"], sid),
                              reference_intensity(image, mask))
        start = time.perf_counter()
        matrix = build_features(image, mask, spacing, Spec(("mean", "std"), normalization),
                                self.config["radius_mm"])
        return matrix, time.perf_counter() - start

    def features(self, sid, spec, level):
        matrix, build_time = self.channels(sid, spec.normalization, level)
        cols = [0, 1, 2, 3] + [{"mean": 4, "std": 5}[name] for name in spec.local]
        # Keep only the active channels when fitting or predicting.
        return np.ascontiguousarray(matrix[:, cols]), build_time, matrix.nbytes

    @lru_cache(maxsize=120)
    def indices(self, sid, budget, seed, target):
        _, truth, _, mask = self.subject(sid)
        selected = sample_indices(mask, truth, budget, noise_seed(seed, sid), target)
        active = np.flatnonzero(mask.ravel())
        return np.searchsorted(active, selected), truth.ravel()[selected]

    @lru_cache(maxsize=40)
    def training_features(self, sid, normalization, local, budget, seed, target):
        positions, labels = self.indices(sid, budget, seed, target)
        matrix, _ = self.channels(sid, normalization, 0.)
        cols = [0, 1, 2, 3] + [{"mean": 4, "std": 5}[name] for name in local]
        return matrix[np.ix_(positions, cols)], labels


def fit(bank, ids, spec, budget, seed, k):
    start = time.perf_counter()
    samples = [bank.training_features(sid, spec.normalization, spec.local, budget, seed, spec.csf)
               for sid in ids]
    xx = np.concatenate([x for x, _ in samples])
    yy = np.concatenate([y for _, y in samples])
    if len(yy) < k or set(yy) != {1, 2, 3}:
        raise ValueError("KNN training set lacks samples or a tissue class")
    counts = {sid: np.bincount(y, minlength=4).tolist() for sid, (_, y) in zip(ids, samples)}
    reference = [len(bank.indices(sid, budget, seed, None)[1]) for sid in ids]
    if list(map(sum, counts.values())) != reference:
        raise RuntimeError("Actual supervised budgets diverged")
    scaler, z = fit_scale(xx, spec.spatial)
    model = KNeighborsClassifier(k, algorithm="kd_tree", n_jobs=1).fit(z, yy)
    variances = np.var(z, axis=0, dtype=np.float64)
    share = 2 * variances
    metadata = dict(train=list(ids), spec=asdict(spec), sample_counts=counts, k=k,
                    tissue_totals=np.bincount(yy, minlength=4).tolist(),
                    train_seconds=time.perf_counter()-start, features=xx.shape[1],
                    training_matrix_bytes=int(xx.nbytes),
                    expected_squared_distance_by_channel=share.tolist(),
                    spatial_distance_share=float(share[1:4].sum()/share.sum()) if share.sum() else 0.)
    return scaler, model, metadata


def score(bank, fitted, sid, spec, level, thresholds, keep=False, dummy=None):
    _, y, _, mask = bank.subject(sid)
    labels = y[mask]
    outside = np.bincount(y[~mask], minlength=4)
    if dummy is not None:
        matrix = np.zeros((4, 4), dtype=np.int64)
        matrix[:, 0] = outside
        matrix[:, dummy] += np.bincount(labels, minlength=4)
        return {None: from_confusion(matrix)}, {}, dict(predict_seconds=0.)
    scaler, model, _ = fitted
    active, build_time, cache_bytes = bank.features(sid, spec, level)
    matrices = {t: np.zeros((4, 4), dtype=np.int64) for t in thresholds}
    for matrix in matrices.values():
        matrix[:, 0] = outside
    active_predictions = {t: np.empty(len(labels), np.uint8) for t in thresholds} if keep else {}
    start = time.perf_counter()
    batch = bank.config["batch"]
    for i in range(0, len(labels), batch):
        sl = slice(i, i + batch)
        z = scale_features(scaler, active[sl], spec.spatial)
        distance, indices = model.kneighbors(z)
        decisions = decide(model.classes_[model._y[indices]], distance, thresholds)
        for threshold, pred in decisions.items():
            matrices[threshold] += confusion(labels[sl], pred)
            if keep:
                active_predictions[threshold][sl] = pred
    timing = dict(predict_seconds=time.perf_counter()-start, shared_bank_build_seconds=build_time,
                  active_feature_bytes=active.nbytes, shared_feature_bank_bytes=cache_bytes)
    predictions = {}
    for threshold, labels_hat in active_predictions.items():
        volume = np.zeros(y.shape, dtype=np.uint8)
        volume[mask] = labels_hat
        predictions[threshold] = volume
    return {t: from_confusion(matrix) for t, matrix in matrices.items()}, predictions, timing


def axis_name(value):
    return f"{value:g}"


def candidates(cfg, anchor):
    return {
        "sampling": {f"csf_{axis_name(x)}": replace(anchor, csf=x) for x in cfg["sampling"]},
        "spatial": {f"lambda_{axis_name(x)}": replace(anchor, spatial=x)
                    for x in cfg["spatial"] if x != 1},
        "fusion": {
            "F1": Spec(), "F2": Spec(("mean",)), "F3": Spec(("std",)),
            "F4": Spec(("mean", "std")), "F5": Spec(("mean", "std"), "zscore")
        },
    }


def candidate_plan(bank, cfg, anchor, inner, val, budget, seed):
    groups = candidates(cfg, anchor)
    ordered = {"F0": anchor}
    for entries in groups.values():
        ordered.update(entries)
    scores = {}
    validation_cache = {}

    def measure(name, spec, rejection=(None,)):
        key = spec, rejection
        if key not in validation_cache:
            model = fit(bank, inner, spec, budget, seed, cfg["k"])
            validation_cache[key] = evaluate_thresholds(model, spec, rejection)
        evidence = validation_cache[key]
        scores[name] = {str(t): dict(mean=float(np.mean(list(table.values()))), subjects=table)
                        for t, table in evidence.items()}
        return scores[name]["None"]["mean"]

    def evaluate_thresholds(model, spec, rejection):
        predictions = {sid: score(bank, model, sid, spec, 0., rejection)[0] for sid in val}
        return {t: {sid: metrics[t]["macro_f1"] for sid, metrics in predictions.items()}
                for t in rejection}

    means = {name: measure(name, spec) for name, spec in ordered.items()}
    winners = {family: max(["F0", *group], key=means.get) for family, group in groups.items()}
    recipe = ordered[winners["fusion"]]
    recipe = replace(recipe, csf=ordered[winners["sampling"]].csf,
                     spatial=ordered[winners["spatial"]].spatial)
    finalists = list(dict.fromkeys(["F0", *winners.values()]))
    if recipe not in [ordered[name] for name in finalists]:
        ordered["combined"] = recipe
        means["combined"] = measure("combined", recipe)
        finalists.append("combined")
    selected = max(finalists, key=means.get)
    measure("rejection", ordered[selected], tuple([None, *cfg["rejection"]]))
    threshold = max([None, *cfg["rejection"]], key=lambda t: scores["rejection"][str(t)]["mean"])
    return ordered, dict(inner_train=inner, inner_validation=val, scores=scores, winners=winners,
                         finalists=finalists, selected=selected, threshold=threshold)


def fit_saved(bank, out, f, name, ids, spec, budget, seed, k):
    path = out / "models" / f"f{f}_{name}.joblib"
    if path.exists():
        return joblib.load(path)
    fitted = fit(bank, ids, spec, budget, seed, k)
    temp = path.with_suffix(".tmp")
    joblib.dump(fitted, temp)
    os.replace(temp, path)
    write(path.with_suffix(".json"), fitted[2])
    return fitted


def run_fold(source, out, fold, cfg, mode, anchor):
    configure_data(source)
    with threadpool_limits(limits=1):
        return execute_fold(out, fold, cfg, mode, anchor)


def execute_fold(out, fold, cfg, mode, anchor):
    f = fold["fold"]
    seed = cfg["seed"] + f
    inner, val = partition(fold, cfg["seed"])
    bank = Bank(cfg)
    budget = cfg["budget"][mode]
    plan = out / "selection" / f"fold_{f}.json"
    if plan.exists():
        saved = read(plan)
        ordered = {n: Spec(**dict(s, local=tuple(s["local"]))) for n, s in saved["specs"].items()}
        evidence = saved["selection"]
    else:
        started = time.perf_counter()
        ordered, evidence = candidate_plan(bank, cfg, anchor, inner, val, budget, seed)
        write(plan, dict(specs={n: asdict(s) for n, s in ordered.items()}, selection=evidence,
                         test=fold["test"], selection_seconds=time.perf_counter()-started))
    print(f"{mode} fold {f} inner selection: {evidence['selected']}, rejection={evidence['threshold']}",
          flush=True)
    specs = {"F0": anchor, **{n: s for n, s in ordered.items() if n != "combined" and n != "F0"}}
    cache = {}
    best = ordered[evidence["selected"]]
    for name, spec in [*specs.items(), ("selected", best), ("dummy", anchor)]:
        levels = cfg["noise"] if name in ("F0", "selected", "dummy") else [0.]
        if all((out/"checkpoints"/f"f{f}_{name}_{sid}_{level:.2f}.json").is_file()
               for level in levels for sid in fold["test"]):
            continue
        key = spec
        if key not in cache:
            cache[key] = fit_saved(bank, out, f, name, fold["train"], spec, budget, seed, cfg["k"])
        fitted = cache[key]
        write(out / "models" / f"f{f}_{name}.json", fitted[2])
        for sid in fold["test"]:
            for level in levels:
                stem = f"f{f}_{name}_{sid}_{level:.2f}"
                checkpoint = out / "checkpoints" / (stem + ".json")
                if checkpoint.exists():
                    continue
                is_selected = name == "selected"
                threshold = evidence["threshold"]
                trials = ([None, *cfg["rejection"]] if level == 0 else list(dict.fromkeys([None, threshold]))) \
                    if is_selected else [None]
                dummy = int(np.argmax(fitted[2]["tissue_totals"])) if name == "dummy" else None
                metrics, volumes, timing = score(bank, fitted, sid, spec, level, trials,
                                                 keep=is_selected, dummy=dummy)
                records = [(name, None)]
                if is_selected:
                    records.append(("selected_reject", threshold))
                    if level == 0:
                        records.extend((f"reject_{axis_name(t)}", t) for t in cfg["rejection"])
                    for label, t in records[:2]:
                        with (out/"predictions"/f"f{f}_{label}_{sid}_{level:.2f}.npz").open("wb") as stream:
                            np.savez_compressed(stream, prediction=volumes[t])
                write(checkpoint, [
                    dict(fold=f, subject=sid, method=label, noise=level, threshold=t, dummy_class=dummy,
                         chosen=evidence["selected"] if is_selected else name, **asdict(spec), **timing,
                         train_seconds=0. if dummy else fitted[2]["train_seconds"],
                         model_train=fitted[2]["train"], dimension=fitted[2]["features"],
                         model_training_matrix_bytes=fitted[2]["training_matrix_bytes"],
                         spatial_distance_share=fitted[2]["spatial_distance_share"], **metrics[t])
                    for label, t in records
                ])
        print(f"{mode} fold {f} finished {name}", flush=True)
    bank.subject.cache_clear()
    bank.channels.cache_clear()
    bank.training_features.cache_clear()
    bank.indices.cache_clear()


def verify(out, folds, cfg, mode):
    records = [row for path in sorted((out/"checkpoints").glob("*.json")) for row in read(path)]
    keys = {(r["fold"], r["subject"], r["method"], r["noise"]) for r in records}
    expected = set()
    for fold in folds:
        f = fold["fold"]
        plan = read(out/"selection"/f"fold_{f}.json")
        selection = plan["selection"]
        assert partition(fold, cfg["seed"]) == (selection["inner_train"], selection["inner_validation"])
        assert selection["selected"] == max(selection["finalists"],
                                           key=lambda n: selection["scores"][n]["None"]["mean"])
        names = (set(plan["specs"]) - {"combined"}) | {"selected", "selected_reject", "dummy"}
        names |= {f"reject_{axis_name(t)}" for t in cfg["rejection"]}
        for sid in fold["test"]:
            for name in names:
                levels = cfg["noise"] if name in {"F0", "selected", "selected_reject", "dummy"} else [0.]
                expected.update((f, sid, name, lev) for lev in levels)
    assert len(keys) == len(records) and keys == expected
    truths = {sid: load_data.load_subject(sid)[1] for fold in folds for sid in fold["test"]}
    for row in records:
        f, sid, method, level = row["fold"], row["subject"], row["method"], row["noise"]
        assert set(row["model_train"]) == set(folds[f]["train"]) and sid in folds[f]["test"]
        matrix = np.array(row["confusion_matrix_4"])
        assert matrix.shape == (4, 4) and matrix.sum()==truths[sid].size
        assert np.isclose(row["macro_f1"], from_confusion(matrix)["macro_f1"], atol=1e-12)
        if method in {"selected", "selected_reject"}:
            with np.load(out/"predictions"/f"f{f}_{method}_{sid}_{level:.2f}.npz") as data:
                assert np.array_equal(matrix, confusion(truths[sid], data["prediction"]))
    if mode == "full":
        v2 = ROOT/"results/v2/experiments/full"/cfg["v2_run"]/"tables/per_subject.csv"
        saved = pd.read_csv(v2)
        saved = saved[(saved.phase=="selected") & (saved.algorithm=="KNN")]
        lookup = {(r.subject,r.noise): json.loads(r.confusion_matrix_4) for r in saved.itertuples()}
        # F0 scores compare to the frozen V2 implementation, including KD-tree ties.
        assert all(r["confusion_matrix_4"] == lookup[(r["subject"],r["noise"])]
                   for r in records if r["method"]=="F0"), "F0 predictions differ from the V2 anchor"
    pd.DataFrame(records).to_csv(out/"per_subject.csv", index=False)
    write(out/"acceptance.json", dict(mode=mode, records=len(records), subjects=len(truths),
                                     coverage="passed", split="passed", prediction_rescore="passed",
                                     frozen_V2="exact confusion match" if mode=="full" else "formal only"))
    print(out, flush=True)


def run(source, mode, jobs):
    configure_data(source)
    cfg = read(CONFIG)
    v2_root = ROOT/"results/v2/experiments/full"/cfg["v2_run"]
    frozen = read(v2_root/"manifest.json")
    if v2_fingerprint(frozen["config"]) != cfg["v2_run"]:
        raise ValueError("Source/data differ from the frozen V2 scientific fingerprint")
    audit = []
    anchors = {}
    for fold in frozen["folds"]:
        f = fold["fold"]
        meta = read(v2_root/"models"/f"f{f}_KNN_nested_selected.json")
        assert set(meta["train_subjects"]) == set(fold["train"])
        assert set(meta["test_subjects"]) == set(fold["test"])
        assert meta["selection"]["k"] == cfg["k"]
        assert meta["spec"]["features"] == "spatial" and meta["spec"]["weights"] == "uniform"
        assert meta["spec"]["sampling"] == "original" and meta["spec"]["mask_radius"] == 4
        anchors[f] = Spec(normalization=meta["spec"]["normalization"])
        counts = meta["sample_counts"]
        audit.append(dict(fold=f, counts=counts, csf_share=counts[1]/sum(counts),
                          normalization=anchors[f].normalization))
    folds = frozen["folds"] if mode == "full" else make_folds(load_data.subjects()[:4],2,cfg["seed"])
    if mode == "smoke":
        anchors = {f["fold"]: Spec(normalization="zscore") for f in folds}
    digest = hashlib.sha256()
    for path in sorted((ROOT/"v3").glob("*.py")) + [CONFIG]:
        if path.name != "report.py":
            digest.update(path.read_bytes())
    digest.update(cfg["v2_run"].encode())
    for row in audit:
        digest.update(json.dumps(row, sort_keys=True).encode())
    session = digest.hexdigest()[:12]
    out = ROOT/"results/v3"/mode/session
    if mode == "full":
        assert read(ROOT/"results/v3/smoke"/session/"acceptance.json")["mode"] == "smoke"
    for dirname in ["models","checkpoints","predictions","selection"]:
        (out/dirname).mkdir(parents=True, exist_ok=True)
    write(out/"manifest.json", dict(mode=mode, run_id=session, folds=folds, v2_sampling_audit=audit,
                                   metric=VERSION, config=cfg, reproducibility="frozen V2 byte fingerprint"))
    if jobs == 1:
        for fold in folds:
            run_fold(source, out, fold, cfg, mode, anchors[fold["fold"]])
    else:
        # Freeze BLAS limits before child Python imports on Windows.
        for var in ["OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"]:
            os.environ[var] = "1"
        with ProcessPoolExecutor(max_workers=min(jobs,len(folds))) as pool:
            futures = [pool.submit(run_fold, source, out, fold, cfg, mode, anchors[fold["fold"]])
                       for fold in folds]
            for future in futures:
                future.result()
    verify(out, folds, cfg, mode)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-project", type=lambda p: Path(p).resolve(), required=True)
    p.add_argument("--mode", choices=["smoke","full"], default="smoke")
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    run(args.data_project, args.mode, args.jobs)

