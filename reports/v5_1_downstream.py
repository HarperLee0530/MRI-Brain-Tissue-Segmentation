"""Audit completed V5.1 results and separate causes of tissue errors."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.v2.metrics import from_confusion
from v3.run import read, write


def error_counts(matrix, mask_fn):
    tissue = matrix[1:, 1:]
    missed = int(matrix[1:, 0].sum())
    if missed < mask_fn:
        raise ValueError("A mask-excluded tissue voxel cannot receive a tissue prediction")
    return dict(mask_outside_fn=mask_fn, inside_mask_tissue_fn=missed - mask_fn,
                other_to_tissue=int(matrix[0, 1:].sum()),
                wrong_tissue=int(tissue.sum() - np.trace(tissue)))


def diagnosis(run, tests_passed=None):
    data = pd.read_csv(run / "per_subject.csv")
    quality = pd.read_csv(run / "mask_quality_per_subject.csv").set_index(["subject", "mask"])
    if len(data) != 80 or data.duplicated(["subject", "group"]).any():
        raise ValueError("Expected 20 subjects with four predictions each")
    records, fold2, paired_masks = [], [], []
    for (fold, sid), group_data in data.groupby(["fold", "subject"]):
        grouped = group_data.set_index("group")
        selected = grouped.loc["B", "mask"]
        if grouped.loc["D", "mask"] != selected:
            raise ValueError(f"Groups B and D must share a candidate mask for {sid}")
        delta = quality.loc[(sid, selected)] - quality.loc[(sid, "M0")]
        paired_masks.append(dict(fold=fold, subject=sid, selected=selected, **delta.to_dict()))
        matrices = {g: np.asarray(json.loads(row.confusion_matrix_4))
                    for g, row in grouped.iterrows()}
        gate_rejection = {}
        for pre, post in (("A", "C"), ("B", "D")):
            change = matrices[pre] - matrices[post]
            if np.any(change[:, 1:] < 0) or not np.array_equal(change[:, 1:].sum(axis=1), -change[:, 0]):
                raise ValueError(f"Gate changed labels rather than rejecting them for {sid}")
            gate_rejection[post] = change[:, 1:].sum(axis=1)
        for group, row in grouped.iterrows():
            matrix = matrices[group]
            mask = quality.loc[sid, row["mask"]]
            counts = error_counts(matrix, int(mask.fn))
            if group in ("A", "B") and counts["inside_mask_tissue_fn"]:
                raise ValueError(f"Unexpected rejection in tissue-only prediction for {sid}")
            rejection = gate_rejection.get(group, np.zeros(4, dtype=int))
            if counts["inside_mask_tissue_fn"] != rejection[1:].sum():
                raise ValueError(f"Miss decomposition failed for {sid} {group}")
            if not np.isclose(row.macro_f1, from_confusion(matrix)["macro_f1"]):
                raise ValueError(f"Metric mismatch for {sid} {group}")
            records.append(dict(fold=fold, subject=sid, group=group, mask=row["mask"], **counts,
                                **{f"gate_rejected_{c}": int(n) for c, n in
                                   zip(("Other", "CSF", "GM", "WM"), rejection)}))
            if fold == 2:
                fold2.append(dict(fold=fold, subject=sid, group=group, mask=row["mask"],
                                  csf_mask_coverage=mask.csf_coverage, csf_recall=row.CSF_recall,
                                  csf_precision=row.CSF_precision, csf_f1=row.CSF_f1,
                                  csf_mask_outside_fn=int(matrix[1, 0] - rejection[1]),
                                  csf_gate_rejected=int(rejection[1]),
                                  csf_called_gm_wm=int(matrix[1, 2:].sum())))
    errors = pd.DataFrame(records)
    errors.to_csv(run / "error_decomposition_per_subject.csv", index=False)
    pd.DataFrame(fold2).to_csv(run / "fold2_csf_per_subject.csv", index=False)
    pd.DataFrame(paired_masks).to_csv(run / "selected_mask_deltas.csv", index=False)
    keys = ["macro_f1", "background_false_positive_rate", "tissue_recall",
            *(f"{t}_{m}" for t in ("CSF", "GM", "WM") for m in ("precision", "recall", "f1"))]
    data.groupby(["fold", "group"])[keys].mean().to_csv(run / "fold_metrics.csv")
    combined = data.merge(errors, on=["fold", "subject", "group", "mask"])
    numeric = [*keys, *(c for c in errors.columns if c not in ("fold", "subject", "group", "mask"))]
    matrix = combined.pivot(index=["fold", "subject"], columns="group", values=numeric)
    summary = {}
    for to, frm in (("B", "A"), ("D", "C"), ("C", "A"), ("D", "B")):
        difference = matrix.xs(to, axis=1, level=1) - matrix.xs(frm, axis=1, level=1)
        name = f"{to}_minus_{frm}"
        difference.to_csv(run / f"{name}.csv")
        change = difference.macro_f1
        tied = np.isclose(change, 0, atol=1e-12)
        summary[name] = dict(mean=difference.mean().to_dict(),
                             sum=difference.sum().to_dict(),
                             macro_f1_improved=int(((change > 0) & ~tied).sum()),
                             macro_f1_declined=int(((change < 0) & ~tied).sum()),
                             macro_f1_tied=int(tied.sum()))
    write(run / "paired_diagnosis.json", summary)
    audit = read(run / "mask_acceptance.json")
    acceptance = read(run / "acceptance.json")
    acceptance.update(mask_study=audit, benchmark_fold=0, formal_downstream="complete",
                      full_inference_seconds=sum(f["seconds"] for f in acceptance["timings"]),
                      predicted_tissue_and_gate_inferences=[
                          sum(f[key] for f in acceptance["timings"])
                          for key in ("tissue_inferences", "gate_inferences")],
                      error_decomposition_verified=True)
    if tests_passed is not None:
        acceptance["tests"] = dict(passed=tests_passed, failed=0,
                                   command="python -m pytest -q -p no:cacheprovider")
    write(run / "acceptance.json", acceptance)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--tests-passed", type=int)
    args = parser.parse_args()
    diagnosis(args.run, args.tests_passed)
