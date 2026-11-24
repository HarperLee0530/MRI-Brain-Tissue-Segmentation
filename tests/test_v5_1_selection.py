from dataclasses import fields
import json
from pathlib import Path

import pandas as pd

from src.v5.masks import COVERAGE, select
from src.v5_1.masks import Recipe


CONFIG = json.loads((Path(__file__).parents[1] / "configs/v5_1/experiment.json").read_text())


def test_frozen_candidates_and_shared_radii():
    assert list(CONFIG["candidates"]) == ["M0", "M5", "M6", "M7", "M8", "M9"]
    for values in CONFIG["candidates"].values():
        assert set(values) == {f.name for f in fields(Recipe)}
        recipe = Recipe(**values)
        assert recipe.erosion_radius_mm == recipe.dilation_radius_mm == 4
        assert recipe.enable_volume_fill


def test_fold_selection_protects_each_tissue_and_resolves_ties():
    rows = []
    for name in CONFIG["candidates"]:
        for sid in ("inner1", "inner2", "outer"):
            rates = dict.fromkeys(COVERAGE, .99)
            if name == "M5" and sid == "inner1":
                rates["csf_coverage"] = .93
            if name in ("M8", "M9"):
                rates["gm_coverage"] = .97
            precision = .7 if name == "M0" else .8
            if sid == "outer":
                precision = 1. if name == "M9" else .1
            rows.append(dict(mask=name, subject=sid, precision=precision, dice=.82, **rates))
    table = pd.DataFrame(rows).set_index(["mask", "subject"])
    decision = select(table, ["inner1", "inner2"], CONFIG)
    assert decision["selected"] == "M6"
    assert not decision["candidates"]["M5"]["eligible"]
    assert not decision["candidates"]["M8"]["eligible"]
    table["precision"] = .7
    assert select(table, ["inner1", "inner2"], CONFIG)["selected"] == "M0"
