import pandas as pd

from src.v5.masks import COVERAGE, select


def test_validation_only_selection_and_fallback():
    rows = [dict(mask=mask, subject=sid, precision=precision, dice=.8,
                 **{metric: coverage for metric in COVERAGE})
            for mask, sid, precision, coverage in [
                ("M0", "val", .7, .99), ("M1", "val", .8, .98),
                ("M2", "val", .9, .97), ("M0", "test", .7, .99),
                ("M1", "test", .1, .2), ("M2", "test", 1., 1.)]]
    table = pd.DataFrame(rows).set_index(["mask", "subject"])
    config = dict(tie_order=["M2", "M1"], mean_loss=.01, individual_loss=.05)
    decision = select(table, ["val"], config)
    assert decision["selected"] == "M1"
    assert not decision["candidates"]["M2"]["eligible"]
    assert select(table, ["val"], dict(config, mean_loss=.005))["selected"] == "M0"
