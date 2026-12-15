import pytest

from truthlens.data import fivepils, xfact
from truthlens.data.fivepils import build_ooc_pairs


def test_ooc_pairs_synthetic():
    recs = [{"uid": "a", "abs_image_path": "x.png", "type_of_image": "out-of-context", "claim": "c",
             "claimed_date": "2021", "claimed_location": "Kabul", "date": "2013", "location": "Tacloban",
             "motivation": "evacuation", "publication_date": "2021-08-17"},
            {"uid": "b", "abs_image_path": "y.png", "type_of_image": "out-of-context", "claim": "c",
             "claimed_date": "not enough information", "claimed_location": "not enough information",
             "date": "2013", "location": "X", "publication_date": "2021-08-17"}]
    p = build_ooc_pairs(recs)
    assert [x["label"] for x in p] == [1, 0]
    assert p[1]["claimed_date"] == "2013"


def test_xfact_mapping():
    import pandas as pd

    df = pd.DataFrame({"label": ["true", "mostly false", "partly true/misleading", "other", "complicated/hard to categorise"]})
    m = xfact.map_labels(df, "REFUTES")
    assert m.label3.tolist() == ["SUPPORTS", "REFUTES", "REFUTES", "NOT_ENOUGH_INFO"]
    assert len(xfact.map_labels(df, "drop")) == 3


@pytest.mark.skipif(not (fivepils.fivepils_dir() / "dataset" / "test.json").exists(), reason="5Pils not downloaded")
def test_5pils_real_counts():
    assert len(fivepils.load_split("test")) == 501
