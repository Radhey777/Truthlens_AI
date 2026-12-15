from truthlens.context.compare import date_mismatch, evidence_predates_claim, location_mismatch, parse_date


def test_parse_date():
    assert parse_date("2013-01-14T00:00:00+00:00") == {"year": 2013, "month": 1, "day": 14}
    assert parse_date("6 December 2021") == {"year": 2021, "month": 12, "day": 6}
    assert parse_date("September 2022")["month"] == 9
    assert parse_date("not enough information") is None


def test_date_mismatch():
    assert date_mismatch("2025", "2020") == 1.0
    assert date_mismatch("2020", "May 2020") == 0.0
    assert date_mismatch("March 2020", "May 2020") == 0.6
    assert date_mismatch(None, "2020") is None


def test_predates():
    s, earliest = evidence_predates_claim("2025", ["2020-05-14", "2023-01-01", None])
    assert s == 1.0 and earliest == "2020-05-14"
    s, _ = evidence_predates_claim("2020", ["2020-05-14"])
    assert s == 0.0


def test_location():
    assert location_mismatch("Kabul, Afghanistan", "Tacloban city, Philippines") == 1.0
    assert location_mismatch("Delhi", "New Delhi, India") == 0.0
    assert location_mismatch(None, "Delhi") is None
