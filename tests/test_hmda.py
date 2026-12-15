import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from analyze import dti_bucket, lender_type  # noqa: E402
import check_readme  # noqa: E402

S = json.loads((ROOT / "results" / "summary.json").read_text())


def test_dti_buckets():
    assert dti_bucket("<20%") == "<20%"
    assert dti_bucket("36") == "36-39"
    assert dti_bucket("44") == "40-44"
    assert dti_bucket("49") == "45-49"
    assert dti_bucket("NA") is None and dti_bucket("Exempt") is None


def test_lender_type():
    assert lender_type("Oregon State Credit Union") == "credit_union"
    assert lender_type("U.S. Bank National Association") == "bank"
    assert lender_type("GUILD MORTGAGE COMPANY") == "nonbank"
    assert lender_type("Mid Oregon") == "credit_union"


def test_national_shares_add_up():
    n = S["national"]
    total = n["originated"] + n["denied"] + n["withdrawn"] + n["closed_incomplete"]
    assert total < n["applications_actions_1_to_5"]  # remainder is approved-not-accepted
    assert abs(n["fallout_pct"] - round(n["withdrawn_pct"] + n["closed_incomplete_pct"], 1)) <= 0.1


def test_panel_shares_sum_to_100():
    p = S["panel"]
    s = sum(p[k] for k in ["originated_pct", "approved_not_accepted_pct", "denied_pct",
                           "withdrawn_pct", "closed_incomplete_pct"])
    assert abs(s - 100) <= 0.3


def test_prescreen_is_out_of_sample_and_beats_chance():
    ps = S["prescreen"]
    assert ps["train_lenders"] > 0 and ps["test_lenders"] > 0
    assert 0.5 < ps["auc"] < 1.0
    assert ps["top_decile_denial_rate_pct"] > ps["test_denial_rate_pct"] > ps["bottom_half_denial_rate_pct"]


def test_lender_files_are_anonymized():
    text = (ROOT / "results" / "lender_fallout_anonymized.csv").read_text()
    assert "lender_01" in text and "MORTGAGE" not in text.upper().replace("LENDER", "")


def test_readme_numbers_match_results():
    pairs, errors = check_readme.check()
    assert len(pairs) >= 10
    assert not errors, errors


def test_readme_check_catches_a_wrong_number():
    _, errors = check_readme.check("<!-- national.fallout_pct -->99.9% of applications")
    assert errors
