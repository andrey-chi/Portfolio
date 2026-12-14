"""Sanity tests on the synthetic pipeline. Run from the project folder: pytest -q"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dealerfp import growth, model, pipeline  # noqa: E402
from dealerfp.pipeline import keyword_evidence, name_similarity  # noqa: E402


@pytest.fixture(scope="module")
def res():
    p = pipeline.run()
    m = model.run(p["companies"])
    g = growth.run(m["companies"])
    return {"p": p, "pe": pipeline.evaluate(p), "m": m, "g": g}


def test_ambiguous_words_need_a_strong_term():
    assert keyword_evidence("Ferreteria. aislamiento. cerraduras y llaves.")["kw_ambiguous_counted"] == 0
    assert keyword_evidence("Mortero monocapa y aislamiento termico por el exterior.")["kw_strong"] >= 2


def test_name_similarity_handles_shop_names():
    assert name_similarity("MATERIALES LOPEZ", "Materiales Lopez SL") == 1.0
    assert name_similarity("Garcia Centro", "Pinturas Romero SL") < 0.4


def test_evidence_is_informative(res):
    pe = res["pe"]
    assert pe["true_sellers_in_yes"] > 0.9
    assert pe["true_sellers_in_no"] < pe["base_rate"] / 2
    assert pe["locator_match_precision"] > 0.95


def test_web_signals_improve_stage1(res):
    r = res["m"]["report"]
    assert r["stage1_auc_full"] > r["stage1_auc_structural only"] + 0.05


def test_market_estimate_close_to_truth(res):
    r = res["m"]["report"]
    assert abs(r["estimated_market_eur_m"] / r["true_market_eur_m"] - 1) < 0.20


def test_known_answers_are_kept(res):
    c = res["m"]["companies"]
    known = c[c.class_source != "model"]
    assert (known.final_class == known.label_class.astype(int)).all()


def test_each_company_has_one_lever(res):
    c = res["g"]["companies"]
    assert c.company_id.is_unique
    assert (c.lever_value_eur >= 0).all()
    assert set(c.lever) <= {"share of wallet", "new references", "new customers", "large dealers", "-"}
