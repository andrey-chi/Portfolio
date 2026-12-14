"""Estimation model: does a company sell the category, and how much does it buy?

Stage 1  classifier: sells the category (yes/no)
Stage 2  classifier: purchase class 1-5, trained on sellers only
Expected full potential = P(sells) x sum_c P(class c) x value of class c

Labels: stage 1 learns only from the phone survey, because it is the one
representative sample (the client's file contains only its customers, who all
sell the category, and would inflate the share of sellers). Stage 2 learns from
survey sellers plus the client's previous-project file. Training/validation split 65/35. Each stage is
also trained on structural variables only, to measure what the web signals add.
Companies with a known answer keep it ('survey' / 'client file'); everything
else gets the model estimate ('model'), so every class in the output is traceable.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split

from .common import PROCESSED, RAW, load_config

TYPES = ["T01", "T02", "T03", "T04", "T05", "T06", "T07", "T08"]
STRUCTURAL = ["log_employees", "log_revenue", "revenue_missing", "local_units", "is_sole_trader",
              "construction_index"] + [f"type_{t}" for t in TYPES] + \
             [f"area_{a}" for a in ["ES1", "ES2", "ES3", "ES4", "ES5", "ES6"]]
WEB = ["has_website", "site_read", "kw_strong", "kw_ambiguous_counted", "no_sector_words", "in_locator",
       "n_brands_detected", "social_only"]
FEATURES = STRUCTURAL + WEB


def features(c: pd.DataFrame, provinces: pd.DataFrame) -> pd.DataFrame:
    x = c.merge(provinces[["province_id", "construction_index"]], on="province_id", how="left")
    f = pd.DataFrame(index=x.index)
    f["log_employees"] = np.log(x.employees)
    f["log_revenue"] = np.log(x.revenue_eur.fillna(x.revenue_eur.median()))
    f["revenue_missing"] = x.revenue_eur.isna().astype(int)
    f["local_units"] = x.local_units
    f["is_sole_trader"] = (x.legal_form == "Sole trader").astype(int)
    f["construction_index"] = x.construction_index
    for t in TYPES:
        f[f"type_{t}"] = (x.dealer_type == t).astype(int)
    for a in ["ES1", "ES2", "ES3", "ES4", "ES5", "ES6"]:
        f[f"area_{a}"] = (x.province_id.str[:3] == a).astype(int)
    f["has_website"] = x.website.notna().astype(int)
    f["site_read"] = x.site_read.astype(int)
    for k in ["kw_strong", "kw_ambiguous_counted", "no_sector_words", "n_brands_detected"]:
        f[k] = x[k]
    f["in_locator"] = x.in_locator.astype(int)
    f["social_only"] = x.social_only.astype(int)
    return f


def _hgb(seed):
    return HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=15,
                                          l2_regularization=1.0, random_state=seed)


def run(companies: pd.DataFrame) -> dict:
    cfg = load_config()
    seed = cfg["model"]["random_state"]
    classes = {int(k): v for k, v in cfg["classes"].items()}
    values = np.array([classes[c]["value"] for c in range(1, 6)])
    provinces = pd.read_csv(RAW / "provinces.csv")
    survey = pd.read_csv(RAW / "survey.csv")
    client = pd.read_csv(RAW / "client_customers.csv")

    per = companies[companies.in_perimeter].reset_index(drop=True)
    X = features(per, provinces)

    # ---- labels (survey wins over the client file when both exist)
    lab = pd.concat([
        survey.rename(columns={"sells_category": "label_sells", "purchase_class": "label_class"})
        [["company_id", "label_sells", "label_class"]].assign(label_source="survey"),
        client.assign(label_sells=1, label_class=client.potential_class_prev_project, label_source="client file")
        [["company_id", "label_sells", "label_class", "label_source"]],
    ]).drop_duplicates("company_id")
    per = per.merge(lab, on="company_id", how="left")
    known = per.label_sells.notna()
    idx = np.where(known)[0]
    tr, va = train_test_split(idx, train_size=cfg["model"]["train_share"], random_state=seed,
                              stratify=per.label_sells[idx])
    y1 = per.label_sells.astype("float")

    report = {"n_perimeter": int(len(per)), "n_labelled": int(known.sum()),
              "n_train": int(len(tr)), "n_validation": int(len(va))}
    is_survey = (per.label_source == "survey").to_numpy()
    tr1, va1 = tr[is_survey[tr]], va[is_survey[va]]
    report["stage1_train"], report["stage1_validation"] = int(len(tr1)), int(len(va1))

    # ---- stage 1
    m1 = {}
    for name, cols in (("full", FEATURES), ("structural only", STRUCTURAL)):
        clf = _hgb(seed).fit(X.loc[tr1, cols], y1[tr1])
        report[f"stage1_auc_{name}"] = round(float(roc_auc_score(y1[va1], clf.predict_proba(X.loc[va1, cols])[:, 1])), 3)
        m1[name] = clf
    p_sell = m1["full"].predict_proba(X[FEATURES])[:, 1]
    pred_va = (p_sell[va1] >= 0.5).astype(int)
    report["stage1_accuracy"] = round(float((pred_va == y1[va1]).mean()), 3)

    # ---- stage 2 (sellers only)
    s_tr = [i for i in tr if per.label_sells[i] == 1]
    s_va = [i for i in va if per.label_sells[i] == 1]
    y2 = per.label_class
    m2 = {}
    for name, cols in (("full", FEATURES), ("structural only", STRUCTURAL)):
        clf = _hgb(seed).fit(X.loc[s_tr, cols], y2[s_tr].astype(int))
        pr = clf.predict(X.loc[s_va, cols])
        report[f"stage2_exact_{name}"] = round(float((pr == y2[s_va]).mean()), 3)
        report[f"stage2_within1_{name}"] = round(float((abs(pr - y2[s_va]) <= 1).mean()), 3)
        m2[name] = clf
    proba = np.zeros((len(per), 5))
    pc = m2["full"].predict_proba(X[FEATURES])
    for j, c in enumerate(m2["full"].classes_):
        proba[:, int(c) - 1] = pc[:, j]
    cm = confusion_matrix(y2[s_va].astype(int), m2["full"].predict(X.loc[s_va, FEATURES]), labels=[1, 2, 3, 4, 5])
    report["stage2_confusion"] = cm.tolist()

    # ---- estimates
    per["p_sells"] = p_sell.round(3)
    for c in range(1, 6):
        per[f"p_class_{c}"] = proba[:, c - 1].round(3)
    per["expected_value_eur"] = (p_sell * (proba @ values)).round(-2)
    per["model_class"] = np.where(p_sell >= 0.5, proba.argmax(axis=1) + 1, 0)
    per["final_class"] = np.where(known, per.label_class.fillna(0), per.model_class).astype(int)
    per["class_source"] = np.where(known, per.label_source, "model")
    val = {c: classes[c]["value"] for c in classes}
    per["full_potential_eur"] = np.where(known, per.final_class.map(val), per.expected_value_eur)
    per["split"] = "-"
    per.loc[tr, "split"], per.loc[va, "split"] = "train", "validation"

    # ---- validation against the hidden truth (only possible with synthetic data)
    t = pd.read_csv(RAW / "truth_for_validation.csv")
    chk = per.merge(t, on="company_id")
    report["true_market_eur_m"] = round(chk.purchases_eur.sum() / 1e6, 1)
    report["estimated_market_eur_m"] = round(chk.full_potential_eur.sum() / 1e6, 1)
    report["class_exact_all"] = round(float((chk.final_class == chk.true_class).mean()), 3)
    report["class_within1_all"] = round(float((abs(chk.final_class - chk.true_class) <= 1).mean()), 3)
    pyr = pd.DataFrame({"estimated": chk.final_class.value_counts(), "true": chk.true_class.value_counts()}).fillna(0)
    report["pyramid"] = {int(k): {"estimated": int(v.estimated), "true": int(v.true)} for k, v in pyr.sort_index().iterrows()}
    imp = pd.Series(dict(zip(FEATURES, _perm_importance(m1["full"], X.loc[va1, FEATURES], y1[va1], seed))))
    report["stage1_top_features"] = imp.sort_values(ascending=False).head(8).round(4).to_dict()

    PROCESSED.mkdir(parents=True, exist_ok=True)
    per.to_csv(PROCESSED / "full_potential_by_company.csv", index=False)
    return {"companies": per, "report": report}


def _perm_importance(model, X, y, seed):
    from sklearn.inspection import permutation_importance
    r = permutation_importance(model, X, y, scoring="roc_auc", n_repeats=5, random_state=seed)
    return r.importances_mean
