"""Data pipeline: from raw sources to one record per company.

1. Activity codes: harmonise CNAE-2009 / CNAE-2025 with a crosswalk.
2. Perimeter: target codes and >= 2 employees, plus 1-employee companies
   whose website clearly sells the category.
3. Website keyword rules -> strong / ambiguous / no-sector evidence.
4. Store locators -> entity resolution to registry companies
   (name similarity + distance, with a score and a margin over the runner-up).
5. Consolidation -> sells_category in {yes, no, unknown} with source and
   confidence, and dealer type detected from name, keywords and code.
   Absence of evidence is 'unknown', never 'no'.
"""
from __future__ import annotations

import json
import re
import unicodedata
from difflib import SequenceMatcher

import numpy as np
import pandas as pd

from .common import PROCESSED, RAW, haversine_km, load_config

# ---------------------------------------------------------------- keyword rules
STRONG_TERMS = ["adhesivo", "cemento cola", "mortero", "sate", "aislamiento termico", "impermeabilizacion",
                "revoco", "enlucido", "rejuntado"]
AMBIGUOUS_TERMS = ["aislamiento", "efecto cemento", "impermeable", "acabados", "rehabilitacion"]
SECTOR_WORDS = STRONG_TERMS + AMBIGUOUS_TERMS + ["ceramica", "azulejo", "obra", "construccion", "pintura"]
TYPE_WORDS = [  # (regex on name, type) - first match wins
    (r"\bbricolaje\b|\bbrico\b", "T06"), (r"\baislamiento", "T05"), (r"\bpladur\b", "T05"),
    (r"\bceramica|\bazulejo|\bbanos\b", "T03"), (r"\bpinturas?\b|\bdecoracion\b", "T04"),
    (r"\bferreteria\b", "T02"), (r"\bmateriales\b|\balmacenes\b|\bconstrucciones\b", "T01"),
    (r"\bdistribuciones\b|\bsuministros\b", "T07"), (r"\bmaderas\b|\bsaneamientos\b|\bcristaleria\b", "T08"),
]
CODE_TYPE = {"4683": "T01", "4752": "T02", "4690": "T07", "4613": "T08", "4684": "T02"}
STOP = {"sl", "sa", "slu", "sc", "y", "e", "de", "la", "el", "tienda", "hnos", "hermanos", "mat", "dist"}


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9 ]", " ", s)


def tokens(s: str) -> list[str]:
    return [t for t in norm(s).split() if t not in STOP]


def name_similarity(a: str, b: str) -> float:
    ta, tb = sorted(tokens(a)), sorted(tokens(b))
    if not ta or not tb:
        return 0.0
    jacc = len(set(ta) & set(tb)) / len(set(ta) | set(tb))
    return max(jacc, SequenceMatcher(None, " ".join(ta), " ".join(tb)).ratio())


def keyword_evidence(text: str) -> dict:
    t = norm(text)
    strong = [w for w in STRONG_TERMS if w in t and not (w == "aislamiento termico" and "aislamiento termico" not in t)]
    amb = [w for w in AMBIGUOUS_TERMS if w in t]
    # ambiguous words only count together with a strong term
    return {"kw_strong": len(strong), "kw_ambiguous_counted": len(amb) if strong else 0,
            "no_sector_words": int(not any(w in t for w in SECTOR_WORDS)),
            "kw_terms": "|".join(strong + (amb if strong else []))}


def detect_type(name: str, kw_terms: str, code: str) -> tuple[str, str]:
    n = norm(name)
    for rx, t in TYPE_WORDS:
        if re.search(rx, n):
            return t, "name"
    if "sate" in (kw_terms or "") or "aislamiento termico" in (kw_terms or ""):
        return "T05", "keywords"
    return CODE_TYPE.get(code, "T08"), "activity code"


# ------------------------------------------------------------ entity resolution
def resolve_locators(reg: pd.DataFrame, loc: pd.DataFrame, provinces: pd.DataFrame,
                     threshold: float = 0.72, margin: float = 0.05) -> pd.DataFrame:
    name_to_pid = dict(zip(provinces.province, provinces.province_id))
    by_prov = {pid: g for pid, g in reg.groupby("province_id")}
    out = []
    for i, e in enumerate(loc.itertuples()):
        cand = by_prov.get(name_to_pid.get(e.province))
        best = []
        if cand is not None:
            d = np.array([haversine_km(e.lon, e.lat, lo, la) for lo, la in zip(cand.lon, cand.lat)])
            near = np.where(d < 5)[0]
            for j in near:
                s_name = name_similarity(e.store_name, cand.name.iloc[j])
                s_dist = max(0.0, 1 - d[j] / 2.0)
                best.append((0.65 * s_name + 0.35 * s_dist, cand.company_id.iloc[j], s_name, d[j]))
        best.sort(reverse=True)
        top = best[0] if best else (0, None, 0, None)
        second = best[1][0] if len(best) > 1 else 0
        ok = top[0] >= threshold and top[0] - second >= margin
        out.append({"locator_row": i, "brand": e.brand, "store_name": e.store_name, "province": e.province,
                    "company_id": top[1] if ok else None, "score": round(top[0], 3),
                    "runner_up": round(second, 3), "name_sim": round(top[2], 3),
                    "distance_km": None if top[3] is None else round(top[3], 2),
                    "status": "matched" if ok else ("ambiguous" if top[0] >= threshold else "no match")})
    return pd.DataFrame(out)


# -------------------------------------------------------------------- pipeline
def run() -> dict:
    cfg = load_config()
    reg = pd.read_csv(RAW / "registry.csv", dtype={"cnae_code": str})
    provinces = pd.read_csv(RAW / "provinces.csv")
    loc = pd.read_csv(RAW / "store_locators.csv")
    pages = pd.DataFrame([json.loads(x) for x in open(RAW / "web_pages.jsonl", encoding="utf-8")])

    # 1. activity codes -> CNAE-2025
    cw = cfg["cnae_crosswalk"]
    new_codes = set(cw.values())
    reg["cnae_version"] = np.where(reg.cnae_code.isin(cw.keys()) & ~reg.cnae_code.isin(new_codes), "2009",
                                   np.where(reg.cnae_code.isin(new_codes) & ~reg.cnae_code.isin(cw.keys()), "2025", "same in both"))
    reg["cnae25"] = reg.cnae_code.map(lambda c: cw.get(c, c))

    # 3. keywords
    ev = pages[pages.read_ok].copy()
    kw = pd.DataFrame([keyword_evidence(t) for t in ev.text], index=ev.index)
    ev = pd.concat([ev[["company_id"]], kw], axis=1)
    reg = reg.merge(ev, on="company_id", how="left")
    reg["site_read"] = reg.kw_strong.notna()
    reg[["kw_strong", "kw_ambiguous_counted", "no_sector_words"]] = reg[["kw_strong", "kw_ambiguous_counted", "no_sector_words"]].fillna(0).astype(int)

    # 2. perimeter
    reg["in_perimeter"] = (reg.employees >= cfg["perimeter_min_employees"]) | (reg.kw_strong > 0)
    reg["perimeter_reason"] = np.where(reg.employees >= cfg["perimeter_min_employees"], ">= 2 employees",
                                       np.where(reg.kw_strong > 0, "1 employee, website sells the category", "out"))

    # 4. store locators
    matches = resolve_locators(reg, loc, provinces)
    m = matches[matches.status == "matched"]
    brands = m.groupby("company_id").brand.apply(lambda s: "|".join(sorted(set(s)))).rename("brands_detected")
    reg = reg.merge(brands, on="company_id", how="left")
    reg["in_locator"] = reg.brands_detected.notna()
    reg["n_brands_detected"] = reg.brands_detected.fillna("").map(lambda s: len(s.split("|")) if s else 0)

    # 5. consolidation
    yes_loc = reg.in_locator
    yes_kw = reg.kw_strong > 0
    no_site = reg.site_read & (reg.no_sector_words == 1) & ~yes_loc
    reg["sells_category"] = np.select([yes_loc | yes_kw, no_site], ["yes", "no"], "unknown")
    reg["evidence_source"] = np.select([yes_loc & yes_kw, yes_loc, yes_kw, no_site],
                                       ["store locator + website", "store locator", "website keywords",
                                        "website (no sector words)"], "none")
    reg["evidence_confidence"] = np.select([yes_loc, yes_kw, no_site], ["high", "medium", "low"], "-")
    det = [detect_type(n, k, c) for n, k, c in zip(reg.name, reg.kw_terms.fillna(""), reg.cnae25)]
    reg["dealer_type"], reg["type_source"] = zip(*det)

    PROCESSED.mkdir(parents=True, exist_ok=True)
    reg.to_csv(PROCESSED / "companies_enriched.csv", index=False)
    matches.to_csv(PROCESSED / "locator_matches.csv", index=False)
    return {"companies": reg, "matches": matches}


def evaluate(res: dict) -> dict:
    """Score the pipeline against the hidden truth (synthetic data only)."""
    t = pd.read_csv(RAW / "truth_for_validation.csv")
    c = res["companies"].merge(t, on="company_id")
    p = c[c.in_perimeter]
    out = {"perimeter": int(len(p)), "excluded": int((~c.in_perimeter).sum())}
    for lab in ("yes", "no", "unknown"):
        g = p[p.sells_category == lab]
        out[f"n_{lab}"] = int(len(g))
        out[f"true_sellers_in_{lab}"] = round(float(g.sells.mean()), 3) if len(g) else None
    out["base_rate"] = round(float(p.sells.mean()), 3)
    out["type_accuracy"] = round(float((p.dealer_type == p.archetype).mean()), 3)
    mt = res["matches"]
    out["locator_entries"] = int(len(mt))
    out["locator_matched"] = int((mt.status == "matched").sum())
    tr = mt[mt.status == "matched"].merge(t[["company_id", "brands"]], on="company_id")
    out["locator_match_precision"] = round(float(np.mean([b in (bs or "") for b, bs in zip(tr.brand, tr.brands.fillna(""))])), 3)
    by_ch = {}
    for ch in ("store locator", "website keywords", "store locator + website", "website (no sector words)"):
        g = p[p.evidence_source == ch]
        by_ch[ch] = {"n": int(len(g)), "true_sellers": round(float(g.sells.mean()), 3) if len(g) else None}
    out["by_channel"] = by_ch
    return out
