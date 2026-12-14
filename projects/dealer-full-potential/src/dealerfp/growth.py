"""'Your growth' module: the client manufacturer's position and action levers.

Uses the client's own customer file (sell-in, product families bought, agent)
on top of the market estimate. Each company is assigned to ONE lever, so the
levers add up without double counting:

  large dealers      class >= 4 that are prospects, or customers with < 10% share of wallet
  share of wallet    customers below the target share of wallet on the families they buy
  new references     customers not buying families that dealers of their type typically sell
  new customers      prospects (sellers or likely sellers) not yet customers
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import PROCESSED, RAW, load_config


def run(companies: pd.DataFrame) -> dict:
    cfg = load_config()
    g = cfg["growth"]
    fam_keys = list(cfg["families"])
    cust = pd.read_csv(RAW / "client_customers.csv")
    agents = pd.read_csv(RAW / "agents.csv")
    survey = pd.read_csv(RAW / "survey.csv")
    provinces = pd.read_csv(RAW / "provinces.csv")

    # Families a dealer type typically sells (> 40% of surveyed sellers of that type)
    sv = survey[survey.sells_category == 1].merge(companies[["company_id", "dealer_type"]], on="company_id")
    typical = {}
    for t, grp in sv.groupby("dealer_type"):
        carried = (grp[[f"share_{k}" for k in fam_keys]] > 0).mean()
        typical[t] = [k for k in fam_keys if carried[f"share_{k}"] > 0.40] or [fam_keys[0]]

    prov_agent = {p: a for a, ps in zip(agents.agent_id, agents.provinces.fillna("")) for p in ps.split("|") if p}
    c = companies.merge(cust[["company_id", "sellin_eur", "families_bought", "agent_id"]], on="company_id", how="left")
    c["is_customer"] = c.sellin_eur.notna()
    c["sellin_eur"] = c.sellin_eur.fillna(0.0)
    # potential can never be below what the client already sells to the company
    c["potential_eur"] = np.maximum(c.full_potential_eur, c.sellin_eur / 0.95)
    c["share_of_wallet"] = np.where(c.potential_eur > 0, c.sellin_eur / c.potential_eur, 0.0)
    c["agent_id"] = c.agent_id.fillna(c.province_id.map(prov_agent))
    c["covered"] = c.province_id.isin(prov_agent)

    tgt = g["target_share_of_wallet"]
    lever, value, missing = [], [], []
    for r in c.itertuples():
        typ = typical.get(r.dealer_type, [fam_keys[0]])
        if r.is_customer:
            bought = set(str(r.families_bought).split("|"))
            miss = [k for k in typ if k not in bought]
            cover = max(1, len([k for k in typ if k in bought])) / len(typ)
            sow_gap = max(0.0, tgt * r.potential_eur * cover - r.sellin_eur)
            ref_gap = r.potential_eur * (len(miss) / len(typ)) * tgt * g["reference_capture"]
            if r.final_class >= g["large_dealer_min_class"] and r.share_of_wallet < 0.10:
                lever.append("large dealers"); value.append(sow_gap + ref_gap)
            elif ref_gap > sow_gap:
                lever.append("new references"); value.append(ref_gap)
            elif sow_gap > 0:
                lever.append("share of wallet"); value.append(sow_gap)
            else:
                lever.append("-"); value.append(0.0)
            missing.append("|".join(miss))
        else:
            v = g["conversion_share"] * r.potential_eur
            if r.final_class >= g["large_dealer_min_class"]:
                lever.append("large dealers"); value.append(v)
            elif r.full_potential_eur > 0 and (r.final_class >= 1 or r.p_sells >= 0.5):
                lever.append("new customers"); value.append(v)
            else:
                lever.append("-"); value.append(0.0)
            missing.append("")
    c["lever"], c["lever_value_eur"], c["missing_families"] = lever, np.round(value, -2), missing

    # ---- province view
    pv = c.groupby("province_id").agg(
        companies=("company_id", "size"), sellers_est=("final_class", lambda s: int((s > 0).sum())),
        potential_eur=("potential_eur", "sum"), sellin_eur=("sellin_eur", "sum"),
        customers=("is_customer", "sum")).reset_index()
    lev = c.pivot_table(index="province_id", columns="lever", values="lever_value_eur", aggfunc="sum", fill_value=0)
    pv = pv.merge(lev.drop(columns=["-"], errors="ignore").reset_index(), on="province_id", how="left").fillna(0)
    pv["client_share"] = pv.sellin_eur / pv.potential_eur
    pv["agent_id"] = pv.province_id.map(prov_agent)
    pv = pv.merge(provinces[["province_id", "province", "region", "area"]], on="province_id")

    # ---- agent view
    ag = []
    for a in agents.itertuples():
        ps = [p for p in str(a.provinces).split("|") if p and p != "nan"]
        z = c[c.province_id.isin(ps)]
        mine = c[c.agent_id == a.agent_id]
        ag.append({"agent_id": a.agent_id, "agent": a.agent, "home_province": a.home_province,
                   "provinces": len(ps), "customers": int(mine.is_customer.sum()),
                   "sellin_eur": float(mine.sellin_eur.sum()), "zone_potential_eur": float(z.potential_eur.sum()),
                   "zone_share": float(mine.sellin_eur.sum() / max(z.potential_eur.sum(), 1)),
                   "prospects_class2plus": int(((~z.is_customer) & (z.final_class >= 2)).sum()),
                   "lever_value_eur": float(z.lever_value_eur.sum())})
    ag = pd.DataFrame(ag)

    PROCESSED.mkdir(parents=True, exist_ok=True)
    c.to_csv(PROCESSED / "growth_by_company.csv", index=False)
    pv.to_csv(PROCESSED / "growth_by_province.csv", index=False)
    ag.to_csv(PROCESSED / "growth_by_agent.csv", index=False)
    summary = c.groupby("lever").lever_value_eur.agg(["sum", "size"]).drop("-", errors="ignore")
    return {"companies": c, "provinces": pv, "agents": ag, "levers": summary, "typical_families": typical}
