"""Deliverables: the dealer database (Excel, classes only) and the platform (HTML)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from .common import CLIENT, CLIENT_BRAND, OUTPUTS, RAW, load_config, load_geojson

HERE = Path(__file__).resolve().parent
HEAD = Font(bold=True, color="FFFFFF")
FILL = PatternFill("solid", fgColor="1E2A38")


def _sheet(wb, title, df, widths=None):
    ws = wb.create_sheet(title)
    for j, col in enumerate(df.columns, 1):
        c = ws.cell(row=1, column=j, value=col)
        c.font, c.fill = HEAD, FILL
        c.alignment = Alignment(wrap_text=True, vertical="center")
    for i, row in enumerate(df.itertuples(index=False), 2):
        for j, v in enumerate(row, 1):
            ws.cell(row=i, column=j, value=None if (isinstance(v, float) and pd.isna(v)) else v)
    for j, w in enumerate(widths or [16] * len(df.columns), 1):
        ws.column_dimensions[get_column_letter(j)].width = w
    ws.freeze_panes = "B2"
    ws.auto_filter.ref = ws.dimensions
    return ws


def excel(model_res: dict, path=None) -> str:
    cfg = load_config()
    path = path or OUTPUTS / "dealer_full_potential_database.xlsx"
    labels = {int(k): v["label"] for k, v in cfg["classes"].items()}
    types = {k: v["name"] for k, v in cfg["archetypes"].items()}
    prov = pd.read_csv(RAW / "provinces.csv")
    c = model_res["companies"].merge(prov[["province_id", "province", "region"]], on="province_id")
    show = c.final_class >= cfg["show_brands_from_class"]
    db = pd.DataFrame({
        "company_id": c.company_id.where(~c.company_id.str.startswith("IND"), "IND-*****"), "name": c.name, "province": c.province, "region": c.region,
        "dealer_type": c.dealer_type.map(types), "employees": c.employees,
        "sells_category_evidence": c.sells_category, "evidence_source": c.evidence_source,
        "potential_class": c.final_class.map(labels), "class_source": c.class_source,
        "brands_detected": c.brands_detected.where(show, "n.a."),
    }).sort_values(["region", "province", "name"])
    pyr = pd.crosstab(c.dealer_type.map(types), c.final_class.map(labels), margins=True, margins_name="Total")
    pyr = pyr.reset_index().rename(columns={"dealer_type": "Dealer type"})
    bp = c.groupby(["region", "province"]).agg(companies=("company_id", "size"),
                                               estimated_sellers=("final_class", lambda s: int((s > 0).sum())),
                                               class_3_plus=("final_class", lambda s: int((s >= 3).sum())),
                                               full_potential_eur_m=("full_potential_eur", lambda s: round(s.sum() / 1e6, 2))).reset_index()
    wb = Workbook()
    ws = wb.active
    ws.title = "README"
    for i, line in enumerate([
        "Dealer Full-Potential Database - Spain, " + cfg["category"],
        "SYNTHETIC DATA: every company, name and figure is invented.",
        "",
        "One row per company in the perimeter, with its estimated annual purchase class for the category",
        "(all suppliers). Companies are delivered in classes, never with a point estimate.",
        "class_source: survey / client file = known answer; model = estimated by the two-stage model.",
        "Brands are shown only for class >= 2, where public evidence is reliable enough.",
    ], 1):
        ws.cell(row=i, column=1, value=line).font = Font(bold=i <= 2, color="C0392B" if i == 2 else "000000")
    ws.column_dimensions["A"].width = 110
    _sheet(wb, "Companies", db, [13, 36, 18, 18, 28, 10, 14, 24, 16, 12, 26])
    _sheet(wb, "Pyramid", pyr, [30] + [14] * (len(pyr.columns) - 1))
    _sheet(wb, "By province", bp, [20, 20, 11, 11, 11, 14])
    wb.save(path)
    return str(path)


def dashboard(pipe_res, model_res, growth_res, pipe_eval, path=None) -> str:
    cfg = load_config()
    path = path or OUTPUTS / "platform.html"
    prov = pd.read_csv(RAW / "provinces.csv")
    c = growth_res["companies"]
    show_from = cfg["show_brands_from_class"]
    types = {k: v["name"] for k, v in cfg["archetypes"].items()}
    keep = ["company_id", "name", "province_id", "lat", "lon", "dealer_type", "employees", "legal_form",
            "website", "sells_category", "evidence_source", "evidence_confidence", "kw_terms", "final_class",
            "class_source", "p_sells", "full_potential_eur", "brands_detected", "is_customer", "sellin_eur",
            "share_of_wallet", "lever", "lever_value_eur", "agent_id", "missing_families",
            "p_class_1", "p_class_2", "p_class_3", "p_class_4", "p_class_5", "revenue_eur", "local_units",
            "families_bought"]
    rows = []
    for r in c[keep].itertuples(index=False):
        rows.append([
            r.company_id if not str(r.company_id).startswith("IND") else "IND-*****", r.name, r.province_id,
            round(r.lat, 4), round(r.lon, 4), r.dealer_type, int(r.employees), r.legal_form,
            r.website if isinstance(r.website, str) else "", r.sells_category, r.evidence_source,
            r.evidence_confidence, r.kw_terms if isinstance(r.kw_terms, str) else "", int(r.final_class),
            r.class_source, round(float(r.p_sells), 2), round(float(r.full_potential_eur)),
            (r.brands_detected if isinstance(r.brands_detected, str) else "") if r.final_class >= show_from else None,
            int(bool(r.is_customer)), round(float(r.sellin_eur)), round(float(r.share_of_wallet), 3), r.lever,
            round(float(r.lever_value_eur)), r.agent_id if isinstance(r.agent_id, str) else "",
            r.missing_families if isinstance(r.missing_families, str) else "",
            [round(float(getattr(r, f"p_class_{k}")), 2) for k in range(1, 6)],
            None if pd.isna(r.revenue_eur) else round(float(r.revenue_eur)), int(r.local_units),
            r.families_bought if isinstance(r.families_bought, str) else "",
        ])
    cols = ["id", "name", "prov", "lat", "lon", "type", "emp", "lf", "web", "sells", "evsrc", "evconf", "kw",
            "cls", "clsrc", "psell", "fp", "brands", "cust", "sellin", "sow", "lever", "lever_eur", "agent",
            "missing", "pcls", "rev", "lu", "fam"]
    prov_geo = load_geojson()
    reg_geo = json.loads((RAW.parent / "reference" / "regions.geojson").read_text(encoding="utf-8"))
    rep = model_res["report"]
    payload = {
        "client": CLIENT, "client_brand": CLIENT_BRAND, "category": cfg["category"],
        "types": types, "families": cfg["families"],
        "classes": {int(k): v for k, v in cfg["classes"].items()},
        "brands": list(cfg["brands"]), "show_brands_from_class": show_from,
        "provinces": prov.to_dict("records"), "prov_geo": prov_geo, "reg_geo": reg_geo, "cols": cols, "rows": rows,
        "agents": growth_res["agents"].to_dict("records"),
        "agent_provinces": {a: p for a, p in pd.read_csv(RAW / "agents.csv")[["agent_id", "provinces"]].fillna("").itertuples(index=False)},
        "growth_cfg": cfg["growth"],
        "pipeline": pipe_eval, "model": rep,
        "funnel": {"registry": int(len(pipe_res["companies"])), "perimeter": int(pipe_res["companies"].in_perimeter.sum())},
    }
    html = (HERE / "platform_template.html").read_text(encoding="utf-8")
    html = html.replace("/*__DATA__*/null", json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return str(path)
