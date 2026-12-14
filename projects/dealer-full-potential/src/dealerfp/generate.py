"""Create the synthetic world the tool works on.

Nothing here is real data. A hidden "truth" (who sells the category and how
much they buy) is drawn first; then the *observable* sources are derived from
it with realistic noise and gaps, the way they look in practice:

  registry.csv            business-registry extract (mixed activity-code versions,
                          missing revenue, pseudonymised sole traders)
  web_pages.jsonl         text read from dealer websites (Spanish)
  store_locators.csv      dealer lists published by (fictional) brands, with
                          shop names that differ from the registry name
  survey.csv              stratified phone survey (sells? purchase class, families)
  client_customers.csv    the client manufacturer's own customer file
  agents.csv              the client's sales agents and their provinces
  provinces.csv           geography + a published construction-activity index
  truth_for_validation.csv  ground truth, used ONLY to score the model

Province boundaries are real (Eurostat NUTS 2021); everything else is invented.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from .common import (CLIENT_BRAND, RAW, centroid, haversine_km, load_config,
                     load_geojson, point_in_feature, polygons, ring_area_centroid)

NUTS1 = {"ES1": "Northwest", "ES2": "Northeast", "ES3": "Madrid", "ES4": "Centre", "ES5": "East", "ES6": "South"}
METRO = {"ES300": 4.0, "ES511": 3.5, "ES523": 2.2, "ES618": 1.8, "ES617": 1.8, "ES521": 1.8,
         "ES620": 1.5, "ES213": 1.4, "ES243": 1.3, "ES532": 1.3}

# Rough population shape (millions) used only to spread the synthetic dealers
POP_SHAPE = {"ES111": 1.12, "ES112": .33, "ES113": .30, "ES114": .94, "ES120": 1.0, "ES130": .58, "ES211": .33,
             "ES212": .72, "ES213": 1.15, "ES220": .66, "ES230": .32, "ES241": .22, "ES242": .13, "ES243": .97,
             "ES300": 6.8, "ES411": .16, "ES412": .36, "ES413": .45, "ES414": .16, "ES415": .33, "ES416": .15,
             "ES417": .09, "ES418": .52, "ES419": .17, "ES421": .39, "ES422": .49, "ES423": .20, "ES424": .27,
             "ES425": .71, "ES431": .67, "ES432": .39, "ES511": 5.7, "ES512": .79, "ES513": .44, "ES514": .83,
             "ES521": 1.9, "ES522": .59, "ES523": 2.6, "ES531": .16, "ES532": .95, "ES533": .10, "ES611": .73,
             "ES612": 1.25, "ES613": .78, "ES614": .92, "ES615": .52, "ES616": .62, "ES617": 1.7, "ES618": 1.95,
             "ES620": 1.53}

SURNAMES = ("Garcia Fernandez Gonzalez Rodriguez Lopez Martinez Sanchez Perez Gomez Martin Jimenez Ruiz "
            "Hernandez Diaz Moreno Alvarez Munoz Romero Alonso Gutierrez Navarro Torres Dominguez Vazquez "
            "Ramos Gil Ramirez Serrano Blanco Molina Morales Suarez Ortega Delgado Castro Ortiz Rubio Marin "
            "Sanz Nunez Iglesias Medina Garrido Cortes Castillo Santos Lozano Guerrero Cano Prieto Mendez "
            "Cruz Calvo Gallego Vidal Leon Marquez Herrera Pena Flores Cabrera Campos Vega Fuentes Carrasco "
            "Diez Caballero Reyes Nieto Aguilar Pascual Santana Herrero Lorenzo Montero Hidalgo Gimenez Ibanez "
            "Ferrer Duran Santiago Benitez Mora Vicente Vargas Arias Carmona Crespo Roman Pastor Soto Saez").split()
NEUTRAL = ["Comercial {s}", "{s} e Hijos", "Grupo {s}", "Hermanos {s}", "{s} y {t}", "Distribuidora {s}"]
FIRST = ("Lucia Pablo Marta Javier Elena Diego Carmen Sergio Laura Raul Nuria Ivan Alba Hugo Irene Ruben "
         "Sara Alvaro Paula Jorge").split()

# Website text fragments (Spanish). Category terms, ambiguous terms, other trades.
STRONG = ["adhesivos cementosos para ceramica", "morteros de reparacion", "morteros monocapa",
          "sistema SATE", "aislamiento termico por el exterior", "impermeabilizacion de cubiertas",
          "revocos y enlucidos", "cemento cola flexible", "rejuntado de azulejos", "morteros tecnicos"]
AMBIGUOUS = ["aislamiento", "efecto cemento", "impermeable", "acabados", "rehabilitacion"]
OTHER = ["cerraduras y llaves", "herramientas electricas", "pintura decorativa", "papel pintado",
         "maderas y tableros", "grifos y saneamientos", "cristaleria a medida", "menaje del hogar",
         "jardineria y riego", "tornilleria", "material electrico", "persianas y mosquiteras"]
FILLER = ["atencion personalizada", "envios a obra", "presupuestos sin compromiso", "mas de 30 anos de experiencia",
          "aparcamiento para clientes", "asesoramiento tecnico", "horario ininterrumpido"]


def _sig(x):
    return 1 / (1 + math.exp(-x))


def _rand_point(feature, rng, centre=None, spread_km=12.0, tries=400):
    """Random point inside the feature, near `centre` if given."""
    rings = polygons(feature)
    xs = [p[0] for r in rings for p in r]
    ys = [p[1] for r in rings for p in r]
    for _ in range(tries):
        if centre is not None:
            lon = centre[0] + rng.normal(0, spread_km / 85)
            lat = centre[1] + rng.normal(0, spread_km / 111)
        else:
            lon, lat = rng.uniform(min(xs), max(xs)), rng.uniform(min(ys), max(ys))
        if point_in_feature(lon, lat, feature):
            return lon, lat
    return centre if centre is not None else centroid(feature)


def _class_of(eur, classes):
    if eur <= 0:
        return 0
    for c in (1, 2, 3, 4, 5):
        if eur < classes[c]["hi"]:
            return c
    return 5


def _store_name(name, rng):
    """How a brand's store locator spells the dealer (insegna, abbreviations)."""
    base = name.replace(" SLU", "").replace(" SL", "").replace(" SA", "").replace(" SC", "")
    r = rng.random()
    if r < 0.30:
        return base
    if r < 0.50:
        return base.upper()
    if r < 0.65:
        return base.replace("Hermanos", "Hnos.").replace("Materiales", "Mat.").replace("Distribuidora", "Dist.")
    if r < 0.80:
        parts = base.split()
        return " ".join(parts[1:] + parts[:1]) if len(parts) > 1 else base
    if r < 0.92:
        return f"{base} - Tienda"
    return f"{base.split()[-1]} {rng.choice(['Centro', 'Obra', 'Materiales'])}"


def generate() -> None:
    cfg = load_config()
    rng = np.random.default_rng(cfg["seed"])
    RAW.mkdir(parents=True, exist_ok=True)
    classes = {int(k): v for k, v in cfg["classes"].items()}
    arche = cfg["archetypes"]
    fam_keys = list(cfg["families"])
    brands = cfg["brands"]

    # ---------------------------------------------------------------- provinces
    feats = {f["properties"]["id"]: f for f in load_geojson()["features"]}
    prov = []
    for pid, f in sorted(feats.items()):
        lon, lat = centroid(f)
        idx = float(np.exp(rng.normal(0, 0.22))) * (1.15 if pid in METRO else 1.0)
        prov.append({"province_id": pid, "province": f["properties"]["na"],
                     "region_id": f["properties"]["region"], "region": f["properties"]["region_name"],
                     "area_id": pid[:3], "area": NUTS1[pid[:3]],
                     "weight": POP_SHAPE[pid] ** 0.85 * math.exp(rng.normal(0, 0.15)),
                     "construction_index": round(100 * idx, 1),
                     "lon": round(lon, 4), "lat": round(lat, 4)})
    prov = pd.DataFrame(prov)
    prov["true_effect"] = 0.7 * np.log(prov.construction_index / 100) + rng.normal(0, 0.10, len(prov))
    prov.drop(columns=["weight", "true_effect"]).to_csv(RAW / "provinces.csv", index=False)
    peff = prov.set_index("province_id").true_effect
    centres = {pid: [_rand_point(feats[pid], rng) for _ in range(int(rng.integers(2, 6)))] for pid in feats}

    # ------------------------------------------------------------------ dealers
    n = cfg["n_companies"]
    pw = prov.weight / prov.weight.sum()
    a_ids = list(arche)
    a_p = np.array([arche[a]["share"] for a in a_ids])
    rows, truth, pages, locators, used_names, used_ids = [], [], [], [], set(), set()
    for i in range(n):
        pid = str(rng.choice(prov.province_id, p=pw))
        a = str(rng.choice(a_ids, p=a_p / a_p.sum()))
        A = arche[a]
        emp = max(1, int(round(math.exp(rng.normal(A["size_mu"], 0.75)))))
        # name
        s, t = rng.choice(SURNAMES, 2, replace=False)
        if rng.random() < 0.68:
            name = f"{rng.choice(A['word'])} {s}"
        else:
            name = str(rng.choice(NEUTRAL)).format(s=s, t=t)
        if name in used_names:
            name = f"{name} {rng.choice(['Norte', 'Sur', 'Centro', 'Levante', 'Hnos', '2000'])}"
        used_names.add(name)
        lf = rng.choice(["SL", "SA", "SLU", "SC", "Sole trader"], p=[0.62, 0.08, 0.10, 0.03, 0.17])
        if emp > 20 and lf == "Sole trader":
            lf = "SL"
        full_name = name if lf == "Sole trader" else f"{name} {lf}"
        cid = None
        while cid is None or cid in used_ids:  # ids must be unique
            cid = f"IND-{rng.integers(10**6, 10**7)}" if lf == "Sole trader" else f"{'A' if lf == 'SA' else 'B'}{rng.integers(10**7, 10**8)}"
        used_ids.add(cid)
        lon, lat = _rand_point(feats[pid], rng, centre=centres[pid][int(rng.integers(len(centres[pid])))]
                               if rng.random() < 0.8 else None, spread_km=float(rng.uniform(6, 16)))
        # activity code: version mix, some hardware wholesalers
        code09 = A["cnae09"] if not (a == "T02" and rng.random() < 0.25) else "4674"
        new = rng.random() < cfg["share_new_codes"]
        code = cfg["cnae_crosswalk"][code09] if new else code09
        revenue = emp * math.exp(rng.normal(math.log(170_000), 0.45))
        # truth: sells? how much?
        logit = math.log(A["p_sells"] / (1 - A["p_sells"])) + 0.35 * (math.log(emp) - A["size_mu"])
        sells = rng.random() < _sig(logit)
        eur = 0.0
        fam = [0] * 5
        carried = []
        if sells:
            eur = math.exp(8.85 + 0.95 * math.log(emp) + A["value_fx"] + peff[pid] + rng.normal(0, 0.65))
            fam = [int(rng.random() < p) for p in A["fam"]]
            if not any(fam):
                fam[int(np.argmax(A["fam"]))] = 1
            k = 1 + int(rng.random() < 0.45) + int(eur > 100_000 and rng.random() < 0.5)
            bw = np.array([brands[b]["weight"] * (2.5 if pid[:3] in brands[b]["strong_in"] else 1.0) for b in brands])
            carried = list(rng.choice(list(brands), size=min(k, len(brands)), replace=False, p=bw / bw.sum()))
        cls = _class_of(eur, classes)
        # website + text
        has_web = rng.random() < _sig(-1.0 + 0.55 * math.log(emp) + (0.5 if a in ("T05", "T06", "T07") else 0))
        social = (not has_web) and rng.random() < 0.25
        url = None
        if has_web:
            url = f"{s.lower()}-{name.split()[0].lower()}.example"
            frag = list(rng.choice(FILLER, 2, replace=False))
            if sells:
                if rng.random() < 0.70:
                    frag += list(rng.choice(STRONG, int(rng.integers(1, 4)), replace=False))
                if rng.random() < 0.50:
                    frag.append(str(rng.choice(AMBIGUOUS)))
                if rng.random() < 0.55:
                    frag += list(rng.choice(OTHER, int(rng.integers(1, 3)), replace=False))
                if carried and rng.random() < 0.12:
                    frag.append(f"distribuidor oficial {carried[0]}")
            else:
                if rng.random() < 0.05:
                    frag.append(str(rng.choice(STRONG)))
                if rng.random() < 0.35:
                    frag.append(str(rng.choice(AMBIGUOUS)))
                if rng.random() < 0.75:
                    frag += list(rng.choice(OTHER, int(rng.integers(1, 4)), replace=False))
            rng.shuffle(frag)
            readable = rng.random() < 0.86
            pages.append({"company_id": cid, "url": url, "read_ok": bool(readable),
                          "text": (name + ". " + ". ".join(frag) + ".") if readable else ""})
        # store locators
        for b in carried:
            if brands[b]["has_locator"] and rng.random() < 0.28 + 0.12 * cls:
                locators.append({"brand": b, "store_name": _store_name(name, rng),
                                 "province": feats[pid]["properties"]["na"],
                                 "lat": round(lat + rng.normal(0, 0.0018), 5),
                                 "lon": round(lon + rng.normal(0, 0.0024), 5)})
        rows.append({"company_id": cid, "name": full_name, "legal_form": lf, "cnae_code": code,
                     "employees": emp, "revenue_eur": round(revenue, -3) if rng.random() > 0.35 else None,
                     "local_units": 1 + int(rng.poisson(0.04 * emp)), "province_id": pid,
                     "lat": round(lat, 5), "lon": round(lon, 5), "website": url, "social_only": bool(social)})
        truth.append({"company_id": cid, "archetype": a, "sells": int(sells), "purchases_eur": round(eur),
                      "true_class": cls, **{f"fam_{k}": v for k, v in zip(fam_keys, fam)},
                      "brands": "|".join(carried)})
    reg = pd.DataFrame(rows)
    truth = pd.DataFrame(truth)
    # locator noise: entries of shops not in the registry (closed, other trades)
    for _ in range(int(0.04 * len(locators))):
        pid = str(rng.choice(prov.province_id, p=pw))
        lon, lat = _rand_point(feats[pid], rng)
        s = rng.choice(SURNAMES)
        locators.append({"brand": str(rng.choice([b for b in brands if brands[b]["has_locator"]])),
                         "store_name": f"{rng.choice(['Obras', 'Reformas', 'Bazar'])} {s}",
                         "province": feats[pid]["properties"]["na"], "lat": round(lat, 5), "lon": round(lon, 5)})
    reg.to_csv(RAW / "registry.csv", index=False)
    truth.to_csv(RAW / "truth_for_validation.csv", index=False)
    pd.DataFrame(locators).sample(frac=1, random_state=1).to_csv(RAW / "store_locators.csv", index=False)
    with open(RAW / "web_pages.jsonl", "w", encoding="utf-8") as fh:
        for p in pages:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------ survey
    df = reg.merge(truth, on="company_id")
    df = df[df.employees >= cfg["perimeter_min_employees"]].copy()
    grp = {"T01": "merchant", "T05": "merchant", "T07": "merchant", "T02": "hardware", "T04": "hardware",
           "T06": "hardware", "T03": "showroom", "T08": "showroom"}
    df["size_band"] = pd.cut(df.employees, [0, 2, 5, 10, 10**6], labels=["2", "3-5", "6-10", ">10"]).astype(str)
    df["stratum"] = df.archetype.map(grp) + "|" + df.province_id.str[:3] + "|" + df.size_band
    per = max(1, cfg["survey"]["n_interviews"] // df.stratum.nunique())
    sample = df.sample(frac=1, random_state=3).groupby("stratum").head(per)
    sv = []
    for r in sample.itertuples():
        sells = r.sells if rng.random() > 0.03 else 1 - r.sells
        c = r.true_class if sells else 0
        if sells and c == 0:
            c = 1
        if c and rng.random() < cfg["survey"]["class_noise"]:
            c = int(np.clip(c + rng.choice([-1, 1]), 1, 5))
        fams = [getattr(r, f"fam_{k}") for k in fam_keys] if sells else [0] * 5
        tot = sum(fams) or 1
        sv.append({"company_id": r.company_id, "stratum": r.stratum, "sells_category": int(sells),
                   "purchase_class": c, **{f"share_{k}": round(f / tot * 100) if sells else 0 for k, f in zip(fam_keys, fams)},
                   "trend_12m": str(rng.choice(["up", "stable", "down"], p=[0.35, 0.45, 0.20])) if sells else None})
    pd.DataFrame(sv).to_csv(RAW / "survey.csv", index=False)

    # ---------------------------------------------------- client + sales agents
    g = cfg["growth"]
    cust_pool = df[df.brands.str.contains(CLIENT_BRAND, na=False)]
    by_prov = cust_pool.groupby("province_id").size().sort_values(ascending=False)
    homes = []
    for pid in by_prov.index:
        if all(haversine_km(prov.set_index("province_id").lon[pid], prov.set_index("province_id").lat[pid],
                            prov.set_index("province_id").lon[h], prov.set_index("province_id").lat[h]) > 120 for h in homes):
            homes.append(pid)
        if len(homes) == g["n_agents"]:
            break
    P = prov.set_index("province_id")
    cover = {}
    for pid in P.index:
        d = {h: haversine_km(P.lon[pid], P.lat[pid], P.lon[h], P.lat[h]) for h in homes}
        h = min(d, key=d.get)
        if d[h] <= 140:
            cover[pid] = h
    agents = []
    for k, h in enumerate(homes, start=1):
        fn, ln = rng.choice(FIRST), rng.choice(SURNAMES)
        agents.append({"agent_id": f"AG{k:02d}", "agent": f"{fn} {ln}", "home_province": h,
                       "provinces": "|".join(sorted(p for p, hh in cover.items() if hh == h))})
    agents = pd.DataFrame(agents)
    agents.to_csv(RAW / "agents.csv", index=False)
    home_to_agent = dict(zip(agents.home_province, agents.agent_id))
    cust = []
    for r in cust_pool.itertuples():
        covered = r.province_id in cover
        if rng.random() > (0.88 if covered else 0.30):
            continue
        nb = len(r.brands.split("|"))
        sow = float(np.clip(rng.beta(*{1: (7, 3), 2: (4, 5), 3: (2.5, 6)}[nb]), 0.03, 0.97))
        fams = [k for k in fam_keys if getattr(r, f"fam_{k}") and rng.random() < 0.7] or \
               [next(k for k in fam_keys if getattr(r, f"fam_{k}"))]
        prev_class = r.true_class if rng.random() > 0.2 else int(np.clip(r.true_class + rng.choice([-1, 1]), 1, 5))
        cust.append({"company_id": r.company_id, "sellin_eur": round(r.purchases_eur * sow, -2),
                     "families_bought": "|".join(fams), "potential_class_prev_project": prev_class,
                     "agent_id": home_to_agent.get(cover.get(r.province_id)), "since": int(rng.integers(2008, 2026))})
    pd.DataFrame(cust).to_csv(RAW / "client_customers.csv", index=False)


if __name__ == "__main__":
    generate()
