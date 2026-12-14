"""Run everything: python -m dealerfp [--regenerate]"""
from __future__ import annotations

import argparse
import json

from . import export, growth, model, pipeline
from .common import PROCESSED
from .generate import generate


def main() -> None:
    ap = argparse.ArgumentParser(description="Dealer Full-Potential Tool")
    ap.add_argument("--regenerate", action="store_true", help="re-create the synthetic raw data first")
    args = ap.parse_args()
    if args.regenerate:
        generate()
        print("synthetic raw data regenerated")
    p = pipeline.run()
    pe = pipeline.evaluate(p)
    m = model.run(p["companies"])
    g = growth.run(m["companies"])
    with open(PROCESSED / "quality_report.json", "w", encoding="utf-8") as fh:
        json.dump({"pipeline": pe, "model": m["report"]}, fh, indent=2)
    print(json.dumps({k: m["report"][k] for k in ("stage1_auc_full", "stage1_auc_structural only",
                                                   "stage2_within1_full", "estimated_market_eur_m",
                                                   "true_market_eur_m")}, indent=1))
    print("database ->", export.excel(m))
    print("platform ->", export.dashboard(p, m, g, pe))


if __name__ == "__main__":
    main()
