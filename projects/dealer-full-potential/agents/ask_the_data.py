"""PLACEHOLDER - "Ask the data" assistant (phase 2).

Design: the language model never sees the dealer database. It only chooses
which local tool to call and with which parameters (function calling); the
tool runs here, on the processed data, and the model writes the answer from
the tool's small aggregated result.

    question -> LLM picks tool + params -> local tool computes -> LLM answers
                                              |
                       multi-client mode: portfolio fields stripped first

The two tools below already work without any LLM, so the interface can be
tested today:

    PYTHONPATH=src python agents/ask_the_data.py

To add the LLM, set an endpoint and key in the environment (never commit
them) and implement `answer()`.
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PORTFOLIO_FIELDS = ["is_customer", "sellin_eur", "share_of_wallet", "lever", "lever_value_eur", "agent_id",
                    "missing_families"]

TOOLS = [
    {"name": "analyse_market",
     "description": "Aggregate companies and full potential by a dimension, optionally within one province.",
     "parameters": {"by": ["dealer_type", "final_class", "province_id"], "province_id": "optional NUTS3 code"}},
    {"name": "list_dealers",
     "description": "Return the top dealers by full potential that match simple filters.",
     "parameters": {"province_id": "optional", "dealer_type": "optional T01-T08", "min_class": "0-5",
                    "limit": "max 50"}},
]


def _data(multi_client: bool = True) -> pd.DataFrame:
    df = pd.read_csv(ROOT / "data" / "processed" / "growth_by_company.csv")
    return df.drop(columns=PORTFOLIO_FIELDS) if multi_client else df


def analyse_market(by: str = "dealer_type", province_id: str | None = None, multi_client: bool = True) -> pd.DataFrame:
    df = _data(multi_client)
    if province_id:
        df = df[df.province_id == province_id]
    return (df.groupby(by).agg(companies=("company_id", "size"),
                               sellers=("final_class", lambda s: int((s > 0).sum())),
                               full_potential_eur=("full_potential_eur", "sum"))
              .sort_values("full_potential_eur", ascending=False).round(0))


def list_dealers(province_id=None, dealer_type=None, min_class=0, limit=20, multi_client=True) -> pd.DataFrame:
    df = _data(multi_client)
    if province_id:
        df = df[df.province_id == province_id]
    if dealer_type:
        df = df[df.dealer_type == dealer_type]
    df = df[df.final_class >= int(min_class)]
    return df.sort_values("full_potential_eur", ascending=False).head(min(int(limit), 50))[
        ["name", "province_id", "dealer_type", "final_class", "class_source"]]


def answer(question: str) -> str:
    """Phase 2: send `question` + TOOLS to the LLM, run the tool it picks, return its answer."""
    if not os.getenv("LLM_API_KEY"):
        raise NotImplementedError("Phase 2: set LLM_API_KEY / endpoint and implement the tool-calling loop")
    raise NotImplementedError


if __name__ == "__main__":
    print(analyse_market("dealer_type").head(), "\n")
    print(list_dealers(province_id="ES618", min_class=4, limit=5))
