from __future__ import annotations

import sqlite3

import pandas as pd

from ecnlp import db
from ecnlp.config import load_config
from ecnlp.identifiers import assign_identifiers, match_identifiers, norm_ticker

SEC = pd.DataFrame([
    {"tic": "NVDA", "cik": "0001045810", "sec_name": "NVIDIA CORP"},
    {"tic": "CAT", "cik": "0000018230", "sec_name": "CATERPILLAR INC"},
    {"tic": "BRK.B", "cik": "0001067983", "sec_name": "BERKSHIRE HATHAWAY INC"},
    {"tic": "META", "cik": "0001326801", "sec_name": "Meta Platforms, Inc."},
])
COMP = pd.DataFrame([
    {"gvkey": "117768", "iid": "01", "tic": "NVDA", "cik": "0001045810", "conm": "NVIDIA CORP", "priusa": "01"},
    {"gvkey": "002285", "iid": "01", "tic": "CAT", "cik": "0000018230", "conm": "CATERPILLAR INC", "priusa": "01"},
    {"gvkey": "170617", "iid": "01", "tic": "FB", "cik": "0001326801", "conm": "META PLATFORMS", "priusa": "01"},
    {"gvkey": "111111", "iid": "01", "tic": "DUP", "cik": None, "conm": "A", "priusa": "01"},
    {"gvkey": "222222", "iid": "02", "tic": "DUP", "cik": None, "conm": "B", "priusa": "01"},
])


def test_norm_ticker():
    assert norm_ticker("brk-b") == norm_ticker("BRK/B") == "BRK.B"


def test_match_ticker_cik_fallback_ambiguous_and_missing():
    res = match_identifiers(["NVDA", "META", "BRK.B", "DUP", "ZZZZ"], SEC, COMP).set_index("ticker")
    assert res.loc["NVDA", "gvkey"] == "117768" and res.loc["NVDA", "id_source"] == "compustat_ticker"
    assert res.loc["META", "gvkey"] == "170617" and res.loc["META", "id_source"] == "compustat_cik"
    assert res.loc["BRK.B", "matched"] == 0 and "no Compustat company" in res.loc["BRK.B", "id_note"]
    assert res.loc["DUP", "gvkey"] == "111111"          # primary US issue wins
    assert res.loc["ZZZZ", "matched"] == 0 and pd.isna(res.loc["ZZZZ", "cik"])


def test_no_wrds_fills_cik_only():
    res = match_identifiers(["NVDA"], SEC, None).iloc[0]
    assert res["cik"] == "0001045810" and res["gvkey"] is None and "pending" in res["id_note"]


def test_stage_writes_companies_and_csvs(cfg_path):
    cfg = load_config(str(cfg_path))
    cfg.paths.ensure()
    wrds_dir = cfg.paths.root / "raw" / "wrds"
    wrds_dir.mkdir(parents=True)
    COMP.assign(gvkey=COMP["gvkey"].str.lstrip("0")).to_csv(wrds_dir / "compustat_ids.csv", index=False)
    sec_json = {str(i): {"cik_str": int(r.cik), "ticker": r.tic.replace(".", "-"), "title": r.sec_name}
                for i, r in enumerate(SEC.itertuples())}
    con = db.connect(cfg.paths.db)
    out = assign_identifiers(cfg, con, sec_fetch=lambda: sec_json)
    assert out == {"tickers": 3, "gvkey": 2, "cik": 3, "unmatched": 1, "wrds_loaded": True}
    rows = dict(con.execute("SELECT ticker, gvkey FROM companies").fetchall())
    assert rows == {"NVDA": "117768", "CAT": "002285", "BRK.B": None}
    um = pd.read_csv(cfg.paths.processed / "identifiers_unmatched.csv")
    assert list(um["ticker"]) == ["BRK.B"]
