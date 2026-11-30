"""NLP-11: permanent company identifiers (GVKEY, with CIK as backup).

Tickers change (FB -> META) and get reused, so every company gets:

* cik    - SEC Central Index Key, from the free SEC ticker file
           https://www.sec.gov/files/company_tickers.json
* gvkey  - Compustat company key, from WRDS (comp.security + comp.company)

WRDS data comes from one of two places, checked in this order:

1. A CSV export at  <data_dir>/raw/wrds/compustat_ids.csv  with columns
   gvkey, tic, cik, conm (optional: iid, priusa). Get it from the WRDS web
   query: Compustat > North America > Security (tic, iid) joined with
   Company (cik, conm, priusa), or run this stage once with option 2.
2. The `wrds` Python package (pip install wrds) with WRDS_USERNAME set.
   The query result is saved to the CSV above so later runs work offline.

Matching, per ticker:
  a) Compustat ticker match. Several GVKEYs -> keep the one whose iid is the
     company's primary US issue (priusa); otherwise flagged as ambiguous.
  b) No ticker match -> match on the SEC CIK (catches ticker changes).
  c) Still nothing -> unmatched, with the reason.

Run:  python -m ecnlp.pipeline ids
Writes companies.gvkey / cik / id_source / id_note, plus
processed/company_identifiers.csv and processed/identifiers_unmatched.csv.
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import time
from pathlib import Path

import pandas as pd

from . import db
from .config import Config

log = logging.getLogger("ecnlp")

SEC_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_CACHE_DAYS = 30


def norm_ticker(t: str) -> str:
    """BRK-B, BRK/B, brk.b -> BRK.B (SEC uses dashes, Compustat dots)."""
    return str(t).strip().upper().replace("-", ".").replace("/", ".")


def _pad(v, width: int) -> str | None:
    if v is None or (isinstance(v, float) and pd.isna(v)) or str(v).strip() in ("", "nan", "None"):
        return None
    s = str(v).strip()
    if s.endswith(".0"):
        s = s[:-2]
    return s.zfill(width)


# ------------------------------------------------------------------ sources
def load_sec_tickers(cache_dir: Path, fetch=None) -> pd.DataFrame:
    """SEC ticker -> CIK table (cached for SEC_CACHE_DAYS)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / "company_tickers.json"
    fresh = path.exists() and (time.time() - path.stat().st_mtime) < SEC_CACHE_DAYS * 86400
    if not fresh:
        if fetch is None:
            import requests

            ua = os.environ.get("SEC_USER_AGENT")
            if not ua:
                log.warning("SEC_USER_AGENT not set; SEC asks for 'Name email@domain' (set it in .env)")
                ua = "EarningsCallsNLP student research project"

            def fetch():
                r = requests.get(SEC_URL, headers={"User-Agent": ua}, timeout=30)
                r.raise_for_status()
                return r.json()
        try:
            path.write_text(json.dumps(fetch()))
        except Exception as exc:
            if not path.exists():
                raise
            log.warning("SEC download failed (%s); using cached copy", exc)
    raw = json.loads(path.read_text())
    rows = raw.values() if isinstance(raw, dict) else raw
    df = pd.DataFrame(rows).rename(columns={"cik_str": "cik", "title": "sec_name"})
    df["tic"] = df["ticker"].map(norm_ticker)
    df["cik"] = df["cik"].map(lambda v: _pad(v, 10))
    return df[["tic", "cik", "sec_name"]].drop_duplicates("tic")


def load_compustat(wrds_dir: Path, tickers: list[str], ciks: list[str]) -> pd.DataFrame | None:
    """Compustat ids from the CSV export, else from WRDS (then cached to CSV)."""
    path = wrds_dir / "compustat_ids.csv"
    if not path.exists():
        user = os.environ.get("WRDS_USERNAME")
        try:
            import wrds  # type: ignore
        except ImportError:
            wrds = None
        if wrds is None or not user:
            log.warning("No WRDS data: put a Compustat export at %s or install `wrds` and set "
                        "WRDS_USERNAME. Only CIKs will be filled.", path)
            return None
        tic_list = ",".join(f"'{t}'" for t in tickers)
        cik_list = ",".join(f"'{c}'" for c in ciks if c) or "''"
        sql = f"""
            SELECT s.gvkey, s.iid, s.tic, c.cik, c.conm, c.priusa
            FROM comp.security s JOIN comp.company c ON s.gvkey = c.gvkey
            WHERE s.tic IN ({tic_list}) OR c.cik IN ({cik_list})
        """
        log.info("Querying WRDS Compustat for %d tickers", len(tickers))
        conn = wrds.Connection(wrds_username=user)
        try:
            out = conn.raw_sql(sql)
        finally:
            conn.close()
        wrds_dir.mkdir(parents=True, exist_ok=True)
        out.to_csv(path, index=False)
    df = pd.read_csv(path, dtype=str)
    df.columns = [c.strip().lower() for c in df.columns]
    missing = {"gvkey", "tic", "cik"} - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns {sorted(missing)}")
    for col in ("iid", "priusa", "conm"):
        if col not in df.columns:
            df[col] = None
    df["tic"] = df["tic"].map(lambda t: norm_ticker(t) if isinstance(t, str) else None)
    df["gvkey"] = df["gvkey"].map(lambda v: _pad(v, 6))
    df["cik"] = df["cik"].map(lambda v: _pad(v, 10))
    return df


# ------------------------------------------------------------------ matching
def match_identifiers(tickers: list[str], sec: pd.DataFrame, comp: pd.DataFrame | None) -> pd.DataFrame:
    """One row per ticker: ticker, gvkey, cik, conm, id_source, id_note, matched."""
    sec_map = sec.set_index("tic")[["cik", "sec_name"]].to_dict("index")
    out = []
    for t in tickers:
        nt = norm_ticker(t)
        s = sec_map.get(nt)
        cik = s["cik"] if s else None
        row = {"ticker": t, "gvkey": None, "cik": cik, "conm": s["sec_name"] if s else None,
               "id_source": None, "id_note": None}
        notes = []
        if comp is None:
            row["id_source"] = "sec" if cik else None
            notes.append("GVKEY pending: no WRDS data loaded")
            if not cik:
                notes.append("ticker not in SEC list")
        else:
            hits = comp[comp["tic"] == nt]
            source = "compustat_ticker"
            if hits.empty and cik:
                hits = comp[comp["cik"] == cik]
                source = "compustat_cik"
                if not hits.empty:
                    notes.append("ticker not in Compustat; matched by SEC CIK (possible ticker change)")
            if hits["gvkey"].nunique() > 1:
                primary = hits[hits["iid"].notna() & (hits["iid"] == hits["priusa"])]
                if primary["gvkey"].nunique() == 1:
                    hits = primary
                    notes.append("several GVKEYs; kept primary US issue")
                else:
                    notes.append(f"ambiguous: GVKEYs {sorted(hits['gvkey'].unique())}; check by hand")
                    hits = hits.iloc[0:0]
            if not hits.empty:
                h = hits.iloc[0]
                row.update(gvkey=h["gvkey"], conm=h["conm"] if pd.notna(h["conm"]) else row["conm"],
                           id_source=source)
                if h["cik"] and cik and h["cik"] != cik:
                    notes.append(f"CIK differs: SEC {cik}, Compustat {h['cik']}")
                row["cik"] = cik or h["cik"]
            elif not any(n.startswith("ambiguous") for n in notes):
                if cik:
                    notes.append(f"no Compustat company for ticker or CIK {cik}")
                    row["id_source"] = "sec"
                else:
                    notes.append("not in SEC list or Compustat (check ticker or delisting)")
        row["id_note"] = "; ".join(notes) or None
        row["matched"] = int(row["gvkey"] is not None)
        out.append(row)
    return pd.DataFrame(out)


# ------------------------------------------------------------------ stage
def assign_identifiers(cfg: Config, con: sqlite3.Connection, sec_fetch=None) -> dict:
    raw = cfg.paths.root / "raw"
    sec = load_sec_tickers(raw / "sec", fetch=sec_fetch)
    tickers = list(cfg.tickers)
    ciks = [sec.set_index("tic")["cik"].get(norm_ticker(t)) for t in tickers]
    comp = load_compustat(raw / "wrds", [norm_ticker(t) for t in tickers], ciks)
    res = match_identifiers(tickers, sec, comp)

    db.update_partial(con, "companies", "ticker", [
        {"ticker": r.ticker, "gvkey": r.gvkey, "cik": r.cik, "id_source": r.id_source, "id_note": r.id_note}
        for r in res.itertuples()])
    con.commit()

    cfg.paths.processed.mkdir(parents=True, exist_ok=True)
    res.to_csv(cfg.paths.processed / "company_identifiers.csv", index=False)
    unmatched = res[res["matched"] == 0][["ticker", "cik", "conm", "id_note"]]
    unmatched.to_csv(cfg.paths.processed / "identifiers_unmatched.csv", index=False)
    summary = {"tickers": len(res), "gvkey": int(res["matched"].sum()),
               "cik": int(res["cik"].notna().sum()), "unmatched": len(unmatched),
               "wrds_loaded": comp is not None}
    log.info("Identifiers: %s", summary)
    for r in unmatched.itertuples():
        log.warning("  no GVKEY for %s: %s", r.ticker, r.id_note)
    return summary
