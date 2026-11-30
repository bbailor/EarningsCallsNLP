"""Analysis-ready exports and the coverage report (SDS: sample attrition)."""
from __future__ import annotations

import logging
import sqlite3
from pathlib import Path

import pandas as pd

from . import db
from .config import Config

log = logging.getLogger(__name__)


def _write(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".parquet":
        try:
            df.to_parquet(path, index=False)
            return path
        except (ImportError, ValueError):
            path = path.with_suffix(".csv")
    df.to_csv(path, index=False)
    return path


def build_ai_contexts(con: sqlite3.Connection, window: int = 1) -> pd.DataFrame:
    """Each AI-term sentence with +/- `window` sentences from the same speaker turn.

    This is the unit the SDS specifies for FinBERT and BERTopic (mention + context).
    """
    return build_contexts(con, window, flag="has_ai_term")


def build_contexts(con: sqlite3.Connection, window: int = 1, flag: str = "has_ai_term") -> pd.DataFrame:
    """Each sentence with `flag` set (has_ai_term or has_tech_term), plus +/- `window`
    sentences from the same speaker turn. Boilerplate sentences are never centres."""
    if flag not in ("has_ai_term", "has_tech_term"):
        raise ValueError(f"flag must be has_ai_term or has_tech_term, got {flag!r}")
    s = db.read_df(con, "SELECT sentence_id, call_id, segment_id, sent_idx, section, speaker_type, text, "
                        "is_boilerplate, has_ai_term, ai_terms, has_tech_term, tech_categories FROM sentences "
                        "ORDER BY call_id, segment_id, sent_idx")
    if s.empty:
        return s
    rows = []
    for seg_id, g in s.groupby("segment_id", sort=False):
        texts = g["text"].tolist()
        for k, r in enumerate(g.itertuples(index=False)):
            if getattr(r, flag) != 1 or r.is_boilerplate == 1:
                continue
            lo, hi = max(0, k - window), min(len(texts), k + window + 1)
            rows.append({"sentence_id": r.sentence_id, "call_id": r.call_id, "segment_id": seg_id,
                         "section": r.section, "speaker_type": r.speaker_type, "ai_terms": r.ai_terms,
                         "tech_categories": r.tech_categories,
                         "sentence": r.text, "context_text": " ".join(texts[lo:hi])})
    return pd.DataFrame(rows)


def export_all(cfg: Config, con: sqlite3.Connection) -> dict[str, str]:
    out = cfg.paths.processed
    files: dict[str, str] = {}

    meta_cols = ("c.ticker, c.call_key, c.fiscal_year, c.fiscal_quarter, c.call_date_et, c.call_session, "
                 "co.sector, co.yf_sector, co.industry")
    sent = db.read_df(con, f"""
        SELECT s.*, {meta_cols}
        FROM sentences s JOIN calls c USING(call_id) LEFT JOIN companies co ON co.ticker = c.ticker
        WHERE s.is_boilerplate = 0
        ORDER BY s.call_id, s.segment_id, s.sent_idx""")
    files["sentences"] = str(_write(sent, out / "nlp_sentences.parquet"))

    ctx = build_ai_contexts(con)
    if not ctx.empty:
        meta = db.read_df(con, f"SELECT c.call_id, {meta_cols} FROM calls c LEFT JOIN companies co ON co.ticker=c.ticker")
        ctx = ctx.merge(meta, on="call_id", how="left")
    files["ai_contexts"] = str(_write(ctx, out / "nlp_ai_contexts.parquet"))

    segs = db.read_df(con, f"""
        SELECT g.segment_id, g.call_id, g.component_order, g.speaker_name, g.speaker_type, g.speaker_title,
               g.section, g.text_clean, g.n_words, {meta_cols}
        FROM segments g JOIN calls c USING(call_id) LEFT JOIN companies co ON co.ticker = c.ticker
        WHERE g.is_operator = 0 ORDER BY g.call_id, g.component_order""")
    files["segments"] = str(_write(segs, out / "nlp_segments.parquet"))

    # One row per call: transcript stats + company attributes + market reaction.
    has_er = con.execute("SELECT name FROM sqlite_master WHERE name='event_returns'").fetchone()
    er_join = "LEFT JOIN event_returns e ON e.call_id = c.call_id" if has_er else ""
    er_cols = ", e.*" if has_er else ""
    if con.execute("SELECT name FROM sqlite_master WHERE name='call_scores'").fetchone():
        er_join += " LEFT JOIN call_scores ns ON ns.call_id = c.call_id"
        er_cols += ", ns.*"
    master = db.read_df(con, f"""
        SELECT c.*, co.company_name AS co_name, co.gvkey, co.cik, co.sector, co.industry, co.yf_sector, co.yf_industry,
               co.yf_market_cap {er_cols}
        FROM calls c LEFT JOIN companies co ON co.ticker = c.ticker {er_join}
        ORDER BY c.ticker, c.call_date_et""")
    master = master.loc[:, ~master.columns.duplicated()]
    if "n_words_ex_operator" in master and "n_ai_sentences" in master:
        master["ai_sentences_per_1000_words"] = master["n_ai_sentences"] / master["n_words_ex_operator"].where(
            master["n_words_ex_operator"] > 0) * 1000
    files["calls_master"] = str(_write(master, out / "calls_master.csv"))

    cov = coverage_report(con, cfg.date_from, cfg.date_to)
    files["coverage"] = str(_write(cov, out / "coverage_report.csv"))
    for k, v in files.items():
        log.info("export %-12s -> %s", k, v)
    return files


QUARTER_DAYS = 365.25 / 4
MAX_CALL_GAP_DAYS = 120   # consecutive quarterly calls are ~91 days apart; more than this = a missing quarter
EDGE_GRACE_DAYS = 30      # calls land ~1 month after quarter end, so allow this much at either end


def quarter_gaps(call_dates: list[str], date_from: str, date_to: str) -> tuple[int, str]:
    """Estimate missing quarterly calls from the gaps between call dates.

    Works on call dates rather than fiscal quarters, so it handles companies
    with different fiscal calendars. A gap of more than 120 days between two
    calls counts round(gap / 91.3) - 1 missing quarters; the stretch before
    the first call and after the last counts floor((gap - 30) / 91.3).
    Returns (number missing, "from..to (n)" windows separated by "; ").
    """
    start, end = pd.Timestamp(date_from), pd.Timestamp(date_to)
    days = sorted(pd.Timestamp(d) for d in call_dates if d)
    if not days:
        n = max(0, int(((end - start).days - EDGE_GRACE_DAYS) // QUARTER_DAYS))
        return n, f"{start:%Y-%m}..{end:%Y-%m} ({n})" if n else ""
    windows, total = [], 0

    def add(a: pd.Timestamp, b: pd.Timestamp, n: int) -> None:
        nonlocal total
        if n > 0:
            total += n
            windows.append(f"{a:%Y-%m}..{b:%Y-%m} ({n})")

    add(start, days[0], int(((days[0] - start).days - EDGE_GRACE_DAYS) // QUARTER_DAYS))
    for a, b in zip(days, days[1:]):
        gap = (b - a).days
        if gap > MAX_CALL_GAP_DAYS:
            add(a, b, max(1, round(gap / QUARTER_DAYS) - 1))
    add(days[-1], end, int(((end - days[-1]).days - EDGE_GRACE_DAYS) // QUARTER_DAYS))
    return total, "; ".join(windows)


def coverage_report(con: sqlite3.Connection, date_from: str | None = None, date_to: str | None = None) -> pd.DataFrame:
    """One row per ticker: API -> selected -> text -> keywords -> market -> event returns.

    With date_from/date_to, also flags missing quarters among calls with text
    (`missing_quarters`, `missing_quarter_windows`). When only AI-mentioning
    calls are pulled (`include_non_ai_calls: false`), gaps include quarters
    without AI talk, not only missing transcripts.
    """
    has_er = con.execute("SELECT name FROM sqlite_master WHERE name='event_returns'").fetchone()
    er = db.read_df(con, "SELECT * FROM event_returns") if has_er else pd.DataFrame()
    calls = db.read_df(con, "SELECT ticker, call_id, status, call_date_et, n_ai_sentences, n_tech_sentences FROM calls")
    cos = db.read_df(con, "SELECT ticker, company_name, n_calls_api, n_calls_ai, yf_symbol, yf_status FROM companies")
    rows = []
    for t in sorted(set(cos["ticker"]) | set(calls["ticker"])):
        c = calls[calls["ticker"] == t]
        co = cos[cos["ticker"] == t]
        e = er[er["ticker"] == t] if len(er) else pd.DataFrame()
        cars = e.filter(like="car_mkt_") if len(e) else pd.DataFrame()
        ok_dates = c.loc[c["status"] == "ok", "call_date_et"].dropna().tolist()
        gaps = quarter_gaps(ok_dates, date_from, date_to) if date_from and date_to else (None, None)
        rows.append({
            "ticker": t,
            "company_name": co["company_name"].iloc[0] if len(co) else None,
            "calls_in_api": co["n_calls_api"].iloc[0] if len(co) else None,
            "calls_mentioning_ai": co["n_calls_ai"].iloc[0] if len(co) else None,
            "calls_selected": len(c),
            "calls_with_text": int((c["status"] == "ok").sum()),
            "calls_no_text": int((c["status"] == "no_text").sum()),
            "calls_error": int((c["status"] == "error").sum()),
            "calls_pending": int((c["status"] == "pending").sum()),
            "calls_with_ai_keyword": int((c["n_ai_sentences"].fillna(0) > 0).sum()),
            "calls_with_tech_keyword": int((c["n_tech_sentences"].fillna(0) > 0).sum()),
            "yf_status": co["yf_status"].iloc[0] if len(co) else None,
            "events_all_windows": int(cars.notna().all(axis=1).sum()) if len(cars) and cars.shape[1] else 0,
            "first_call": min(ok_dates) if ok_dates else None,
            "last_call": max(ok_dates) if ok_dates else None,
            "missing_quarters": gaps[0],
            "missing_quarter_windows": gaps[1],
        })
    return pd.DataFrame(rows)
