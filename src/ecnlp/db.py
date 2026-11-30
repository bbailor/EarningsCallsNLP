"""SQLite storage (SDS Section 5).

Tables created here are the ingestion/preparation half of the SDS design:
companies, calls, segments, sentences, market_data, yf_earnings_dates,
run_log, plus event_returns (rebuilt by events.py). The NLP stage adds
sentiment (FinBERT), topics + topic_assignments (BERTopic) and call_scores
(rebuilt by nlp_scores.py); they join on call_id / sentence_id.

`segments` is new relative to the SDS ERD: it holds one row per speaker turn
so sentences can be traced to a speaker and section.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS companies (
    ticker            TEXT PRIMARY KEY,
    company_name      TEXT,
    sector            TEXT,
    industry          TEXT,
    exchange          TEXT,
    mic               TEXT,
    country           TEXT,
    currency          TEXT,
    issuer_id         TEXT,
    isin              TEXT,
    ec_ambiguous      INTEGER,
    ec_issuer_count   INTEGER,
    n_calls_api       INTEGER,
    n_calls_ai        INTEGER,
    yf_symbol         TEXT,
    yf_sector         TEXT,
    yf_industry       TEXT,
    yf_market_cap     REAL,
    yf_shares_out     REAL,
    yf_quote_type     TEXT,
    yf_status         TEXT,
    updated_at        TEXT
);

CREATE TABLE IF NOT EXISTS calls (
    call_id              INTEGER PRIMARY KEY,   -- earningscalls.dev earnings call id
    call_key             TEXT,                  -- e.g. NVDA_2025Q3 (SDS-style id)
    ticker               TEXT NOT NULL,
    company_name         TEXT,
    transcript_title     TEXT,
    event_type           TEXT,
    fiscal_year          INTEGER,
    fiscal_quarter       INTEGER,
    event_datetime_raw   TEXT,
    event_datetime_utc   TEXT,
    event_datetime_et    TEXT,
    call_date_et         TEXT,
    call_session         TEXT,                  -- pre_market / intraday / after_close / unknown
    mentions_ai          INTEGER,               -- matched the API full-text AI query
    ai_query             TEXT,
    text_source          TEXT,                  -- speakers / transcript / none
    has_speaker_labels   INTEGER,
    n_segments           INTEGER,
    n_sentences          INTEGER,
    n_words              INTEGER,
    n_words_ex_operator  INTEGER,
    n_ai_sentences       INTEGER,
    n_tech_sentences     INTEGER,               -- non-boilerplate sentences with any NLP-13 term
    status               TEXT,                  -- ok / no_text / error / pending
    status_detail        TEXT,
    pulled_at            TEXT,
    FOREIGN KEY (ticker) REFERENCES companies(ticker)
);
CREATE INDEX IF NOT EXISTS ix_calls_ticker ON calls(ticker, call_date_et);

CREATE TABLE IF NOT EXISTS segments (
    segment_id       TEXT PRIMARY KEY,          -- <call_id>-<order>
    call_id          INTEGER NOT NULL,
    component_order  INTEGER,
    speaker_name     TEXT,
    speaker_type     TEXT,                      -- executive / analyst / operator / ...
    speaker_title    TEXT,
    section          TEXT,                      -- prepared_remarks / qa
    text_raw         TEXT,
    text_clean       TEXT,
    n_words          INTEGER,
    is_operator      INTEGER,
    FOREIGN KEY (call_id) REFERENCES calls(call_id)
);
CREATE INDEX IF NOT EXISTS ix_segments_call ON segments(call_id);

CREATE TABLE IF NOT EXISTS sentences (
    sentence_id   TEXT PRIMARY KEY,             -- <call_id>-<order>-<idx>, stable across runs
    call_id       INTEGER NOT NULL,
    segment_id    TEXT NOT NULL,
    sent_idx      INTEGER,
    section       TEXT,
    speaker_type  TEXT,
    text          TEXT,
    n_words       INTEGER,
    is_boilerplate INTEGER,                     -- safe-harbor / forward-looking disclaimer
    has_ai_term   INTEGER,                      -- any term in cleaning.ai_categories
    ai_terms      TEXT,                         -- pipe-separated matched AI terms
    has_tech_term INTEGER,                      -- any term in cleaning.tech_terms (NLP-13)
    tech_terms    TEXT,                         -- pipe-separated matched terms, all categories
    tech_categories TEXT,                       -- pipe-separated categories, e.g. ai_general|genai_llm
    FOREIGN KEY (segment_id) REFERENCES segments(segment_id)
);
CREATE INDEX IF NOT EXISTS ix_sentences_call ON sentences(call_id);

CREATE TABLE IF NOT EXISTS market_data (
    ticker     TEXT NOT NULL,                   -- transcript ticker (yf symbol in companies)
    date       TEXT NOT NULL,
    open       REAL, high REAL, low REAL, close REAL, adj_close REAL,
    volume     REAL,
    dividends  REAL,
    splits     REAL,
    ret        REAL,                            -- simple return on adj_close
    log_ret    REAL,
    flag       TEXT,                            -- data-quality flags, pipe separated
    PRIMARY KEY (ticker, date)
);

CREATE TABLE IF NOT EXISTS yf_earnings_dates (
    ticker             TEXT NOT NULL,
    earnings_datetime  TEXT NOT NULL,
    earnings_date_et   TEXT,
    eps_estimate       REAL,
    eps_reported       REAL,
    surprise_pct       REAL,
    PRIMARY KEY (ticker, earnings_datetime)
);

-- event_returns is derived data: rebuilt with pandas.to_sql by events.py on every
-- run, with one column per configured window (car_mkt_0_1, car_mm_m1_1, ...).

CREATE TABLE IF NOT EXISTS sentiment (
    unit_type    TEXT NOT NULL,                 -- sentence / ai_context
    unit_id      TEXT NOT NULL,                 -- sentence_id (ai_context: id of the AI sentence)
    model        TEXT NOT NULL,                 -- e.g. ProsusAI/finbert
    call_id      INTEGER NOT NULL,
    text_hash    TEXT,                          -- unit is re-scored when its text changes
    label        TEXT,                          -- positive / negative / neutral (argmax)
    p_positive   REAL,
    p_negative   REAL,
    p_neutral    REAL,
    score        REAL,                          -- p_positive - p_negative, in [-1, 1]
    scored_at    TEXT,
    PRIMARY KEY (unit_type, unit_id, model)
);
CREATE INDEX IF NOT EXISTS ix_sentiment_call ON sentiment(call_id);

CREATE TABLE IF NOT EXISTS topics (
    corpus              TEXT NOT NULL,          -- sentences / ai_contexts
    topic_id            INTEGER NOT NULL,       -- -1 = BERTopic outlier cluster
    name                TEXT,
    n_docs              INTEGER,
    top_words           TEXT,                   -- pipe separated, c-TF-IDF order
    representative_doc  TEXT,
    model               TEXT,
    fitted_at           TEXT,
    PRIMARY KEY (corpus, topic_id)
);

CREATE TABLE IF NOT EXISTS topic_assignments (
    corpus    TEXT NOT NULL,
    unit_id   TEXT NOT NULL,                    -- sentence_id
    call_id   INTEGER NOT NULL,
    topic_id  INTEGER,
    prob      REAL,                             -- HDBSCAN membership; NULL if reassigned from outlier
    PRIMARY KEY (corpus, unit_id)
);
CREATE INDEX IF NOT EXISTS ix_topic_assignments_call ON topic_assignments(call_id);

-- call_scores is derived data: rebuilt with pandas.to_sql by nlp_scores.py.

CREATE TABLE IF NOT EXISTS run_log (
    run_id        TEXT,
    stage         TEXT,
    started_at    TEXT,
    finished_at   TEXT,
    api_requests  INTEGER,
    cache_hits    INTEGER,
    status        TEXT,
    notes         TEXT
);
"""


def connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    con.execute("PRAGMA foreign_keys = OFF")   # stages can run independently
    con.execute("PRAGMA journal_mode = WAL")
    con.executescript(SCHEMA)
    _add_missing_columns(con)
    return con


# Columns added after the first release. CREATE TABLE IF NOT EXISTS does not
# touch an existing table, so older databases get them with ALTER TABLE.
_ADDED_COLUMNS = {
    "sentences": {"has_tech_term": "INTEGER", "tech_terms": "TEXT", "tech_categories": "TEXT"},
    "calls": {"n_tech_sentences": "INTEGER"},
    # NLP-11: permanent identifiers (ecnlp.identifiers)
    "companies": {"gvkey": "TEXT", "cik": "TEXT", "id_source": "TEXT", "id_note": "TEXT"},
}


def _add_missing_columns(con: sqlite3.Connection) -> None:
    for table, cols in _ADDED_COLUMNS.items():
        have = {r[1] for r in con.execute(f"PRAGMA table_info({table})")}
        for col, typ in cols.items():
            if col not in have:
                con.execute(f"ALTER TABLE {table} ADD COLUMN {col} {typ}")
    con.commit()


def upsert(con: sqlite3.Connection, table: str, rows: Sequence[dict], conflict_cols: Iterable[str] | None = None) -> int:
    """INSERT OR REPLACE a list of dicts (columns taken from the table)."""
    if not rows:
        return 0
    cols = [r[1] for r in con.execute(f"PRAGMA table_info({table})")]
    use = [c for c in cols if any(c in r for r in rows)]
    sql = f"INSERT OR REPLACE INTO {table} ({','.join(use)}) VALUES ({','.join('?' * len(use))})"
    con.executemany(sql, [tuple(_py(r.get(c)) for c in use) for r in rows])
    return len(rows)


def update_partial(con: sqlite3.Connection, table: str, key: str, rows: Sequence[dict]) -> None:
    """Update only the given columns of existing rows (insert when missing)."""
    for r in rows:
        cols = [c for c in r if c != key]
        exists = con.execute(f"SELECT 1 FROM {table} WHERE {key}=?", (r[key],)).fetchone()
        if exists:
            if cols:
                con.execute(
                    f"UPDATE {table} SET {', '.join(f'{c}=?' for c in cols)} WHERE {key}=?",
                    [_py(r[c]) for c in cols] + [r[key]],
                )
        else:
            upsert(con, table, [r])


def replace_where(con: sqlite3.Connection, table: str, where: str, params: tuple, rows: Sequence[dict]) -> None:
    con.execute(f"DELETE FROM {table} WHERE {where}", params)
    upsert(con, table, rows)


def read_df(con: sqlite3.Connection, sql: str, params: tuple = ()) -> pd.DataFrame:
    return pd.read_sql_query(sql, con, params=params)


def _py(v):
    """Convert numpy/pandas scalars and NaN to plain Python for sqlite3."""
    if v is None:
        return None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(v, "item"):
        try:
            return v.item()
        except (ValueError, AttributeError):
            pass
    if isinstance(v, (pd.Timestamp,)):
        return v.isoformat()
    return v
