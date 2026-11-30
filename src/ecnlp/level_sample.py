"""NLP-19 Level labeling: draw technology passages to hand-label, and compare labelers.

A passage is one executive sentence with a technology-dictionary hit plus the
sentence before and after it in the same speaker turn (the guide's unit,
docs/labeling/level-labeling-guide.md). The draw is stratified by each
passage's rarest category, so crypto, fintech and agents are not swamped by
general AI talk; `sample_weight` undoes that for population estimates.
"""
from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd

# Rarest first: a sentence tagged ai_general|crypto_blockchain is stratified as crypto.
STRATUM_ORDER = ["crypto_blockchain", "fintech_other", "ai_agents", "genai_llm", "ai_general"]
LEVELS = [0, 1, 2, 3]


def stratum(categories: str) -> str:
    cats = set(str(categories or "").split("|"))
    for c in STRATUM_ORDER:
        if c in cats:
            return c
    return "other"


def build_passages(sentences: pd.DataFrame) -> pd.DataFrame:
    """Executive, non-boilerplate technology sentences with +/-1 sentence of context.

    `sentences` needs sentence_id, call_id, segment_id, sent_idx, speaker_type,
    text, is_boilerplate, has_tech_term, tech_categories, tech_terms (plus any
    metadata columns, which are kept). Context comes from the same segment only.
    """
    s = sentences.sort_values(["segment_id", "sent_idx"]).reset_index(drop=True)
    same_before = s["segment_id"].eq(s["segment_id"].shift(1))
    same_after = s["segment_id"].eq(s["segment_id"].shift(-1))
    s["context_before"] = s["text"].shift(1).where(same_before, "")
    s["context_after"] = s["text"].shift(-1).where(same_after, "")
    keep = (s["has_tech_term"] == 1) & (s["is_boilerplate"] == 0) & (s["speaker_type"] == "executive")
    p = s[keep].rename(columns={"text": "sentence"}).copy()
    p["stratum"] = p["tech_categories"].map(stratum)
    return p.reset_index(drop=True)


def draw_sample(passages: pd.DataFrame, per_stratum: int = 100, seed: int = 19,
                max_ticker_share: float = 0.15) -> pd.DataFrame:
    """Up to `per_stratum` passages per stratum, in shuffled order with passage_id L001...

    Rules: one passage per speaker turn (no overlapping context), no repeated
    sentence text (companies reuse lines every quarter), and no ticker above
    `max_ticker_share` of a stratum, so V and MA cannot fill the crypto stratum.
    """
    rng = np.random.default_rng(seed)
    cap = max(1, int(np.ceil(per_stratum * max_ticker_share)))
    used_segments: set[str] = set()
    used_text: set[str] = set()
    picked = []
    for st in STRATUM_ORDER:
        pool = passages[passages["stratum"] == st]
        if pool.empty:
            continue
        pool = pool.iloc[rng.permutation(len(pool))]
        per_ticker: dict[str, int] = {}
        rows = []
        for r in pool.itertuples(index=False):
            key = " ".join(str(r.sentence).lower().split())
            if r.segment_id in used_segments or key in used_text or per_ticker.get(r.ticker, 0) >= cap:
                continue
            rows.append(r)
            used_segments.add(r.segment_id)
            used_text.add(key)
            per_ticker[r.ticker] = per_ticker.get(r.ticker, 0) + 1
            if len(rows) == per_stratum:
                break
        got = pd.DataFrame(rows, columns=pool.columns)
        got["sample_weight"] = len(pool) / len(got) if len(got) else np.nan
        picked.append(got)
    out = pd.concat(picked, ignore_index=True)
    out = out.iloc[rng.permutation(len(out))].reset_index(drop=True)
    out.insert(0, "passage_id", [f"L{i:03d}" for i in range(1, len(out) + 1)])
    return out


def load_passages(con: sqlite3.Connection) -> pd.DataFrame:
    """All candidate passages from the database (status ok calls only)."""
    seg = pd.read_sql(
        "SELECT DISTINCT s.segment_id FROM sentences s JOIN calls c USING(call_id) "
        "WHERE c.status='ok' AND s.has_tech_term=1 AND s.is_boilerplate=0 AND s.speaker_type='executive'", con)
    con.execute("CREATE TEMP TABLE _lab_seg (segment_id TEXT PRIMARY KEY)")
    con.executemany("INSERT INTO _lab_seg VALUES (?)", seg.itertuples(index=False))
    s = pd.read_sql(
        "SELECT s.sentence_id, s.call_id, s.segment_id, s.sent_idx, s.section, s.speaker_type, s.text, "
        "s.is_boilerplate, s.has_tech_term, s.tech_categories, s.tech_terms, c.ticker, c.call_date_et "
        "FROM sentences s JOIN _lab_seg USING(segment_id) JOIN calls c USING(call_id)", con)
    con.execute("DROP TABLE _lab_seg")
    return build_passages(s)


def _norm_labels(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["is_tech"] = pd.to_numeric(d.get("is_tech"), errors="coerce")
    d["level"] = pd.to_numeric(d.get("level"), errors="coerce")
    return d


def compare(a: pd.DataFrame, b: pd.DataFrame, names: tuple[str, str] = ("a", "b")) -> dict:
    """Agreement between two label sets joined on passage_id.

    Level agreement uses passages both labelers marked is_tech = 1 with a level.
    Returns counts, percent agreement, within-one agreement, quadratic-weighted
    and unweighted Cohen's kappa, the confusion matrix and the disagreements.
    """
    from sklearn.metrics import cohen_kappa_score

    x, y = names if names[0] != names[1] else (f"{names[0]}_1", f"{names[1]}_2")
    m =_norm_labels(a).merge(_norm_labels(b), on="passage_id", suffixes=(f"_{x}", f"_{y}"))
    both_tech = m[(m[f"is_tech_{x}"] == 1) & (m[f"is_tech_{y}"] == 1)
                  & m[f"level_{x}"].notna() & m[f"level_{y}"].notna()]
    la, lb = both_tech[f"level_{x}"].astype(int), both_tech[f"level_{y}"].astype(int)
    n = len(both_tech)
    res = {
        "n_joined": len(m),
        "n_is_tech_disagree": int((m[f"is_tech_{x}"] != m[f"is_tech_{y}"]).sum()),
        "n_level_compared": n,
        "pct_agree": float((la == lb).mean()) if n else np.nan,
        "pct_within_one": float(((la - lb).abs() <= 1).mean()) if n else np.nan,
        "kappa_quadratic": float(cohen_kappa_score(la, lb, labels=LEVELS, weights="quadratic")) if n > 1 else np.nan,
        "kappa_unweighted": float(cohen_kappa_score(la, lb, labels=LEVELS)) if n > 1 else np.nan,
        "confusion": pd.crosstab(la.rename(x), lb.rename(y)).reindex(index=LEVELS, columns=LEVELS, fill_value=0),
        "disagreements": both_tech[la != lb],
    }
    return res
