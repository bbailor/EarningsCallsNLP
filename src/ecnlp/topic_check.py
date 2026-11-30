"""NLP-18: check whether BERTopic groups technology talk into meaningful topics.

Workflow (python -m ecnlp.model_checks topics ...):

1. `fit`     (optional, recommended) fits a second, technology-only BERTopic
              model on the `tech_contexts` corpus - every NLP-13 technology or
              fintech sentence with one sentence of context - using the settings
              in nlp.topic_check.tech_model. The whole-call model (nlp.topics,
              56 topics on 2026-11-18) puts most technology talk in a few broad
              topics; a model fit only on technology passages can separate
              e.g. AI in customer service from AI chips or payments. It is
              stored under corpus='tech_contexts' and does not touch the
              call-level topic variables.
2. `sample`   lists the technology topics of a corpus (every topic for the
              context corpora; for `sentences`, topics where at least
              min_tech_share of the sentences carry a technology term) with an
              automatic label and top words, and draws 20 passages per topic.
              Writes two CSVs:
                nlp18_<corpus>_topic_labels.csv  - one row per topic; edit `label`
                nlp18_<corpus>_topic_sample.csv  - fill `fits_topic` (1/0) and
                                                   `is_tech` (1/0) per passage
3. `score`    per topic: share of passages that fit the label and that are real
              technology talk; topics below min_fit are flagged "mixed" with a
              suggestion for which setting to change. Also reports topic
              diversity (share of unique words across the topics' top words).
"""
from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import db, evaluation as ev
from .config import Config
from .exports import build_contexts
from .sentiment import scoped_call_ids
from .topics import fit_topics, load_corpus

log = logging.getLogger(__name__)

TECH_CORPUS = "tech_contexts"
DEFAULT_TECH_MODEL = {"corpus": TECH_CORPUS, "min_docs": 200, "min_topic_size": 40, "nr_topics": None,
                      "umap_n_neighbors": 15, "reduce_outliers": True, "top_n_words": 10, "min_df": 3,
                      "fit_sample": None, "seed": 42,
                      # words every technology passage shares; they would top every topic
                      "extra_stop_words": ["ai", "technology", "technologies"]}


def check_cfg(cfg: Config) -> dict[str, Any]:
    c = cfg.nlp.get("topic_check") or {}
    base = cfg.nlp.get("topics") or {}
    tech = {**DEFAULT_TECH_MODEL, "embedding_model": base.get("embedding_model",
                                                             "sentence-transformers/all-MiniLM-L6-v2"),
            **(c.get("tech_model") or {}), "corpus": TECH_CORPUS}
    return {"per_topic": int(c.get("per_topic", 20)), "min_tech_share": float(c.get("min_tech_share", 0.25)),
            "min_fit": float(c.get("min_fit", 0.70)), "seed": int(c.get("seed", 18)), "tech_model": tech}


def fit_tech_topics(cfg: Config, con: sqlite3.Connection, fitter=None) -> dict[str, Any]:
    return fit_topics(cfg, con, fitter, tcfg=check_cfg(cfg)["tech_model"])


def auto_label(top_words: str | None, n: int = 3) -> str:
    """'ai|customer service|agents|...' -> 'ai / customer service / agents'."""
    words = [w for w in str(top_words or "").split("|") if w]
    # skip a word already inside a kept phrase; a phrase replaces the words it contains
    kept: list[str] = []
    for w in words:
        parts = w.split()
        if any(set(parts) <= set(k.split()) for k in kept):
            continue
        kept = [k for k in kept if not set(k.split()) <= set(parts)] + [w]
        if len(kept) == n:
            break
    return " / ".join(kept)


def _corpus_docs(cfg: Config, con: sqlite3.Connection, corpus: str) -> pd.DataFrame:
    tcfg = check_cfg(cfg)["tech_model"] if corpus == TECH_CORPUS else (cfg.nlp.get("topics") or {})
    return load_corpus(cfg, con, corpus, tcfg)


def topic_table(cfg: Config, con: sqlite3.Connection, corpus: str) -> pd.DataFrame:
    """One row per topic: size, top words, automatic label, technology share and categories."""
    c = check_cfg(cfg)
    t = db.read_df(con, "SELECT topic_id, name, n_docs, top_words FROM topics WHERE corpus=? ORDER BY topic_id",
                   (corpus,))
    if t.empty:
        raise ValueError(f"No topics stored for corpus {corpus!r}; fit it first")
    a = db.read_df(con, "SELECT a.unit_id, a.topic_id, s.has_tech_term, s.tech_categories FROM topic_assignments a "
                        "LEFT JOIN sentences s ON s.sentence_id = a.unit_id WHERE a.corpus=?", (corpus,))
    a = a[a["unit_id"].isin(set(_corpus_docs(cfg, con, corpus)["unit_id"]))] if len(a) else a
    a["has_tech_term"] = (a["has_tech_term"] == 1).astype(int)
    share = a.groupby("topic_id")["has_tech_term"].mean().rename("tech_share")
    cats = (a.assign(cat=a["tech_categories"].fillna("").str.split("|")).explode("cat")
            .query("cat != ''").groupby("topic_id")["cat"]
            .agg(lambda x: "|".join(f"{k}:{v}" for k, v in x.value_counts().head(3).items())).rename("top_categories"))
    t = t.merge(share, on="topic_id", how="left").merge(cats, on="topic_id", how="left")
    t["auto_label"] = t["top_words"].map(auto_label)
    t["is_tech_topic"] = (t["topic_id"] >= 0) & ((corpus != "sentences") | (t["tech_share"] >= c["min_tech_share"]))
    return t


def topic_diversity(top_words: pd.Series, n: int = 10) -> float:
    """Unique words / all words over the topics' top-n lists (1 = no overlap)."""
    lists = [str(w).split("|")[:n] for w in top_words if isinstance(w, str) and w]
    total = sum(len(x) for x in lists)
    return len({w for x in lists for w in x}) / total if total else float("nan")


def _unit_texts(cfg: Config, con: sqlite3.Connection, corpus: str) -> pd.DataFrame:
    if corpus == "sentences":
        d = db.read_df(con, "SELECT sentence_id AS unit_id, text AS passage, tech_terms FROM sentences")
    else:
        ctx = build_contexts(con, window=int((cfg.nlp.get("sentiment") or {}).get("context_window", 1)),
                             flag="has_ai_term" if corpus == "ai_contexts" else "has_tech_term")
        d = pd.DataFrame({"unit_id": ctx.get("sentence_id", []), "passage": ctx.get("context_text", [])})
        terms = db.read_df(con, "SELECT sentence_id AS unit_id, tech_terms FROM sentences")
        d = d.merge(terms, on="unit_id", how="left")
    return d


def draw_sample(cfg: Config, con: sqlite3.Connection, corpus: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    c = check_cfg(cfg)
    table = topic_table(cfg, con, corpus)
    tech = table[table["is_tech_topic"]]
    if tech.empty:
        raise ValueError(f"No technology topics in {corpus!r} (min_tech_share={c['min_tech_share']})")
    a = db.read_df(con, "SELECT a.unit_id, a.call_id, a.topic_id, k.ticker, k.call_date_et FROM topic_assignments a "
                        "JOIN calls k ON k.call_id = a.call_id WHERE a.corpus=?", (corpus,))
    a = a[a["topic_id"].isin(tech["topic_id"]) & a["call_id"].isin(scoped_call_ids(cfg, con))]
    a = a.merge(_unit_texts(cfg, con, corpus), on="unit_id", how="left")
    rng = np.random.default_rng(c["seed"])
    parts = []
    for tid, g in a.groupby("topic_id"):
        parts.append(g.iloc[rng.permutation(len(g))[:c["per_topic"]]])
    sample = pd.concat(parts, ignore_index=True).merge(
        tech[["topic_id", "auto_label", "top_words"]], on="topic_id", how="left")
    sample.insert(0, "corpus", corpus)
    sample["fits_topic"] = ""
    sample["is_tech"] = ""
    sample["note"] = ""
    sample = sample[["corpus", "topic_id", "auto_label", "top_words", "unit_id", "call_id", "ticker", "call_date_et",
                     "tech_terms", "passage", "fits_topic", "is_tech", "note"]]
    labels = tech[["topic_id", "n_docs", "tech_share", "top_categories", "top_words", "auto_label"]].copy()
    labels["label"] = labels["auto_label"]       # edit to a readable name, e.g. "AI in customer service"
    labels["note"] = ""
    return labels, sample


def write_sample(cfg: Config, con: sqlite3.Connection, corpus: str, out_dir: Path | None = None) -> dict[str, Path]:
    out = out_dir or cfg.paths.root / "checks"
    paths = {"labels": out / f"nlp18_{corpus}_topic_labels.csv", "sample": out / f"nlp18_{corpus}_topic_sample.csv"}
    for p in paths.values():
        if p.exists():
            raise FileExistsError(f"{p} exists; delete or rename it first so hand checks are not overwritten")
    labels, sample = draw_sample(cfg, con, corpus)
    out.mkdir(parents=True, exist_ok=True)
    labels.to_csv(paths["labels"], index=False)
    sample.to_csv(paths["sample"], index=False)
    log.info("Wrote %d technology topics and %d passages for %s", len(labels), len(sample), corpus)
    return paths


def _flag(v: Any) -> float:
    s = str(v).strip().lower()
    return 1.0 if s in ("1", "y", "yes", "true") else 0.0 if s in ("0", "n", "no", "false") else np.nan


def score_sample(cfg: Config, corpus: str, in_dir: Path | None = None, out_dir: Path | None = None) -> dict[str, Any]:
    c = check_cfg(cfg)
    d_in = in_dir or cfg.paths.root / "checks"
    labels = pd.read_csv(d_in / f"nlp18_{corpus}_topic_labels.csv")
    s = pd.read_csv(d_in / f"nlp18_{corpus}_topic_sample.csv", dtype={"fits_topic": str, "is_tech": str})
    s["fits"], s["tech"] = s["fits_topic"].map(_flag), s["is_tech"].map(_flag)
    s = s[s["fits"].notna()]
    if s.empty:
        raise ValueError("No passages with fits_topic filled in (1 or 0)")
    per = s.groupby("topic_id").agg(checked=("fits", "size"), fit_rate=("fits", "mean"), tech_rate=("tech", "mean"))
    t = labels.merge(per, on="topic_id", how="left")
    t["verdict"] = np.select([t["checked"].isna(), t["fit_rate"] >= c["min_fit"]], ["not checked", "ok"], "mixed")
    t["readable_label"] = t["label"].astype(str).str.strip().ne("") & t["label"].astype(str).ne(t["auto_label"])
    res = {"corpus": corpus, "topics": int(len(t)), "checked_topics": int(t["checked"].notna().sum()),
           "passages_checked": int(len(s)), "fit_rate": float(s["fits"].mean()),
           "tech_rate": float(s["tech"].mean()) if s["tech"].notna().any() else None,
           "mixed_topics": t.loc[t["verdict"] == "mixed", "topic_id"].tolist(),
           "topics_without_readable_label": t.loc[~t["readable_label"], "topic_id"].tolist(),
           "topic_diversity": topic_diversity(t["top_words"]), "min_fit": c["min_fit"], "table": t}
    _write_report(res, out_dir or cfg.paths.processed / "evaluation")
    return res


def _write_report(res: dict[str, Any], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    t = res["table"]
    corpus = res["corpus"]
    t.to_csv(out / f"nlp18_{corpus}_topic_check.csv", index=False)
    ev.write_json({k: v for k, v in res.items() if k != "table"}, out / f"nlp18_{corpus}_topic_check.json")
    show = t[["topic_id", "label", "n_docs", "checked", "fit_rate", "tech_rate", "verdict", "top_words"]].copy()
    show["top_words"] = show["top_words"].astype(str).str.split("|").str[:8].str.join(", ")
    for col in ("fit_rate", "tech_rate"):
        show[col] = show[col].map(lambda v: "" if pd.isna(v) else f"{v:.0%}")
    lines = [f"# NLP-18 BERTopic check (corpus: {corpus})", "",
             f"Technology topics: {res['topics']}; checked by hand: {res['checked_topics']} "
             f"({res['passages_checked']} passages).",
             f"Passages that fit their topic label: {res['fit_rate']:.1%}"
             + (f"; real technology talk: {res['tech_rate']:.1%}." if res["tech_rate"] is not None else "."),
             f"Topic diversity (unique share of top-10 words): {res['topic_diversity']:.2f}.", "",
             ev.md_table(show.set_index("topic_id")), "",
             f"A topic is **ok** when at least {res['min_fit']:.0%} of its checked passages fit its label, "
             "otherwise **mixed**.", ""]
    if res["mixed_topics"]:
        lines += ["## Mixed topics: what to change", "",
                  f"Topics {res['mixed_topics']} mix themes. In `nlp.topic_check.tech_model` (or `nlp.topics` for the "
                  "sentences model): lower `min_topic_size` to split broad clusters; if passages fit but the label "
                  "is vague, add the shared filler words to `extra_stop_words`; if many small topics say the same "
                  "thing, set `nr_topics` to merge them. Refit, re-sample and re-check.", ""]
    if res["topics_without_readable_label"]:
        lines += [f"Topics still on their automatic label: {res['topics_without_readable_label']} "
                  f"(edit `label` in nlp18_{corpus}_topic_labels.csv).", ""]
    (out / f"nlp18_{corpus}_topic_check.md").write_text("\n".join(lines))
    log.info("NLP-18 report: %s", out / f"nlp18_{corpus}_topic_check.md")
