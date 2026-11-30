"""NLP-20: simple Level 0-3 classifier for technology passages (needs NLP-19 labels).

Levels (NLP-19 guide, docs/model_checks.md):
    0 mention only   1 plans to use   2 explains a specific use   3 implemented, with evidence or results

Workflow (python -m ecnlp.model_checks levels ...):

1. `sample`  (NLP-19) draws technology passages - each NLP-13 sentence with one
              sentence of context - at most `max_per_call` per call and at least
              `min_per_category` per technology category, so fintech and crypto
              passages are labeled too. Writes nlp19_level_labels.csv with empty
              `level` and `level_2` (second annotator) columns.
2. (by hand)  fill `level` (0-3); about 100 rows also get `level_2`.
3. `train`    TF-IDF (words and two-word phrases) with logistic regression and
              with a linear SVM. The data are split BY CALL: one held-out set of
              calls (`test_share`) that no model sees while training, plus
              grouped k-fold cross-validation on the remaining calls to pick the
              model. Reports accuracy and macro-F1 on the held-out calls against
              the most-common-level baseline, the confusion matrix, Cohen's kappa
              for the double labels, then refits the chosen model on every label
              and saves it to data/models/level_classifier.joblib.

Needs scikit-learn (pip install -e ".[nlp]").
"""
from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import db, evaluation as ev
from .config import Config
from .exports import build_contexts
from .finbert_check import group_folds
from .sentiment import scoped_call_ids

log = logging.getLogger(__name__)

LEVELS = (0, 1, 2, 3)
LABEL_FILE = "nlp19_level_labels.csv"


def check_cfg(cfg: Config) -> dict[str, Any]:
    c = cfg.nlp.get("level_classifier") or {}
    return {"sample_size": int(c.get("sample_size", 400)), "max_per_call": int(c.get("max_per_call", 3)),
            "min_per_category": int(c.get("min_per_category", 40)), "seed": int(c.get("seed", 20)),
            "test_share": float(c.get("test_share", 0.2)), "cv_folds": int(c.get("cv_folds", 5)),
            "min_df": int(c.get("min_df", 2)), "C": float(c.get("C", 1.0))}


# ---------------------------------------------------------------------------
# NLP-19 sample for labeling
# ---------------------------------------------------------------------------

def draw_label_sample(cfg: Config, con: sqlite3.Connection) -> pd.DataFrame:
    c = check_cfg(cfg)
    window = int((cfg.nlp.get("sentiment") or {}).get("context_window", 1))
    ctx = build_contexts(con, window=window, flag="has_tech_term")
    if ctx.empty:
        raise ValueError("No technology sentences; run `prepare` with the NLP-13 dictionary first")
    ctx = ctx[ctx["call_id"].isin(scoped_call_ids(cfg, con))]
    calls = db.read_df(con, "SELECT call_id, ticker, call_date_et FROM calls")
    ctx = ctx.merge(calls, on="call_id", how="left")
    rng = np.random.default_rng(c["seed"])
    ctx = ctx.iloc[rng.permutation(len(ctx))]
    ctx = ctx[ctx.groupby("call_id").cumcount() < c["max_per_call"]].reset_index(drop=True)
    cats = ctx["tech_categories"].fillna("").str.split("|")
    chosen: list[int] = []
    for cat in sorted({x for cs in cats for x in cs if x}):    # rare categories first get their minimum
        pool = [i for i in ctx.index[cats.map(lambda cs: cat in cs)] if i not in set(chosen)]
        have = sum(cat in cats[i] for i in chosen)
        chosen += pool[:max(0, c["min_per_category"] - have)]
    rest = [i for i in ctx.index if i not in set(chosen)]
    chosen += rest[:max(0, c["sample_size"] - len(chosen))]
    out = ctx.loc[chosen].iloc[rng.permutation(len(chosen))].reset_index(drop=True)
    out = out.rename(columns={"context_text": "passage"})
    for col in ("level", "level_2", "note"):
        out[col] = ""
    return out[["sentence_id", "call_id", "ticker", "call_date_et", "section", "speaker_type", "tech_categories",
                "sentence", "passage", "level", "level_2", "note"]]


def write_label_sample(cfg: Config, con: sqlite3.Connection, out_dir: Path | None = None) -> Path:
    path = (out_dir or cfg.paths.root / "checks") / LABEL_FILE
    if path.exists():
        raise FileExistsError(f"{path} exists; delete or rename it first so hand labels are not overwritten")
    sample = draw_label_sample(cfg, con)
    path.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(path, index=False)
    log.info("Wrote %d passages to %s", len(sample), path)
    return path


# ---------------------------------------------------------------------------
# NLP-20 classifier
# ---------------------------------------------------------------------------

def _level(v: Any) -> float:
    try:
        x = float(str(v).strip())
    except ValueError:
        return np.nan
    return x if x in LEVELS else np.nan


def load_levels(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path, dtype={"level": str, "level_2": str})
    d["level"] = d["level"].map(_level)
    if "level_2" in d:
        d["level_2"] = d["level_2"].map(_level)
    d = d[d["level"].notna() & d["passage"].notna()].reset_index(drop=True)
    d["level"] = d["level"].astype(int)
    return d


def make_model(kind: str, cfg: Config):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.svm import LinearSVC

    c = check_cfg(cfg)
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=c["min_df"], sublinear_tf=True, lowercase=True)
    if kind == "logreg":
        clf = LogisticRegression(C=c["C"], class_weight="balanced", max_iter=2000)
    elif kind == "svm":
        clf = LinearSVC(C=c["C"], class_weight="balanced")
    else:
        raise ValueError(f"unknown model {kind!r}")
    return make_pipeline(tfidf, clf)


MODELS = ("logreg", "svm")


def _split_by_call(d: pd.DataFrame, test_share: float, seed: int) -> np.ndarray:
    """Boolean test mask: one fold of round(1/test_share) grouped folds."""
    k = max(2, int(round(1 / test_share)))
    return group_folds(d["call_id"], k, seed) == 0


def train_and_evaluate(cfg: Config, labels: pd.DataFrame, out_dir: Path | None = None,
                       models_dir: Path | None = None, n_boot: int = 1000) -> dict[str, Any]:
    c = check_cfg(cfg)
    d = labels.reset_index(drop=True)
    if d["call_id"].nunique() < 4 or len(d) < 20:
        raise ValueError(f"Only {len(d)} labeled passages from {d['call_id'].nunique()} calls; need more labels")
    test = _split_by_call(d, c["test_share"], c["seed"])
    tr, te = d[~test].reset_index(drop=True), d[test].reset_index(drop=True)
    assert not set(tr["call_id"]) & set(te["call_id"]), "a call is in both train and test"

    # model choice: grouped CV on the training calls only
    folds = group_folds(tr["call_id"], c["cv_folds"], c["seed"])
    cv: dict[str, dict[str, Any]] = {}
    for kind in ("majority", *MODELS):
        accs, f1s = [], []
        for f in np.unique(folds):
            a, b = tr[folds != f], tr[folds == f]
            pred = _fit_predict(kind, cfg, a, b["passage"])
            accs.append(ev.accuracy(b["level"], pred))
            f1s.append(ev.macro_f1(b["level"], pred, LEVELS))
        cv[kind] = {"accuracy_mean": float(np.mean(accs)), "accuracy_sd": float(np.std(accs)),
                    "macro_f1_mean": float(np.mean(f1s)), "macro_f1_sd": float(np.std(f1s))}
    best = max(MODELS, key=lambda k: cv[k]["macro_f1_mean"])

    held: dict[str, dict[str, Any]] = {}
    preds = te[["sentence_id", "call_id", "ticker", "level", "passage"]].copy()
    for kind in ("majority", *MODELS):
        p = _fit_predict(kind, cfg, tr, te["passage"])
        preds[f"pred_{kind}"] = p
        held[kind] = ev.summarize(te["level"], p, LEVELS, te["call_id"], n_boot=n_boot)
    res: dict[str, Any] = {
        "labeled": int(len(d)), "calls": int(d["call_id"].nunique()),
        "train": {"passages": int(len(tr)), "calls": int(tr["call_id"].nunique())},
        "test": {"passages": int(len(te)), "calls": int(te["call_id"].nunique())},
        "level_counts": d["level"].value_counts().reindex(LEVELS, fill_value=0).to_dict(),
        "majority_level": int(tr["level"].value_counts().idxmax()),
        "cv": cv, "best_model": best, "held_out": held,
        "mcnemar_best_vs_majority": ev.mcnemar(te["level"], preds[f"pred_{best}"], preds["pred_majority"]),
    }
    if "level_2" in d and d["level_2"].notna().any():
        both = d[d["level_2"].notna()]
        res["double_labeled"] = int(len(both))
        res["cohen_kappa"] = ev.cohen_kappa(both["level"], both["level_2"].astype(int), LEVELS)

    final = make_model(best, cfg).fit(d["passage"], d["level"])
    mdir = models_dir or cfg.paths.models
    mdir.mkdir(parents=True, exist_ok=True)
    import joblib

    joblib.dump({"model": final, "kind": best, "levels": LEVELS, "trained_on": int(len(d)),
                 "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "settings": c}, mdir / "level_classifier.joblib")
    res["saved_to"] = str(mdir / "level_classifier.joblib")
    _write_report(res, preds, out_dir or cfg.paths.processed / "evaluation")
    return res


def _fit_predict(kind: str, cfg: Config, train: pd.DataFrame, texts: pd.Series) -> list[int]:
    if kind == "majority":
        return [int(train["level"].value_counts().idxmax())] * len(texts)
    if train["level"].nunique() < 2:          # a fold with one class: nothing to learn
        return [int(train["level"].iloc[0])] * len(texts)
    return [int(x) for x in make_model(kind, cfg).fit(train["passage"], train["level"]).predict(texts)]


def _write_report(res: dict[str, Any], preds: pd.DataFrame, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    preds.to_csv(out / "nlp20_heldout_predictions.csv", index=False)
    ev.write_json(res, out / "nlp20_level_classifier.json")
    best = res["best_model"]
    names = {"majority": f"Most common level ({res['majority_level']})", "logreg": "TF-IDF + logistic regression",
             "svm": "TF-IDF + linear SVM"}
    cv_rows = [f"| {names[k]} | {v['accuracy_mean']:.3f} ± {v['accuracy_sd']:.3f} | "
               f"{v['macro_f1_mean']:.3f} ± {v['macro_f1_sd']:.3f} |" for k, v in res["cv"].items()]
    lines = [
        "# NLP-20 Level 0-3 classifier", "",
        f"Labeled passages: {res['labeled']} from {res['calls']} calls. Level counts: {res['level_counts']}.",
        f"Split by call: train {res['train']['passages']} passages / {res['train']['calls']} calls, held-out test "
        f"{res['test']['passages']} passages / {res['test']['calls']} calls (no call in both).", "",
        "## Held-out calls", "",
        "| Model | n | Accuracy [95% CI] | Macro-F1 [95% CI] |", "| --- | --- | --- | --- |",
        *[ev.fmt_metrics(names[k] + (" (chosen)" if k == best else ""), s) for k, s in res["held_out"].items()], "",
        "CIs resample whole held-out calls. Macro-F1 averages the levels present in the test set.",
        f"McNemar, chosen model vs baseline: p = {res['mcnemar_best_vs_majority']['p_value']:.3f}.", "",
        f"## Confusion matrix, {names[best]} (rows = hand level, columns = predicted)", "",
        ev.md_table(res["held_out"][best]["confusion"]), "",
        "## Model choice: grouped cross-validation on the training calls", "",
        "| Model | Accuracy (mean ± sd) | Macro-F1 (mean ± sd) |", "| --- | --- | --- |", *cv_rows, "",
    ]
    if "cohen_kappa" in res:
        lines += [f"Cohen's kappa between annotators: {res['cohen_kappa']:.3f} on {res['double_labeled']} passages.", ""]
    lines += [f"Final model ({names[best]}) refit on all labels: `{res['saved_to']}`.", ""]
    (out / "nlp20_level_classifier.md").write_text("\n".join(lines))
    log.info("NLP-20 report: %s", out / "nlp20_level_classifier.md")
