"""NLP-20: simple Level 0-3 classifier for technology passages.

Trains on the NLP-19 labels made with `python -m ecnlp.labeling` (Gemini labels
plus the blind human sheets, rules in docs/labeling_guide.md):

    <data_dir>/labels/passages.csv        passage text and call_id (passage_id = sentence_id)
    <data_dir>/labels/llm_labels.csv      AI labels (the latest under the current guide is used)
    <data_dir>/labels/human_labels_A.xlsx human labels, sheet "Labels"
    <data_dir>/labels/human_labels_B.xlsx

Each passage gets one label: the first source in `label_priority` that has one
(default human_A, human_B, then ai). X (not technology) is left out.

    python -m ecnlp.model_checks levels train

TF-IDF (words and two-word phrases) with logistic regression and with a linear
SVM. The data are split BY CALL: one held-out set of calls (`test_share`) that
no model sees while training, plus grouped k-fold cross-validation on the
remaining calls to pick the model. The report gives accuracy and macro-F1 on the
held-out calls against the most-common-level baseline - for all held-out
passages and for the human-labeled ones only - and the confusion matrix, then
the chosen model is refit on every label and saved to
data/models/level_classifier.joblib. Agreement between labelers (kappa) is
reported by `python -m ecnlp.labeling agree`.

Needs scikit-learn (pip install -e ".[nlp]").
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import evaluation as ev
from .config import Config
from .finbert_check import group_folds

log = logging.getLogger(__name__)

LEVELS = (0, 1, 2, 3)
SOURCES = ("human_A", "human_B", "ai")


def check_cfg(cfg: Config) -> dict[str, Any]:
    c = cfg.nlp.get("level_classifier") or {}
    prio = [x for x in (c.get("label_priority") or SOURCES) if x in SOURCES]
    return {"label_priority": prio, "seed": int(c.get("seed", 20)),
            "test_share": float(c.get("test_share", 0.2)), "cv_folds": int(c.get("cv_folds", 5)),
            "min_df": int(c.get("min_df", 2)), "C": float(c.get("C", 1.0))}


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
    """A single CSV with passage_id (or sentence_id), call_id, passage and level columns."""
    d = pd.read_csv(path, dtype={"level": str, "passage_id": str})
    if "passage_id" not in d and "sentence_id" in d:
        d = d.rename(columns={"sentence_id": "passage_id"})
    d["level"] = d["level"].map(_level)
    d = d[d["level"].notna() & d["passage"].notna()].reset_index(drop=True)
    d["level"] = d["level"].astype(int)
    if "label_source" not in d:
        d["label_source"] = "file"
    return d


def load_nlp19_labels(cfg: Config) -> pd.DataFrame:
    """Join passages.csv with the labels from ecnlp.labeling: one label per passage, X dropped."""
    from . import labeling

    s = labeling.settings(cfg)
    d = cfg.paths.root / "labels"
    passages = labeling.load_passages(cfg)
    found: dict[str, pd.Series] = {}
    for who in ("A", "B"):
        p = d / f"human_labels_{who}.xlsx"
        if p.exists():
            found[f"human_{who}"] = labeling.read_human(p)
    llm = d / "llm_labels.csv"
    if llm.exists():
        lab = pd.read_csv(llm, dtype={"passage_id": str, "level": str})
        _, _, sha = labeling.load_guide(s)
        cur = lab[lab["guide_sha256"] == sha]
        if cur.empty and len(lab):
            log.warning("No AI labels under the current guide text; using the latest AI labels instead")
            cur = lab
        cur = cur.sort_values("labeled_at").drop_duplicates("passage_id", keep="last")
        found["ai"] = cur.set_index("passage_id")["level"].map(labeling._norm_level).dropna()
    if not found:
        raise FileNotFoundError(f"No labels in {d}; run `python -m ecnlp.labeling llm` and/or fill the human sheets")
    level, source = pd.Series(index=passages["passage_id"], dtype=object), pd.Series(index=passages["passage_id"],
                                                                                     dtype=object)
    for src in reversed(check_cfg(cfg)["label_priority"]):      # higher priority overwrites lower
        lab = found.get(src)
        if lab is None:
            continue
        lab = lab[lab.index.isin(level.index)]
        level.loc[lab.index], source.loc[lab.index] = lab.values, src
    out = passages.assign(level=level.values, label_source=source.values)
    n_x = int((out["level"] == "X").sum())
    out = out[out["level"].isin([str(x) for x in LEVELS])].copy()
    out["level"] = out["level"].astype(int)
    log.info("NLP-19 labels: %d passages (%s); %d labeled X left out", len(out),
             out["label_source"].value_counts().to_dict(), n_x)
    return out.reset_index(drop=True)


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
    preds = te[["passage_id", "call_id", "ticker", "label_source", "level", "passage"]].copy()
    for kind in ("majority", *MODELS):
        p = _fit_predict(kind, cfg, tr, te["passage"])
        preds[f"pred_{kind}"] = p
        held[kind] = ev.summarize(te["level"], p, LEVELS, te["call_id"], n_boot=n_boot)
    res: dict[str, Any] = {
        "labeled": int(len(d)), "calls": int(d["call_id"].nunique()),
        "train": {"passages": int(len(tr)), "calls": int(tr["call_id"].nunique())},
        "test": {"passages": int(len(te)), "calls": int(te["call_id"].nunique())},
        "level_counts": d["level"].value_counts().reindex(LEVELS, fill_value=0).to_dict(),
        "label_sources": d["label_source"].value_counts().to_dict(),
        "majority_level": int(tr["level"].value_counts().idxmax()),
        "cv": cv, "best_model": best, "held_out": held,
        "mcnemar_best_vs_majority": ev.mcnemar(te["level"], preds[f"pred_{best}"], preds["pred_majority"]),
    }
    human = te["label_source"].astype(str).str.startswith("human").to_numpy()
    if human.sum() >= 10:      # the human labels are the cleaner yardstick; report them separately
        res["held_out_human"] = {k: ev.summarize(te.loc[human, "level"], preds.loc[human, f"pred_{k}"], LEVELS,
                                                 te.loc[human, "call_id"], n_boot=n_boot)
                                 for k in ("majority", *MODELS)}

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
        f"Labeled passages: {res['labeled']} from {res['calls']} calls. Level counts: {res['level_counts']}. "
        f"Label sources: {res['label_sources']}.",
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
    if "held_out_human" in res:
        lines += ["## Held-out calls, human-labeled passages only", "",
                  "| Model | n | Accuracy [95% CI] | Macro-F1 [95% CI] |", "| --- | --- | --- | --- |",
                  *[ev.fmt_metrics(names[k], v) for k, v in res["held_out_human"].items()], ""]
    lines += [f"Final model ({names[best]}) refit on all labels: `{res['saved_to']}`.", ""]
    (out / "nlp20_level_classifier.md").write_text("\n".join(lines))
    log.info("NLP-20 report: %s", out / "nlp20_level_classifier.md")
