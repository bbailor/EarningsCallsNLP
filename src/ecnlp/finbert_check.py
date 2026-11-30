"""NLP-17: check FinBERT against hand-labeled earnings-call sentences.

Workflow (python -m ecnlp.model_checks finbert ...):

1. `sample`   draws 100-200 sentences that FinBERT already scored (half with a
               technology term, half without) and writes a CSV with an empty
               `label` column. FinBERT's prediction is NOT in the file, so the
               labeler is blind to it.
2. (by hand)  fill `label` with positive / negative / neutral, following
               docs/model_checks.md. Optional: a second person fills `label_2`
               on some rows for Cohen's kappa.
3. `score`    compares the labels with FinBERT: accuracy, macro-F1 (with a
               call-level bootstrap CI), confusion matrix, per-class table, and
               the keep-or-fine-tune decision from `nlp.finbert_check`.
4. `finetune` (only if the decision says so) estimates whether fine-tuning
               helps with grouped cross-validation by call - each fold trains on
               the other calls' labels and predicts its own - then trains a
               final model on every label and saves it under data/models/.

The labeled file is the test set. A model fine-tuned on all of it can no longer
be evaluated on it, which is why the comparison uses cross-validation.
"""
from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

from . import db, evaluation as ev
from .config import Config
from .sentiment import LABELS, scoped_call_ids

log = logging.getLogger(__name__)

SAMPLE_FILE = "nlp17_finbert_sample.csv"
_ALIASES = {"pos": "positive", "+": "positive", "1": "positive", "positive": "positive",
            "neg": "negative", "-": "negative", "-1": "negative", "negative": "negative",
            "neu": "neutral", "0": "neutral", "neutral": "neutral"}

# texts, labels -> function texts -> predicted labels
Trainer = Callable[[list[str], list[str]], Callable[[list[str]], list[str]]]


def check_cfg(cfg: Config) -> dict[str, Any]:
    c = cfg.nlp.get("finbert_check") or {}
    return {"sample_size": int(c.get("sample_size", 150)), "tech_share": float(c.get("tech_share", 0.5)),
            "max_per_call": int(c.get("max_per_call", 3)), "seed": int(c.get("seed", 17)),
            "min_macro_f1": float(c.get("min_macro_f1", 0.70)), "cv_folds": int(c.get("cv_folds", 5)),
            "finetune": c.get("finetune") or {}}


def sentiment_model(cfg: Config) -> str:
    return (cfg.nlp.get("sentiment") or {}).get("model", "ProsusAI/finbert")


def draw_sample(cfg: Config, con: sqlite3.Connection) -> pd.DataFrame:
    """Random FinBERT-scored sentences, stratified by technology term, capped per call."""
    c = check_cfg(cfg)
    s = db.read_df(con, "SELECT x.sentence_id, x.call_id, k.ticker, k.call_date_et, x.section, x.speaker_type, "
                        "COALESCE(x.has_tech_term, x.has_ai_term, 0) AS has_tech_term, x.text "
                        "FROM sentiment s JOIN sentences x ON x.sentence_id = s.unit_id "
                        "JOIN calls k ON k.call_id = x.call_id "
                        "WHERE s.unit_type='sentence' AND s.model=?", (sentiment_model(cfg),))
    s = s[s["call_id"].isin(scoped_call_ids(cfg, con))]
    if s.empty:
        raise ValueError("No FinBERT-scored sentences; run `python -m ecnlp.pipeline sentiment` first")
    rng = np.random.default_rng(c["seed"])
    # shuffle, then keep at most max_per_call per call so a few long calls do not dominate
    s = s.iloc[rng.permutation(len(s))]
    s = s[s.groupby("call_id").cumcount() < c["max_per_call"]]
    n_tech = int(round(c["sample_size"] * c["tech_share"]))
    tech, other = s[s["has_tech_term"] == 1], s[s["has_tech_term"] != 1]
    n_tech = min(n_tech, len(tech))
    pick = pd.concat([tech.head(n_tech), other.head(c["sample_size"] - n_tech)])
    pick = pick.iloc[rng.permutation(len(pick))].reset_index(drop=True)
    pick["stratum"] = np.where(pick["has_tech_term"] == 1, "tech", "other")
    pick["label"] = ""
    pick["label_2"] = ""
    pick["note"] = ""
    return pick[["sentence_id", "call_id", "ticker", "call_date_et", "section", "speaker_type", "stratum",
                 "text", "label", "label_2", "note"]]


def write_sample(cfg: Config, con: sqlite3.Connection, out_dir: Path | None = None) -> Path:
    path = (out_dir or cfg.paths.root / "checks") / SAMPLE_FILE
    if path.exists():
        raise FileExistsError(f"{path} exists; delete or rename it first so hand labels are not overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    sample = draw_sample(cfg, con)
    sample.to_csv(path, index=False)
    log.info("Wrote %d sentences to %s (%s)", len(sample), path, sample["stratum"].value_counts().to_dict())
    return path


def norm_label(v: Any) -> str | None:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    return _ALIASES.get(str(v).strip().lower())


def load_labels(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path, dtype={"label": str, "label_2": str})
    d["label"] = d["label"].map(norm_label)
    if "label_2" in d:
        d["label_2"] = d["label_2"].map(norm_label)
    bad = d["label"].isna().sum()
    if bad:
        log.info("%d rows without a valid label (blank or not positive/negative/neutral) are skipped", bad)
    return d[d["label"].notna()].reset_index(drop=True)


def finbert_predictions(cfg: Config, con: sqlite3.Connection, ids: Sequence[str]) -> pd.DataFrame:
    p = db.read_df(con, "SELECT unit_id AS sentence_id, label AS finbert, score AS finbert_score FROM sentiment "
                        "WHERE unit_type='sentence' AND model=?", (sentiment_model(cfg),))
    return p[p["sentence_id"].isin(set(ids))]


def evaluate(cfg: Config, con: sqlite3.Connection, path: Path | None = None,
             out_dir: Path | None = None, n_boot: int = 1000) -> dict[str, Any]:
    c = check_cfg(cfg)
    path = path or cfg.paths.root / "checks" / SAMPLE_FILE
    d = load_labels(path)
    if d.empty:
        raise ValueError(f"No labeled rows in {path}; fill the `label` column first")
    d = d.merge(finbert_predictions(cfg, con, d["sentence_id"]), on="sentence_id", how="left")
    missing = int(d["finbert"].isna().sum())
    d = d[d["finbert"].notna()]

    res: dict[str, Any] = {"model": sentiment_model(cfg), "labeled": int(len(d) + missing),
                           "missing_prediction": missing,
                           "label_counts": d["label"].value_counts().reindex(LABELS, fill_value=0).to_dict(),
                           "overall": ev.summarize(d["label"], d["finbert"], LABELS, d["call_id"], n_boot=n_boot)}
    # baseline: always predict the most common hand label (FinBERT should beat it)
    major = d["label"].value_counts().idxmax()
    res["majority_baseline"] = ev.summarize(d["label"], [major] * len(d), LABELS, n_boot=0)
    res["majority_baseline"]["label"] = major
    res["by_stratum"] = {k: ev.summarize(g["label"], g["finbert"], LABELS, g["call_id"], n_boot=n_boot)
                         for k, g in d.groupby("stratum")} if "stratum" in d else {}
    if "label_2" in d and d["label_2"].notna().any():
        both = d[d["label_2"].notna()]
        res["double_labeled"] = int(len(both))
        res["cohen_kappa"] = ev.cohen_kappa(both["label"], both["label_2"], LABELS)

    f1 = res["overall"]["macro_f1"]
    res["threshold_macro_f1"] = c["min_macro_f1"]
    res["decision"] = "keep" if f1 >= c["min_macro_f1"] else "fine-tune"
    res["errors"] = d.loc[d["label"] != d["finbert"],
                          ["sentence_id", "ticker", "stratum", "label", "finbert", "finbert_score", "text"]]
    _write_report(cfg, res, out_dir or cfg.paths.processed / "evaluation")
    return res


def _write_report(cfg: Config, res: dict[str, Any], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    o = res["overall"]
    o["confusion"].to_csv(out / "nlp17_confusion.csv")
    res["errors"].to_csv(out / "nlp17_errors.csv", index=False)
    ev.write_json({k: v for k, v in res.items() if k != "errors"}, out / "nlp17_finbert_eval.json")
    lines = [
        f"# NLP-17 FinBERT check ({res['model']})", "",
        f"Hand-labeled sentences: {res['labeled']} (without a FinBERT score: {res['missing_prediction']}). "
        f"Label counts: {res['label_counts']}.", "",
        "| Model | n | Accuracy [95% CI] | Macro-F1 [95% CI] |", "| --- | --- | --- | --- |",
        ev.fmt_metrics(res["model"], o),
        ev.fmt_metrics(f"Most common label ({res['majority_baseline']['label']})", res["majority_baseline"]),
        *[ev.fmt_metrics(f"{res['model']}, {k} sentences", s) for k, s in res["by_stratum"].items()], "",
        "CIs resample whole calls (1,000 bootstrap draws).", "",
        "## Confusion matrix (rows = hand label, columns = FinBERT)", "", ev.md_table(o["confusion"]), "",
        "## Per class", "", ev.md_table(o["per_class"].round(3)), "",
    ]
    if "cohen_kappa" in res:
        lines += [f"Cohen's kappa between annotators: {res['cohen_kappa']:.3f} "
                  f"on {res['double_labeled']} double-labeled sentences.", ""]
    lines += [f"## Decision: **{res['decision']}**", "",
              f"Rule (`nlp.finbert_check.min_macro_f1`): keep FinBERT if macro-F1 >= {res['threshold_macro_f1']:.2f}, "
              f"otherwise fine-tune. Observed macro-F1 = {o['macro_f1']:.3f}.",
              f"Disagreements are listed in `nlp17_errors.csv` ({len(res['errors'])} rows).", ""]
    (out / "nlp17_finbert_report.md").write_text("\n".join(lines))
    log.info("NLP-17 report: %s", out / "nlp17_finbert_report.md")


# ---------------------------------------------------------------------------
# Fine-tuning (only when the decision says so)
# ---------------------------------------------------------------------------

def group_folds(groups: Sequence, k: int, seed: int = 0) -> np.ndarray:
    """Fold number per row; every group (call) lands in exactly one fold.

    Largest groups first, each into the currently smallest fold, so fold sizes
    stay even (same idea as scikit-learn's GroupKFold, plus a seeded shuffle).
    """
    g = pd.Series(list(groups))
    sizes = g.value_counts()
    order = sizes.sample(frac=1, random_state=seed).sort_values(ascending=False, kind="stable")
    k = max(2, min(k, len(order)))
    load, assign = np.zeros(k), {}
    for grp, n in order.items():
        f = int(np.argmin(load))
        assign[grp] = f
        load[f] += n
    return g.map(assign).to_numpy()


def finetune_cv(labels_df: pd.DataFrame, trainer: Trainer, k: int = 5, seed: int = 0) -> dict[str, Any]:
    """Out-of-fold predictions from a model fine-tuned on the other calls, vs FinBERT on the same rows."""
    d = labels_df.reset_index(drop=True)
    folds = group_folds(d["call_id"], k, seed)
    oof = np.empty(len(d), dtype=object)
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        predict = trainer(d.loc[tr, "text"].tolist(), d.loc[tr, "label"].tolist())
        oof[te] = predict(d.loc[te, "text"].tolist())
        log.info("Fine-tune CV fold %d: trained on %d, predicted %d", f, tr.sum(), te.sum())
    return {"folds": int(len(np.unique(folds))),
            "finbert": ev.summarize(d["label"], d["finbert"], LABELS, d["call_id"]),
            "finetuned": ev.summarize(d["label"], list(oof), LABELS, d["call_id"]),
            "mcnemar": ev.mcnemar(d["label"], d["finbert"], list(oof)),
            "predictions": d.assign(finetuned=list(oof))}


def hf_trainer(cfg: Config) -> Trainer:
    """Fine-tune the configured FinBERT checkpoint with a plain PyTorch loop."""
    ft = check_cfg(cfg)["finetune"]
    base = sentiment_model(cfg)
    epochs, lr = int(ft.get("epochs", 4)), float(ft.get("learning_rate", 2e-5))
    bs, max_len = int(ft.get("batch_size", 16)), int((cfg.nlp.get("sentiment") or {}).get("max_length", 256))
    seed = int(ft.get("seed", 42))

    def train(texts: list[str], labels: list[str]):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        from .sentiment import label_order, pick_device

        torch.manual_seed(seed)
        device = pick_device(cfg.nlp.get("device", "auto"))
        tok = AutoTokenizer.from_pretrained(base)
        model = AutoModelForSequenceClassification.from_pretrained(base).to(device)
        order = label_order(model.config.id2label)          # LABELS index -> model output index
        y = torch.tensor([order[LABELS.index(lab)] for lab in labels])
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        gen = torch.Generator().manual_seed(seed)
        model.train()
        for ep in range(epochs):
            perm, total = torch.randperm(len(texts), generator=gen), 0.0
            for i in range(0, len(texts), bs):
                idx = perm[i:i + bs].tolist()
                enc = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=max_len,
                          return_tensors="pt").to(device)
                loss = model(**enc, labels=y[idx].to(device)).loss
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += float(loss) * len(idx)
            log.info("epoch %d/%d loss %.4f", ep + 1, epochs, total / len(texts))
        model.eval()
        inv = {o: LABELS[i] for i, o in enumerate(order)}

        def predict(new: list[str]) -> list[str]:
            out = []
            for i in range(0, len(new), 64):
                enc = tok(new[i:i + 64], padding=True, truncation=True, max_length=max_len,
                          return_tensors="pt").to(device)
                with torch.inference_mode():
                    out += [inv[int(j)] for j in model(**enc).logits.argmax(-1).cpu()]
            return out

        predict.model, predict.tokenizer = model, tok   # type: ignore[attr-defined]
        return predict

    return train


def run_finetune(cfg: Config, con: sqlite3.Connection, path: Path | None = None,
                 trainer: Trainer | None = None, save: bool = True) -> dict[str, Any]:
    c = check_cfg(cfg)
    path = path or cfg.paths.root / "checks" / SAMPLE_FILE
    d = load_labels(path)
    d = d.merge(finbert_predictions(cfg, con, d["sentence_id"]), on="sentence_id", how="inner")
    trainer = trainer or hf_trainer(cfg)
    res = finetune_cv(d, trainer, k=c["cv_folds"], seed=c["seed"])
    out = cfg.paths.processed / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    res["predictions"].to_csv(out / "nlp17_finetune_cv_predictions.csv", index=False)
    ev.write_json({k: v for k, v in res.items() if k != "predictions"}, out / "nlp17_finetune_cv.json")
    lines = ["# NLP-17 fine-tuning check (grouped cross-validation by call)", "",
             f"{res['folds']} folds; every sentence is predicted by a model that never saw its call.", "",
             "| Model | n | Accuracy [95% CI] | Macro-F1 [95% CI] |", "| --- | --- | --- | --- |",
             ev.fmt_metrics(sentiment_model(cfg), res["finbert"]),
             ev.fmt_metrics("Fine-tuned (out of fold)", res["finetuned"]), "",
             f"McNemar: FinBERT-only right {res['mcnemar']['a_only_right']}, fine-tuned-only right "
             f"{res['mcnemar']['b_only_right']}, p = {res['mcnemar']['p_value']:.3f}.", ""]
    (out / "nlp17_finetune_report.md").write_text("\n".join(lines))
    if save:
        final = trainer(d["text"].tolist(), d["label"].tolist())
        model = getattr(final, "model", None)
        if model is not None:
            dest = cfg.paths.models / "finbert-finetuned"
            model.save_pretrained(dest)
            final.tokenizer.save_pretrained(dest)   # type: ignore[attr-defined]
            res["saved_to"] = str(dest)
            log.info("Fine-tuned model saved to %s; set nlp.sentiment.model to this path to use it", dest)
    return res
