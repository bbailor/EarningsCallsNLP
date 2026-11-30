"""Classification metrics shared by the model checks (NLP-17, NLP-18, NLP-19, NLP-20).

Plain numpy so the checks can be scored without scikit-learn. Everything takes
lists of string (or int) labels and an explicit `labels` order, so a class that
never appears still gets a row and column in the confusion matrix and counts
toward macro-F1 (as zero) instead of quietly dropping out.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd


def confusion(y_true: Sequence, y_pred: Sequence, labels: Sequence) -> pd.DataFrame:
    """Rows = true label, columns = predicted label."""
    idx = {lab: i for i, lab in enumerate(labels)}
    m = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        if t in idx and p in idx:
            m[idx[t], idx[p]] += 1
    return pd.DataFrame(m, index=pd.Index(list(labels), name="true"), columns=pd.Index(list(labels), name="pred"))


def per_class(y_true: Sequence, y_pred: Sequence, labels: Sequence) -> pd.DataFrame:
    """Precision, recall, F1 and support per class (0 where undefined)."""
    m = confusion(y_true, y_pred, labels).to_numpy()
    tp = np.diag(m).astype(float)
    pred_n, true_n = m.sum(axis=0), m.sum(axis=1)
    prec = np.divide(tp, pred_n, out=np.zeros_like(tp), where=pred_n > 0)
    rec = np.divide(tp, true_n, out=np.zeros_like(tp), where=true_n > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    return pd.DataFrame({"precision": prec, "recall": rec, "f1": f1, "support": true_n},
                        index=pd.Index(list(labels), name="label"))


def accuracy(y_true: Sequence, y_pred: Sequence) -> float:
    t, p = np.asarray(y_true, dtype=object), np.asarray(y_pred, dtype=object)
    return float(np.mean(t == p)) if len(t) else float("nan")


def macro_f1(y_true: Sequence, y_pred: Sequence, labels: Sequence, present_only: bool = True) -> float:
    """Unweighted mean F1 over classes.

    present_only=True averages over classes that occur in y_true (scikit-learn
    would also count classes that appear only in y_pred); with a small hand-
    labeled sample a class can be missing, and that should not cap the score.
    """
    pc = per_class(y_true, y_pred, labels)
    if present_only:
        pc = pc[pc["support"] > 0]
    return float(pc["f1"].mean()) if len(pc) else float("nan")


def cohen_kappa(a: Sequence, b: Sequence, labels: Sequence) -> float:
    """Agreement between two annotators beyond chance (NLP-19 double labels)."""
    m = confusion(a, b, labels).to_numpy().astype(float)
    n = m.sum()
    if n == 0:
        return float("nan")
    po = np.trace(m) / n
    pe = float((m.sum(axis=0) * m.sum(axis=1)).sum()) / n ** 2
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def bootstrap_ci(y_true: Sequence, y_pred: Sequence, labels: Sequence, groups: Sequence | None = None,
                 n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> dict[str, tuple[float, float]]:
    """Percentile CIs for accuracy and macro-F1.

    With `groups` (call_id) whole calls are resampled: sentences from the same
    call are not independent, so a per-sentence bootstrap would be too narrow.
    """
    t, p = np.asarray(y_true, dtype=object), np.asarray(y_pred, dtype=object)
    g = np.asarray(groups) if groups is not None else np.arange(len(t))
    uniq = np.unique(g)
    members = {u: np.flatnonzero(g == u) for u in uniq}
    rng = np.random.default_rng(seed)
    accs, f1s = [], []
    for _ in range(n_boot):
        idx = np.concatenate([members[u] for u in rng.choice(uniq, len(uniq), replace=True)])
        accs.append(accuracy(t[idx], p[idx]))
        f1s.append(macro_f1(t[idx], p[idx], labels))
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    return {"accuracy": tuple(float(x) for x in np.nanpercentile(accs, q)),
            "macro_f1": tuple(float(x) for x in np.nanpercentile(f1s, q))}


def mcnemar(y_true: Sequence, pred_a: Sequence, pred_b: Sequence) -> dict[str, float]:
    """Exact McNemar test: do models A and B make errors on different items?

    b = A right and B wrong, c = A wrong and B right; two-sided binomial p-value.
    """
    from math import comb

    t = np.asarray(y_true, dtype=object)
    a_ok, b_ok = np.asarray(pred_a, dtype=object) == t, np.asarray(pred_b, dtype=object) == t
    b, c = int(np.sum(a_ok & ~b_ok)), int(np.sum(~a_ok & b_ok))
    n = b + c
    if n == 0:
        return {"a_only_right": b, "b_only_right": c, "p_value": 1.0}
    k = min(b, c)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"a_only_right": b, "b_only_right": c, "p_value": float(p)}


def summarize(y_true: Sequence, y_pred: Sequence, labels: Sequence, groups: Sequence | None = None,
              n_boot: int = 1000, seed: int = 0) -> dict[str, Any]:
    """Accuracy, macro-F1 (with call-level bootstrap CIs), per-class table, confusion matrix."""
    ci = bootstrap_ci(y_true, y_pred, labels, groups, n_boot=n_boot, seed=seed) if n_boot else {}
    return {
        "n": int(len(y_true)),
        "accuracy": accuracy(y_true, y_pred),
        "macro_f1": macro_f1(y_true, y_pred, labels),
        "ci95": ci,
        "per_class": per_class(y_true, y_pred, labels),
        "confusion": confusion(y_true, y_pred, labels),
    }


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, pd.DataFrame):
        return {str(i): {str(c): to_jsonable(v) for c, v in row.items()} for i, row in obj.iterrows()}
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if np.isnan(obj) else round(float(obj), 4)
    return obj


def write_json(obj: Any, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(obj), indent=2))
    return path


def fmt_metrics(name: str, s: dict[str, Any]) -> str:
    """One markdown table row: name | n | accuracy [CI] | macro-F1 [CI]."""
    def cell(key: str) -> str:
        v, ci = s[key], s.get("ci95", {}).get(key)
        return f"{v:.3f}" + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "")
    return f"| {name} | {s['n']} | {cell('accuracy')} | {cell('macro_f1')} |"


def md_table(df: pd.DataFrame) -> str:
    """Markdown table without the optional `tabulate` dependency of DataFrame.to_markdown."""
    head = [str(df.index.name or "")] + [str(c) for c in df.columns]
    rows = [[str(i)] + [str(v) for v in r] for i, r in zip(df.index, df.itertuples(index=False))]
    return "\n".join(["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
                     + ["| " + " | ".join(r) + " |" for r in rows])
