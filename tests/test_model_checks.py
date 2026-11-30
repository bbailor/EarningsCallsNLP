"""Sprint 3 model checks (NLP-17 FinBERT, NLP-18 BERTopic, NLP-19/20 levels), offline."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ecnlp import evaluation as ev
from ecnlp import finbert_check as fc
from ecnlp import level_classifier as lc
from ecnlp import topic_check as tc
from ecnlp.sentiment import LABELS, score_sentiment
from test_nlp import FakeScorer, fake_fitter, prepared  # noqa: F401  (pytest fixture)


# ---------------------------------------------------------------- metrics

def test_metrics_match_hand_computation():
    t = ["pos", "pos", "neg", "neu", "neu", "neu"]
    p = ["pos", "neu", "neg", "neu", "pos", "neu"]
    labs = ["pos", "neg", "neu"]
    cm = ev.confusion(t, p, labs)
    assert cm.loc["pos", "neu"] == 1 and cm.loc["neu", "pos"] == 1 and cm.to_numpy().trace() == 4
    assert ev.accuracy(t, p) == pytest.approx(4 / 6)
    # F1: pos 0.5, neg 1.0, neu 2/3*2/3... -> precision 2/3, recall 2/3 -> 2/3
    assert ev.macro_f1(t, p, labs) == pytest.approx((0.5 + 1.0 + 2 / 3) / 3)
    # a class absent from y_true does not count toward macro-F1 by default
    assert ev.macro_f1(["a", "a"], ["a", "a"], ["a", "b"]) == 1.0
    assert ev.cohen_kappa(t, t, labs) == 1.0
    assert ev.cohen_kappa(["a", "b", "a", "b"], ["a", "a", "b", "b"], ["a", "b"]) == pytest.approx(0.0)
    m = ev.mcnemar(["a"] * 10, ["a"] * 10, ["a"] * 2 + ["b"] * 8)
    assert m["a_only_right"] == 8 and m["b_only_right"] == 0 and m["p_value"] < 0.01
    ci = ev.bootstrap_ci(t, p, labs, groups=[1, 1, 2, 2, 3, 3], n_boot=200)
    assert ci["accuracy"][0] <= 4 / 6 <= ci["accuracy"][1]
    assert "| true | pos | neg | neu |" in ev.md_table(cm)


def test_group_folds_keep_calls_together():
    groups = [1] * 5 + [2] * 3 + [3] * 3 + [4] * 2 + [5] * 2 + [6]
    folds = fc.group_folds(groups, 3, seed=1)
    by_group = pd.Series(folds).groupby(groups).nunique()
    assert (by_group == 1).all()
    assert sorted(np.bincount(folds)) == [5, 5, 6]


# ---------------------------------------------------------------- NLP-17

def test_finbert_sample_score_and_decision(prepared, tmp_path):  # noqa: F811
    cfg, con = prepared
    score_sentiment(cfg, con, FakeScorer())
    cfg.nlp["finbert_check"] = {"sample_size": 8, "max_per_call": 5, "min_macro_f1": 0.7}
    path = fc.write_sample(cfg, con, tmp_path)
    s = pd.read_csv(path)
    assert 0 < len(s) <= 8 and s["sentence_id"].is_unique
    assert not {"finbert", "p_positive", "score"} & set(s.columns)       # labeler is blind to FinBERT
    assert set(s["stratum"]) <= {"tech", "other"} and (s["stratum"] == "tech").any()
    with pytest.raises(FileExistsError):
        fc.write_sample(cfg, con, tmp_path)

    # hand labels = FinBERT's labels except one wrong row and one blank row
    pred = fc.finbert_predictions(cfg, con, s["sentence_id"]).set_index("sentence_id")["finbert"]
    s["label"] = s["sentence_id"].map(pred).str[:3]                        # "pos"/"neg"/"neu" aliases
    flip = {"pos": "negative", "neg": "positive", "neu": "positive"}
    s.loc[0, "label"] = flip[s.loc[0, "label"]]
    s.loc[1, "label"] = ""
    s["label_2"] = ""
    s.loc[2:3, "label_2"] = s.loc[2:3, "label"]
    s.to_csv(path, index=False)

    out = tmp_path / "eval"
    r = fc.evaluate(cfg, con, path, out_dir=out, n_boot=50)
    n = len(s) - 1
    assert r["overall"]["n"] == n and r["overall"]["accuracy"] == pytest.approx((n - 1) / n)
    assert r["cohen_kappa"] == 1.0 and len(r["errors"]) == 1
    assert r["decision"] == ("keep" if r["overall"]["macro_f1"] >= 0.7 else "fine-tune")
    assert list(r["overall"]["confusion"].index) == list(LABELS)
    report = (out / "nlp17_finbert_report.md").read_text()
    assert "Decision" in report and "Most common label" in report
    assert (out / "nlp17_confusion.csv").exists() and (out / "nlp17_finbert_eval.json").exists()

    cfg.nlp["finbert_check"]["min_macro_f1"] = 1.01
    assert fc.evaluate(cfg, con, path, out_dir=out, n_boot=0)["decision"] == "fine-tune"


def test_finetune_cv_never_trains_on_test_calls():
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"call_id": np.repeat(np.arange(10), 4),
                      "text": [f"call{c} s{i}" for c in range(10) for i in range(4)],
                      "label": rng.choice(LABELS, 40), "finbert": rng.choice(LABELS, 40)})
    seen: list[set[str]] = []

    def trainer(texts, labels):
        seen.append(set(texts))
        return lambda new: ["neutral" if any(t in s for s in seen[-1]) else "positive" for t in new]

    r = fc.finetune_cv(d, trainer, k=5)
    assert r["folds"] == 5 and len(seen) == 5
    assert (r["predictions"]["finetuned"] == "positive").all()             # every prediction was out of fold
    assert r["finetuned"]["n"] == 40 and "p_value" in r["mcnemar"]


# ---------------------------------------------------------------- NLP-18

def test_tech_topic_check(prepared, tmp_path):  # noqa: F811
    cfg, con = prepared
    cfg.nlp["topic_check"] = {"tech_model": {"min_docs": 1}, "per_topic": 2, "min_fit": 0.5}
    res = tc.fit_tech_topics(cfg, con, fake_fitter)
    assert res["corpus"] == "tech_contexts" and res["docs"] > 0
    # the main sentences model is untouched
    assert not con.execute("SELECT 1 FROM topics WHERE corpus='sentences'").fetchone()

    table = tc.topic_table(cfg, con, "tech_contexts")
    assert (table.loc[table["topic_id"] >= 0, "tech_share"].dropna() == 1).all()
    paths = tc.write_sample(cfg, con, "tech_contexts", tmp_path)
    labels, sample = pd.read_csv(paths["labels"]), pd.read_csv(paths["sample"])
    assert (sample.groupby("topic_id").size() <= 2).all() and sample["passage"].notna().all()
    assert set(sample["topic_id"]) <= set(labels["topic_id"]) and -1 not in set(labels["topic_id"])

    labels.loc[labels.index[0], "label"] = "AI in operations"
    labels.to_csv(paths["labels"], index=False)
    first = sample["topic_id"].iloc[0]
    sample["fits_topic"] = np.where(sample["topic_id"] == first, 1, 0)
    sample["is_tech"] = "yes"
    sample.to_csv(paths["sample"], index=False)
    r = tc.score_sample(cfg, "tech_contexts", tmp_path, tmp_path / "eval")
    t = r["table"].set_index("topic_id")
    assert t.loc[first, "verdict"] == "ok" and r["tech_rate"] == 1.0
    assert set(r["mixed_topics"]) == set(t.index[t["verdict"] == "mixed"])
    assert (tmp_path / "eval" / "nlp18_tech_contexts_topic_check.md").exists()


def test_auto_label_and_diversity():
    assert tc.auto_label("customer|service|customer service|agents|call") == "customer service / agents / call"
    assert tc.topic_diversity(pd.Series(["a|b|c", "a|d|e"]), n=3) == pytest.approx(5 / 6)


# ---------------------------------------------------------------- NLP-20 (labels from ecnlp.labeling)

def test_nlp19_labels_priority_and_x(cfg_path):
    from ecnlp import labeling
    from ecnlp.config import load_config

    cfg = load_config(cfg_path)
    d = cfg.paths.root / "labels"
    d.mkdir(parents=True)
    pd.DataFrame({"passage_id": ["p1", "p2", "p3", "p4"], "call_id": [1, 1, 2, 2], "ticker": "X",
                  "passage": ["a", "b", "c", "d"]}).to_csv(d / "passages.csv", index=False)
    _, _, sha = labeling.load_guide(labeling.settings(cfg))
    pd.DataFrame({"passage_id": ["p1", "p2", "p3", "p3", "p4"], "level": ["0", "1", "1", "2", "X"],
                  "guide_sha256": [sha, sha, sha, sha, sha],
                  "labeled_at": ["t1", "t1", "t1", "t2", "t1"]}).to_csv(d / "llm_labels.csv", index=False)
    pd.DataFrame({"passage_id": ["p1"], "level": [3]}).to_excel(d / "human_labels_A.xlsx", sheet_name="Labels",
                                                               index=False)
    out = lc.load_nlp19_labels(cfg).set_index("passage_id")
    assert list(out.index) == ["p1", "p2", "p3"]                        # p4 is X -> left out
    assert out.loc["p1", "level"] == 3 and out.loc["p1", "label_source"] == "human_A"   # human beats AI
    assert out.loc["p3", "level"] == 2                                  # latest AI label wins
    cfg.nlp["level_classifier"] = {"label_priority": ["ai", "human_A"]}
    assert lc.load_nlp19_labels(cfg).set_index("passage_id").loc["p1", "level"] == 0

def _synthetic_levels(n_calls: int = 20, per_call: int = 6) -> pd.DataFrame:
    words = {0: "we mention ai briefly", 1: "we plan to explore ai next year",
             2: "we use ai to route customer calls", 3: "ai deployment cut costs by 12% this quarter"}
    rng = np.random.default_rng(3)
    rows = []
    for c in range(n_calls):
        for i in range(per_call):
            lev = int(rng.integers(0, 4))
            rows.append({"passage_id": f"{c}-{i}", "call_id": c, "ticker": "X", "passage": f"{words[lev]} item{i}",
                         "level": str(lev), "label_source": "human_A" if i < 3 else "ai"})
    return pd.DataFrame(rows)


def test_level_classifier_split_by_call(cfg_path, tmp_path):
    pytest.importorskip("sklearn")
    from ecnlp.config import load_config

    cfg = load_config(cfg_path)
    path = tmp_path / "labels.csv"
    _synthetic_levels().to_csv(path, index=False)
    d = lc.load_levels(path)
    assert d["level"].dtype.kind == "i" and len(d) == 120
    r = lc.train_and_evaluate(cfg, d, out_dir=tmp_path / "eval", models_dir=tmp_path / "models", n_boot=50)
    preds = pd.read_csv(tmp_path / "eval" / "nlp20_heldout_predictions.csv")
    assert r["test"]["calls"] + r["train"]["calls"] == 20                    # no call on both sides
    assert len(preds) == r["test"]["passages"]
    best = r["held_out"][r["best_model"]]
    assert best["accuracy"] > r["held_out"]["majority"]["accuracy"] and best["macro_f1"] > 0.9
    assert r["held_out_human"]["majority"]["n"] == int((preds["label_source"] == "human_A").sum())
    assert (tmp_path / "models" / "level_classifier.joblib").exists()
    report = (tmp_path / "eval" / "nlp20_level_classifier.md").read_text()
    assert "Held-out calls" in report and "Most common level" in report

    with pytest.raises(ValueError):
        lc.train_and_evaluate(cfg, d.head(10), out_dir=tmp_path / "e2", models_dir=tmp_path / "m2")


def test_cli_rejects_unknown_action(cfg_path):
    from ecnlp.model_checks import main

    with pytest.raises(SystemExit):
        main(["levels", "fit", "--config", str(cfg_path)])


def test_cli_run_samples_into_checks_dir(prepared):  # noqa: F811
    from ecnlp.model_checks import run

    cfg, con = prepared
    score_sentiment(cfg, con, FakeScorer())
    out = run(cfg, con, "finbert", "sample")
    assert out["sample"].replace("\\", "/").endswith("checks/nlp17_finbert_sample.csv")
