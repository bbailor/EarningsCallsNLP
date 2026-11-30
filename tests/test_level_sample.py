"""NLP-19 labeling sample and agreement (no database or API needed)."""
import pandas as pd
import pytest

from ecnlp.level_sample import build_passages, compare, draw_sample, stratum


def _sentences():
    rows = []
    # segment A: executive, tech hit in the middle sentence
    for i, (txt, tech, cats) in enumerate([("Intro.", 0, ""), ("We use AI to route claims.", 1, "ai_general"),
                                            ("It cut wait times 20%.", 0, "")]):
        rows.append(dict(sentence_id=f"1-1-{i}", call_id=1, segment_id="1-1", sent_idx=i, speaker_type="executive",
                         text=txt, is_boilerplate=0, has_tech_term=tech, tech_categories=cats, tech_terms="ai"))
    # segment B: hit is the first sentence (no context before); segment C: analyst hit (excluded)
    rows.append(dict(sentence_id="1-2-0", call_id=1, segment_id="1-2", sent_idx=0, speaker_type="executive",
                     text="Stablecoins on our network.", is_boilerplate=0, has_tech_term=1,
                     tech_categories="ai_general|crypto_blockchain", tech_terms="stablecoin"))
    rows.append(dict(sentence_id="1-3-0", call_id=1, segment_id="1-3", sent_idx=0, speaker_type="analyst",
                     text="What about AI?", is_boilerplate=0, has_tech_term=1, tech_categories="ai_general",
                     tech_terms="ai"))
    return pd.DataFrame(rows)


def test_stratum_picks_rarest_category():
    assert stratum("ai_general|crypto_blockchain") == "crypto_blockchain"
    assert stratum("genai_llm|ai_general") == "genai_llm"
    assert stratum("") == "other"


def test_build_passages_context_stays_in_turn_and_executives_only():
    p = build_passages(_sentences()).set_index("sentence_id")
    assert list(p.index) == ["1-1-1", "1-2-0"]
    assert p.loc["1-1-1", "context_before"] == "Intro."
    assert p.loc["1-1-1", "context_after"] == "It cut wait times 20%."
    assert p.loc["1-2-0", "context_before"] == "" and p.loc["1-2-0", "context_after"] == ""
    assert p.loc["1-2-0", "stratum"] == "crypto_blockchain"


def test_draw_sample_quota_one_per_turn_no_repeats_ticker_cap():
    rows = []
    for k in range(60):
        rows.append(dict(sentence_id=f"s{k}", segment_id=f"g{k // 2}",  # two hits per turn
                         ticker="V" if k < 40 else f"T{k}", stratum="crypto_blockchain",
                         sentence="Same line every quarter." if k % 10 == 0 else f"Line {k}."))
    p = pd.DataFrame(rows)
    out = draw_sample(p, per_stratum=10, seed=1, max_ticker_share=0.3)
    assert len(out) == 10 and out["segment_id"].is_unique
    assert (out["sentence"] == "Same line every quarter.").sum() <= 1
    assert (out["ticker"] == "V").sum() <= 3
    assert list(out["passage_id"]) == [f"L{i:03d}" for i in range(1, 11)]
    assert out["sample_weight"].iloc[0] == pytest.approx(60 / 10)
    assert draw_sample(p, per_stratum=10, seed=1, max_ticker_share=0.3)["sentence_id"].tolist() == out["sentence_id"].tolist()


def test_compare_agreement_and_kappa():
    a = pd.DataFrame({"passage_id": ["L1", "L2", "L3", "L4", "L5"], "is_tech": ["1", "1", "1", "1", "0"],
                      "level": ["0", "1", "2", "3", ""]})
    b = pd.DataFrame({"passage_id": ["L1", "L2", "L3", "L4", "L5"], "is_tech": [1, 1, 1, 1, 1],
                      "level": [0, 1, 3, 3, 2]})
    r = compare(a, b)
    assert r["n_level_compared"] == 4 and r["n_is_tech_disagree"] == 1
    assert r["pct_agree"] == pytest.approx(0.75) and r["pct_within_one"] == 1.0
    assert 0 < r["kappa_quadratic"] <= 1
    assert r["confusion"].loc[2, 3] == 1 and len(r["disagreements"]) == 1
    assert compare(a, a)["kappa_quadratic"] == pytest.approx(1.0)
