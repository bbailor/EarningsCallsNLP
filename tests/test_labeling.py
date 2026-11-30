"""NLP-19 labeling: sample, Gemini labeler (faked over HTTP), human sheets, agreement."""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import pytest
import responses
from openpyxl import load_workbook

from conftest import install_fake_api
from ecnlp import db, labeling
from ecnlp.config import load_config
from ecnlp.earningscalls_client import EarningsCallsClient
from ecnlp.prepare import prepare_text
from ecnlp.transcripts import pull_transcripts

GEN_URL = re.compile(r"https://generativelanguage\.googleapis\.com/v1beta/models/.+:generateContent")
LIST_URL = re.compile(r"https://generativelanguage\.googleapis\.com/v1beta/models\?.*")
MODELS = {"models": [
    {"name": "models/gemini-9.0-pro", "supportedGenerationMethods": ["generateContent"]},
    {"name": "models/gemini-9.1-flash-lite", "supportedGenerationMethods": ["generateContent"]},
    {"name": "models/gemini-9.2-flash-lite-preview", "supportedGenerationMethods": ["generateContent"]},
    {"name": "models/gemini-9.0-flash-lite", "supportedGenerationMethods": ["generateContent"]},
    {"name": "models/gemini-9.8-flash-lite-tts", "supportedGenerationMethods": ["generateContent"]},
    {"name": "models/gemini-9.5-flash-lite-image", "supportedGenerationMethods": ["generateContent"]},
    {"name": "models/text-embedding-9", "supportedGenerationMethods": ["embedContent"]},
]}


@pytest.fixture
def prepared(cfg_path, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    cfg = load_config(cfg_path)
    cfg.raw["labeling"].update({"sample_size": 4, "min_per_category": 1, "human_sample_size": 3})
    cfg.paths.ensure()
    con = db.connect(cfg.paths.db)
    with responses.RequestsMock(assert_all_requests_are_fired=False) as rsps:
        install_fake_api(rsps, {})
        pull_transcripts(cfg, EarningsCallsClient("test-key", cache_dir=cfg.paths.raw_ec), con, remaining_quota=10000)
    prepare_text(cfg, con)
    con.close()
    monkeypatch.setenv("GEMINI_API_KEY", "gem-key")
    return cfg


def fake_gemini(rsps, calls: dict, fail_after: int | None = None):
    """Labels by keyword: a number -> 3, 'piloting' -> 2, else 0. Echoes passage ids from the prompt."""
    def gen(request):
        assert request.headers["x-goog-api-key"] == "gem-key"
        calls["gen"] = calls.get("gen", 0) + 1
        if fail_after is not None and calls["gen"] > fail_after:
            return 429, {}, json.dumps({"error": {"message": "Quota exceeded for GenerateRequestsPerDayPerProject"}})
        body = json.loads(request.body)
        assert body["generationConfig"]["temperature"] == 0
        assert "Technology Discussion Levels" in body["systemInstruction"]["parts"][0]["text"]
        user = body["contents"][0]["parts"][0]["text"]
        out = []
        for pid, passage in re.findall(r"### passage_id: (\S+)\n.*?\n.*?\nPassage: (.*)", user):
            level = "3" if re.search(r"\d+%", passage) else ("2" if "piloting" in passage else "0")
            out.append({"passage_id": pid, "level": level, "evidence": passage[:40], "reason": "test"})
        return 200, {}, json.dumps({"candidates": [{"content": {"parts": [{"text": json.dumps(out)}]}}],
                                    "modelVersion": "gemini-9.1-flash-lite-001"})

    rsps.add_callback(responses.GET, LIST_URL, callback=lambda r: (200, {}, json.dumps(MODELS)))
    rsps.add_callback(responses.POST, GEN_URL, callback=gen)


def test_pick_flash_lite_prefers_newest_stable():
    assert labeling.pick_flash_lite(MODELS["models"]) == "gemini-9.1-flash-lite"
    with pytest.raises(labeling.LabelingError):
        labeling.pick_flash_lite(MODELS["models"][:1])


def test_sample_is_executive_only_and_reproducible(prepared):
    cfg = prepared
    s = labeling.settings(cfg)
    path = labeling.cmd_sample(cfg, s)
    first = pd.read_csv(path, dtype={"passage_id": str})
    assert len(first) == 4 and first["passage_id"].is_unique
    assert set(first["speaker_type"]) == {"executive"}            # analyst question is never sampled
    assert first["passage"].str.len().ge(first["sentence"].str.len()).all()
    with pytest.raises(labeling.LabelingError):                    # never silently replaces the sample
        labeling.cmd_sample(cfg, s)
    again = pd.read_csv(labeling.cmd_sample(cfg, s, force=True), dtype={"passage_id": str})
    assert first["passage_id"].tolist() == again["passage_id"].tolist()


def test_llm_labels_resume_and_follow_the_guide(prepared, tmp_path):
    cfg = prepared
    s = labeling.settings(cfg)
    s["llm"].update(batch_size=3, model="auto")
    labeling.cmd_sample(cfg, s)
    calls: dict = {}
    with responses.RequestsMock(assert_all_requests_are_fired=False) as rsps:
        fake_gemini(rsps, calls)
        res = labeling.cmd_llm(cfg, s)
        assert res["model"] == "gemini-9.1-flash-lite" and res["labeled"] == 4 and res["remaining"] == 0
        assert calls["gen"] == 2                                   # 4 passages in batches of 3
        out = pd.read_csv(res["file"], dtype={"passage_id": str, "level": str})
        assert set(out["level"]) <= set(labeling.CATEGORIES)
        assert (out["model_version"] == "gemini-9.1-flash-lite-001").all()
        assert out["guide_version"].str.startswith("v1").all()
        assert (labeling.out_dir(cfg) / f"llm_prompt_{out['prompt_sha256'].iloc[0][:12]}.txt").exists()

        again = labeling.cmd_llm(cfg, s)                            # nothing new -> no labeling requests
        assert again["labeled"] == 0 and calls["gen"] == 2

        guide = tmp_path / "guide.md"                               # changed guide -> re-labeled, old rows kept
        guide.write_text(labeling.guide_path(s).read_text(encoding="utf-8") + "\nRule 14: new.\n", encoding="utf-8")
        s["guide"] = str(guide)
        third = labeling.cmd_llm(cfg, s)
        assert third["labeled"] == 4
        assert len(pd.read_csv(res["file"])) == 8


def test_llm_stops_cleanly_on_daily_quota(prepared):
    cfg = prepared
    s = labeling.settings(cfg)
    s["llm"].update(batch_size=1, model="gemini-9.1-flash-lite")
    labeling.cmd_sample(cfg, s)
    with responses.RequestsMock(assert_all_requests_are_fired=False) as rsps:
        fake_gemini(rsps, {}, fail_after=2)
        res = labeling.cmd_llm(cfg, s)
    assert res["stopped"] and res["labeled"] == 2 and res["remaining"] == 2
    assert len(pd.read_csv(res["file"])) == 2                       # work done before the stop is saved


def test_missing_key_is_a_clear_error(prepared, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY")
    cfg = prepared
    s = labeling.settings(cfg)
    labeling.cmd_sample(cfg, s)
    with pytest.raises(labeling.LabelingError, match="GEMINI_API_KEY"):
        labeling.cmd_llm(cfg, s)


def test_export_feeds_the_level_classifier(prepared):
    from ecnlp.level_classifier import load_levels
    cfg = prepared
    s = labeling.settings(cfg)
    s["llm"]["model"] = "gemini-9.1-flash-lite"
    labeling.cmd_sample(cfg, s)
    with pytest.raises(labeling.LabelingError):                    # nothing labeled yet
        labeling.cmd_export(cfg, s)
    with responses.RequestsMock(assert_all_requests_are_fired=False) as rsps:
        fake_gemini(rsps, {})
        labeling.cmd_llm(cfg, s)

    path = labeling.cmd_export(cfg, s)
    assert path == cfg.paths.root / "checks" / labeling.CLASSIFIER_FILE
    d = load_levels(path)                                          # the classifier's own loader
    assert len(d) == 4 and set(d["level"]) <= {0, 1, 2, 3}
    assert (pd.read_csv(path)["level_source"] == "ai").all() and d["level_2"].isna().all()

    # human A overrides the AI label; B becomes level_2 only on A's rows
    a_path, b_path = labeling.cmd_sheets(cfg, s)
    for p, val in ((a_path, 1), (b_path, 2)):
        wb = load_workbook(p)
        wb["Labels"].cell(2, 7).value = val
        wb.save(p)
    first_id = str(load_workbook(a_path)["Labels"].cell(2, 1).value)
    out = pd.read_csv(labeling.cmd_export(cfg, s), dtype={"sentence_id": str}).set_index("sentence_id")
    assert out.loc[first_id, "level"] == 1 and out.loc[first_id, "level_2"] == 2
    assert out.loc[first_id, "level_source"] == "human_A"
    assert out.drop(first_id)["level_2"].isna().all()

    # never overwrites a file someone else wrote (it may hold hand labels)
    pd.DataFrame({"sentence_id": ["x"], "level": [1]}).to_csv(path, index=False)
    with pytest.raises(labeling.LabelingError):
        labeling.cmd_export(cfg, s)
    assert labeling.cmd_export(cfg, s, force=True) == path


def test_kappa_math():
    a, b = ["0", "0", "1", "1"], ["0", "1", "1", "1"]
    assert labeling.cohen_kappa(a, b, labeling.CATEGORIES) == pytest.approx(0.5)
    assert labeling.cohen_kappa(a, a, labeling.CATEGORIES) == pytest.approx(1.0)
    # a 0-vs-3 miss costs more than a 2-vs-3 miss
    near = labeling.weighted_kappa(["0", "1", "2", "3"], ["0", "1", "3", "3"], labeling.LEVELS)
    far = labeling.weighted_kappa(["0", "1", "2", "3"], ["3", "1", "2", "3"], labeling.LEVELS)
    assert near > far
    assert labeling.interpret(0.7) == "substantial" and labeling.interpret(0.1) == "slight"


def test_sheets_are_blind_and_agreement_report(prepared):
    cfg = prepared
    s = labeling.settings(cfg)
    s["llm"]["model"] = "gemini-9.1-flash-lite"
    labeling.cmd_sample(cfg, s)
    with responses.RequestsMock(assert_all_requests_are_fired=False) as rsps:
        fake_gemini(rsps, {})
        labeling.cmd_llm(cfg, s)
    a_path, b_path = labeling.cmd_sheets(cfg, s)
    sheet = pd.read_excel(a_path, sheet_name="Labels", dtype={"passage_id": str})
    assert len(sheet) == 3 and "evidence" not in sheet.columns and sheet["level"].isna().all()
    with pytest.raises(labeling.LabelingError):                    # never overwrites human work
        labeling.cmd_sheets(cfg, s)

    ai = pd.read_csv(labeling.out_dir(cfg) / "llm_labels.csv", dtype={"passage_id": str, "level": str})
    ai = ai.set_index("passage_id")["level"]
    for path, flip in ((a_path, False), (b_path, True)):           # A copies the AI; B disagrees on one row
        wb = load_workbook(path)
        ws = wb["Labels"]
        for i in range(2, ws.max_row + 1):
            lv = ai[str(ws.cell(i, 1).value)]
            ws.cell(i, 7).value = ("X" if flip and i == 2 else int(lv))
        wb.save(path)

    report = labeling.cmd_agree(cfg, s).set_index("pair")
    assert set(report.index) == {"human_A vs human_B", "human_A vs ai", "human_B vs ai"}
    assert report.loc["human_A vs ai", "pct_agree"] == 1.0
    assert report.loc["human_A vs human_B", "n"] == 3
    assert report.loc["human_A vs human_B", "pct_agree"] == pytest.approx(2 / 3)
    assert (labeling.out_dir(cfg) / "agreement_confusion.csv").exists()
