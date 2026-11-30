"""NLP-19: Level 0-3 technology-discussion labels (AI labeler first, human check after).

    python -m ecnlp.labeling models           # Gemini models your key can use
    python -m ecnlp.labeling sample           # draw the passages to label (fixed seed)
    python -m ecnlp.labeling llm [--limit N]  # Gemini labels every passage (resumes; safe to re-run)
    python -m ecnlp.labeling sheets           # blind Excel sheets for two human labelers
    python -m ecnlp.labeling agree            # Cohen's kappa: human vs human and human vs AI
    python -m ecnlp.labeling export           # labels -> data/checks/nlp19_level_labels.csv for the
                                              # NLP-20 classifier (`python -m ecnlp.model_checks levels train`)

Files go to <data_dir>/labels/ (settings under `labeling:` in config.yaml):

    passages.csv            the sample: passage_id, company, date, passage text, categories
    llm_labels.csv          one row per passage: level (0-3 or X), evidence, reason,
                            model, model_version, guide_version, guide_sha256, labeled_at
    llm_prompt_<sha>.txt    exact instructions sent to the model (guide + output rules)
    human_labels_A.xlsx     blind sheets (no AI labels) with a 0/1/2/3/X dropdown;
    human_labels_B.xlsx     both hold the same random subset of passages
    agreement_report.csv    kappa, weighted kappa and % agreement for each pair of labelers
    agreement_confusion.csv confusion matrix for each pair

The guide (docs/labeling_guide.md) is sent to the model word for word, so humans
and the model follow the same rules. Labels record the guide version and a hash of
its text; changing the guide re-labels everything under the new version on the
next `llm` run (old labels are kept in the file for comparison).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import requests

from . import db
from .config import Config, ConfigError, load_config
from .logging_utils import setup_logging

log = logging.getLogger("ecnlp.labeling")

LEVELS = ["0", "1", "2", "3"]
CATEGORIES = LEVELS + ["X"]
REPO_ROOT = Path(__file__).resolve().parents[2]
GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"

DEFAULTS: dict[str, Any] = {
    "guide": "docs/labeling_guide.md",
    "sample_size": 400,
    "min_per_category": 25,
    "speaker_types": ["executive"],
    "context_window": 1,
    "seed": 2026,
    "human_sample_size": 120,
    "llm": {
        "api_key_env": "GEMINI_API_KEY",
        "model": "auto",
        "temperature": 0,
        "batch_size": 10,
        "requests_per_minute": 10,
        "max_requests_per_run": 400,
    },
}


class LabelingError(RuntimeError):
    pass


class QuotaExhausted(LabelingError):
    pass


# ------------------------------------------------------------------ settings

def settings(cfg: Config) -> dict[str, Any]:
    raw = cfg.raw.get("labeling") or {}
    out = {**DEFAULTS, **{k: v for k, v in raw.items() if k != "llm" and v is not None}}
    out["llm"] = {**DEFAULTS["llm"], **{k: v for k, v in (raw.get("llm") or {}).items() if v is not None}}
    return out


def out_dir(cfg: Config) -> Path:
    d = cfg.paths.root / "labels"
    d.mkdir(parents=True, exist_ok=True)
    return d


def guide_path(s: dict) -> Path:
    p = Path(s["guide"])
    if p.is_absolute() or p.exists():
        return p
    return REPO_ROOT / p


def load_guide(s: dict) -> tuple[str, str, str]:
    """(text, version, sha256 of the text)."""
    p = guide_path(s)
    if not p.exists():
        raise LabelingError(f"Labeling guide not found: {p}")
    text = p.read_text(encoding="utf-8")
    m = re.search(r"^Version:\s*(.+)$", text, re.M)
    version = m.group(1).strip() if m else "unversioned"
    return text, version, hashlib.sha256(text.encode("utf-8")).hexdigest()


# ------------------------------------------------------------------ sample

def build_passages(cfg: Config, con, s: dict) -> pd.DataFrame:
    """Every technology sentence (by the configured speakers) with +/- context_window sentences of context."""
    window = int(s["context_window"])
    speakers = list(s["speaker_types"])
    sent = db.read_df(con, """
        SELECT x.sentence_id, x.call_id, x.segment_id, x.sent_idx, x.section, x.speaker_type, x.text,
               x.is_boilerplate, x.has_tech_term, x.tech_terms, x.tech_categories,
               c.ticker, c.company_name, c.call_key, c.call_date_et
        FROM sentences x JOIN calls c USING(call_id)
        WHERE c.status = 'ok' AND c.call_date_et BETWEEN ? AND ?
        ORDER BY x.call_id, x.segment_id, x.sent_idx""", (cfg.date_from, cfg.date_to))
    sent = sent[sent["ticker"].isin(cfg.tickers)]
    if sent.empty:
        return pd.DataFrame()
    if sent["has_tech_term"].isna().all():
        raise LabelingError("Sentences have no technology flags yet - run `python -m ecnlp.pipeline prepare` first")
    rows = []
    for _, g in sent.groupby("segment_id", sort=False):
        texts = g["text"].tolist()
        for k, r in enumerate(g.itertuples(index=False)):
            if r.has_tech_term != 1 or r.is_boilerplate == 1 or r.speaker_type not in speakers:
                continue
            lo, hi = max(0, k - window), min(len(texts), k + window + 1)
            rows.append({"passage_id": r.sentence_id, "call_id": r.call_id, "ticker": r.ticker,
                         "company_name": r.company_name, "call_key": r.call_key, "call_date_et": r.call_date_et,
                         "section": r.section, "speaker_type": r.speaker_type,
                         "tech_categories": r.tech_categories, "tech_terms": r.tech_terms,
                         "sentence": r.text, "passage": " ".join(texts[lo:hi])})
    return pd.DataFrame(rows)


def draw_sample(pool: pd.DataFrame, n: int, min_per_category: int, seed: int) -> pd.DataFrame:
    """Reproducible sample: a floor per technology category, the rest spread evenly across companies."""
    if pool.empty:
        return pool
    rng = np.random.default_rng(seed)
    pool = pool.sort_values("passage_id").reset_index(drop=True)
    cats = pool["tech_categories"].fillna("").str.split("|")
    chosen: list[int] = []
    # 1. category floor, rarest category first so small categories are not used up by others
    order = sorted({c for cs in cats for c in cs if c}, key=lambda c: (cats.map(lambda cs: c in cs).sum(), c))
    for cat in order:
        idx = [i for i in np.flatnonzero(cats.map(lambda cs: cat in cs).to_numpy()) if i not in chosen]
        have = sum(1 for i in chosen if cat in cats[i])
        need = max(0, min(min_per_category, len(idx) + have) - have)
        chosen += list(rng.choice(idx, size=min(need, len(idx)), replace=False))
    # 2. fill up to n, round-robin across companies
    remaining = max(0, n - len(chosen))
    left = pool.drop(index=chosen)
    by_company = {t: list(rng.permutation(g.index.to_numpy())) for t, g in left.groupby("ticker", sort=True)}
    while remaining > 0 and any(by_company.values()):
        for t in sorted(by_company):
            if by_company[t] and remaining > 0:
                chosen.append(by_company[t].pop())
                remaining -= 1
    out = pool.loc[chosen].copy()
    out["sample_order"] = rng.permutation(len(out))        # labeling order, mixes companies and categories
    return out.sort_values("sample_order").drop(columns="sample_order").reset_index(drop=True)


def cmd_sample(cfg: Config, s: dict, force: bool = False) -> Path:
    path = out_dir(cfg) / "passages.csv"
    if path.exists() and not force:
        raise LabelingError(f"{path} exists. Labels refer to it, so it is kept; pass --force to redraw.")
    con = db.connect(cfg.paths.db)
    try:
        pool = build_passages(cfg, con, s)
    finally:
        con.close()
    if pool.empty:
        raise LabelingError("No technology passages found for the configured tickers and dates")
    sample = draw_sample(pool, int(s["sample_size"]), int(s["min_per_category"]), int(s["seed"]))
    sample.to_csv(path, index=False)
    log.info("Sample: %d of %d passages -> %s", len(sample), len(pool), path)
    log.info("  by company: %s", sample["ticker"].value_counts().sort_index().to_dict())
    log.info("  by category: %s", sample["tech_categories"].str.split("|").explode().value_counts().to_dict())
    return path


def load_passages(cfg: Config) -> pd.DataFrame:
    path = out_dir(cfg) / "passages.csv"
    if not path.exists():
        raise LabelingError("No passages yet - run `python -m ecnlp.labeling sample` first")
    return pd.read_csv(path, dtype={"passage_id": str})


# ------------------------------------------------------------------ Gemini

class GeminiClient:
    """Minimal Gemini REST client: JSON output, temperature 0, throttled, retries on rate limits."""

    def __init__(self, api_key: str, requests_per_minute: float = 10, max_requests: int = 400,
                 session: requests.Session | None = None, timeout: int = 120):
        if not api_key:
            raise LabelingError("No Gemini API key: add GEMINI_API_KEY=... to the .env file in the repo root")
        self.api_key = api_key
        self.min_interval = 60.0 / max(requests_per_minute, 0.1)
        self.max_requests = max_requests
        self.session = session or requests.Session()
        self.timeout = timeout
        self.requests_made = 0
        self._last = 0.0

    def _request(self, method: str, path: str, body: dict | None = None, retries: int = 6) -> dict:
        for attempt in range(retries):
            if self.requests_made >= self.max_requests:
                raise QuotaExhausted(f"max_requests_per_run ({self.max_requests}) reached; re-run to continue")
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            self.requests_made += 1
            try:
                r = self.session.request(method, f"{GEMINI_BASE}/{path}", json=body, timeout=self.timeout,
                                         headers={"x-goog-api-key": self.api_key})
            except requests.RequestException as exc:
                log.warning("Gemini request failed (%s); retrying", exc)
                time.sleep(min(60, 5 * 2 ** attempt))
                continue
            if r.status_code == 200:
                return r.json()
            msg = r.text[:600]
            if r.status_code == 429:
                if re.search(r"per ?day|PerDay|daily", msg, re.I):
                    raise QuotaExhausted("Gemini daily free quota used up; re-run tomorrow to continue")
                delay = _retry_delay(r) or min(120, 10 * 2 ** attempt)
                log.warning("Gemini rate limit (429); waiting %.0fs", delay)
                time.sleep(delay)
                continue
            if r.status_code >= 500:
                log.warning("Gemini server error %s; retrying", r.status_code)
                time.sleep(min(120, 5 * 2 ** attempt))
                continue
            if r.status_code in (401, 403) or "API_KEY_INVALID" in msg:
                raise LabelingError(f"Gemini rejected the API key ({r.status_code}). Check GEMINI_API_KEY in .env.")
            if r.status_code == 404:
                raise LabelingError(f"Gemini model or endpoint not found: {path}. "
                                    "Run `python -m ecnlp.labeling models` to see the models your key can use.")
            raise LabelingError(f"Gemini error {r.status_code}: {msg}")
        raise LabelingError(f"Gemini request kept failing after {retries} attempts")

    def list_models(self) -> list[dict]:
        models, token = [], None
        while True:
            q = "models?pageSize=1000" + (f"&pageToken={token}" if token else "")
            data = self._request("GET", q)
            models += data.get("models", [])
            token = data.get("nextPageToken")
            if not token:
                return models

    def generate(self, model: str, system: str, user: str, schema: dict, temperature: float = 0) -> tuple[str, dict]:
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"temperature": temperature, "responseMimeType": "application/json",
                                 "responseSchema": schema},
        }
        data = self._request("POST", f"models/{model}:generateContent", body)
        cands = data.get("candidates") or []
        parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
        text = "".join(p.get("text", "") for p in parts)
        if not text:
            reason = cands[0].get("finishReason") if cands else (data.get("promptFeedback") or {}).get("blockReason")
            raise LabelingError(f"Gemini returned no text (reason: {reason})")
        return text, data


def _retry_delay(r: requests.Response) -> float | None:
    try:
        for d in r.json().get("error", {}).get("details", []):
            if "retryDelay" in d:
                return float(str(d["retryDelay"]).rstrip("s")) + 1
    except (ValueError, AttributeError):
        pass
    return None


def _version_key(name: str) -> tuple:
    nums = [int(n) for n in re.findall(r"\d+", name.split("/")[-1])[:3]]
    return tuple(nums) + (0,) * (3 - len(nums))


def pick_flash_lite(models: Iterable[dict]) -> str:
    """Newest Flash-Lite model that supports generateContent; stable releases before previews."""
    names = [m["name"].split("/")[-1] for m in models
             if "flash-lite" in m.get("name", "") and "generateContent" in (m.get("supportedGenerationMethods") or [])
             and not re.search(r"tts|image|audio|live|transcribe|embed|vision", m.get("name", ""))]
    if not names:
        raise LabelingError("No Flash-Lite model available to this key; set labeling.llm.model in config.yaml")
    stable = [n for n in names if not re.search(r"preview|exp|latest", n)]
    return max(stable or names, key=lambda n: (_version_key(n), -len(n)))


LABEL_SCHEMA = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {
            "passage_id": {"type": "STRING"},
            "level": {"type": "STRING", "enum": CATEGORIES},
            "evidence": {"type": "STRING"},
            "reason": {"type": "STRING"},
        },
        "required": ["passage_id", "level", "evidence", "reason"],
    },
}

OUTPUT_RULES = """
---
You are labeling earnings-call passages for an academic research project, following the labeling guide above exactly.
For every passage you receive, return one JSON object with:
- passage_id: copied exactly from the input
- level: "0", "1", "2", "3", or "X", decided with the guide's decision steps (section 3) and rules (section 4)
- evidence: the shortest quote from the passage (at most 25 words) that decides the level; "" for level 0 or X if nothing applies
- reason: one sentence naming the decision step or rule that settles it
Label only from the passage text. Return one object per passage, in the input order, and nothing else.
"""


def system_prompt(guide_text: str) -> str:
    return guide_text.rstrip() + "\n" + OUTPUT_RULES


def user_prompt(batch: pd.DataFrame) -> str:
    blocks = [f"Label these {len(batch)} passages."]
    for r in batch.itertuples(index=False):
        blocks.append(f"### passage_id: {r.passage_id}\n"
                      f"Company: {r.company_name} ({r.ticker}); call date: {r.call_date_et}; section: {r.section}\n"
                      f"Technology terms found: {r.tech_terms}\n"
                      f"Passage: {r.passage}")
    return "\n\n".join(blocks)


def parse_labels(text: str, expected: set[str]) -> list[dict]:
    try:
        items = json.loads(text)
    except json.JSONDecodeError as exc:
        raise LabelingError(f"Model output is not valid JSON: {exc}") from exc
    if isinstance(items, dict):
        items = items.get("labels") or items.get("items") or [items]
    out = []
    for it in items:
        pid, level = str(it.get("passage_id", "")).strip(), str(it.get("level", "")).strip().upper()
        if pid in expected and level in CATEGORIES:
            out.append({"passage_id": pid, "level": level, "evidence": str(it.get("evidence", ""))[:400],
                        "reason": str(it.get("reason", ""))[:400]})
    return out


LLM_COLS = ["passage_id", "level", "evidence", "reason", "model", "model_version",
            "guide_version", "guide_sha256", "prompt_sha256", "labeled_at"]


def cmd_llm(cfg: Config, s: dict, limit: int | None = None, client: GeminiClient | None = None) -> dict:
    lc = s["llm"]
    passages = load_passages(cfg)
    guide_text, guide_version, guide_sha = load_guide(s)
    system = system_prompt(guide_text)
    prompt_sha = hashlib.sha256(system.encode("utf-8")).hexdigest()
    d = out_dir(cfg)
    (d / f"llm_prompt_{prompt_sha[:12]}.txt").write_text(system, encoding="utf-8")

    client = client or GeminiClient(os.environ.get(lc["api_key_env"], ""), float(lc["requests_per_minute"]),
                                    int(lc["max_requests_per_run"]))
    model = str(lc["model"])
    if model == "auto":
        model = pick_flash_lite(client.list_models())
        log.info("Model 'auto' -> %s (pin it as labeling.llm.model in config.yaml to keep runs comparable)", model)

    path = d / "llm_labels.csv"
    done = pd.read_csv(path, dtype={"passage_id": str, "level": str}) if path.exists() else pd.DataFrame(columns=LLM_COLS)
    have = set(done.loc[(done["model"] == model) & (done["guide_sha256"] == guide_sha), "passage_id"])
    todo = passages[~passages["passage_id"].isin(have)]
    if limit:
        todo = todo.head(limit)
    log.info("Gemini labeling: %d to do, %d already labeled with %s under guide %s",
             len(todo), len(have), model, guide_version)

    batch_size, labeled, failed, stopped = int(lc["batch_size"]), 0, 0, None
    for start in range(0, len(todo), batch_size):
        batch = todo.iloc[start:start + batch_size]
        try:
            text, raw = client.generate(model, system, user_prompt(batch), LABEL_SCHEMA, float(lc["temperature"]))
            rows = parse_labels(text, set(batch["passage_id"]))
        except QuotaExhausted as exc:
            stopped = str(exc)
            log.warning("%s", exc)
            break
        except LabelingError as exc:
            log.warning("Batch at %d failed (%s); these passages are retried on the next run", start, exc)
            failed += len(batch)
            continue
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for r in rows:
            r.update(model=model, model_version=raw.get("modelVersion", model), guide_version=guide_version,
                     guide_sha256=guide_sha, prompt_sha256=prompt_sha, labeled_at=stamp)
        failed += len(batch) - len(rows)
        if rows:   # append after every batch so an interrupted run keeps its work
            new = pd.DataFrame(rows, columns=LLM_COLS)
            done = pd.concat([done, new], ignore_index=True) if len(done) else new
            done.to_csv(path, index=False)
            labeled += len(rows)
        log.info("  %d / %d labeled", labeled, len(todo))

    current = done[(done["model"] == model) & (done["guide_sha256"] == guide_sha)] if len(done) else done
    dist = current["level"].value_counts().reindex(CATEGORIES, fill_value=0).to_dict() if len(current) else {}
    left = len(passages) - len(current)
    log.info("Done: %d labeled this run, %d failed, %d of %d passages still unlabeled. Levels: %s",
             labeled, failed, left, len(passages), dist)
    return {"model": model, "labeled": labeled, "failed": failed, "remaining": left, "levels": dist,
            "requests": client.requests_made, "stopped": stopped, "file": str(path)}


def cmd_models(cfg: Config, s: dict, client: GeminiClient | None = None) -> list[str]:
    lc = s["llm"]
    client = client or GeminiClient(os.environ.get(lc["api_key_env"], ""), float(lc["requests_per_minute"]), 5)
    models = client.list_models()
    usable = sorted(m["name"].split("/")[-1] for m in models
                    if "generateContent" in (m.get("supportedGenerationMethods") or []))
    for n in usable:
        print(("* " if "flash-lite" in n else "  ") + n)
    try:
        print(f"\n'auto' would use: {pick_flash_lite(models)}")
    except LabelingError as exc:
        print(f"\n{exc}")
    return usable


# ------------------------------------------------------------------ human sheets

SHEET_COLS = ["passage_id", "ticker", "call_date_et", "section", "tech_terms", "passage", "level", "note", "labeler"]


def cmd_sheets(cfg: Config, s: dict, force: bool = False) -> list[Path]:
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    passages = load_passages(cfg)
    n = min(int(s["human_sample_size"]), len(passages))
    subset = passages.sample(n, random_state=int(s["seed"]) + 1)[SHEET_COLS[:6]].copy()
    for c in ("level", "note", "labeler"):
        subset[c] = ""
    _, guide_version, _ = load_guide(s)
    d = out_dir(cfg)
    paths = []
    for who in ("A", "B"):
        path = d / f"human_labels_{who}.xlsx"
        if path.exists() and not force:
            raise LabelingError(f"{path} exists and may hold human labels; pass --force to overwrite it")
        with pd.ExcelWriter(path, engine="openpyxl") as xl:
            subset.to_excel(xl, sheet_name="Labels", index=False)
            pd.DataFrame({"Instructions": [
                f"Labeling guide: docs/labeling_guide.md, {guide_version}. Read it fully before starting.",
                "Fill in `level` for every row: 0 mention only, 1 plans to use, 2 specific use, "
                "3 implemented with evidence, X not about technology.",
                "Label the passage as a whole: how concretely does the company describe its own use?",
                "Work alone: do not discuss passages or look at the AI labels until both sheets are done.",
                "Write a short note for every X, every borderline case, and anything you hesitated on.",
                "Put your name in `labeler`. When finished, save the file in place and run "
                "`python -m ecnlp.labeling agree`.",
            ]}).to_excel(xl, sheet_name="Instructions", index=False)
            ws = xl.sheets["Labels"]
            ws.freeze_panes = "B2"
            widths = {"A": 16, "B": 8, "C": 12, "D": 16, "E": 22, "F": 100, "G": 8, "H": 40, "I": 14}
            for col, w in widths.items():
                ws.column_dimensions[col].width = w
            for cell in ws[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="1F3864")
            for row in ws.iter_rows(min_row=2):
                for cell in row:
                    cell.alignment = Alignment(wrap_text=True, vertical="top")
                row[6].fill = PatternFill("solid", fgColor="FFF2CC")
            dv = DataValidation(type="list", formula1='"0,1,2,3,X"', allow_blank=True,
                                error="Use 0, 1, 2, 3 or X", errorTitle="Level")
            ws.add_data_validation(dv)
            dv.add(f"G2:G{len(subset) + 1}")
            xl.sheets["Instructions"].column_dimensions["A"].width = 120
        paths.append(path)
    log.info("Wrote %d-passage blind sheets: %s", n, ", ".join(str(p) for p in paths))
    return paths


# ------------------------------------------------------------------ agreement

def _norm_level(v: Any) -> str | None:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    t = str(v).strip().upper()
    if t.endswith(".0"):
        t = t[:-2]
    return t if t in CATEGORIES else None


def cohen_kappa(a: list[str], b: list[str], labels: list[str]) -> float:
    m = confusion(a, b, labels).to_numpy(dtype=float)
    n = m.sum()
    if n == 0:
        return float("nan")
    po = np.trace(m) / n
    pe = (m.sum(1) @ m.sum(0)) / n ** 2
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def weighted_kappa(a: list[str], b: list[str], labels: list[str]) -> float:
    """Quadratic-weighted kappa for ordered labels: a 0-vs-3 disagreement costs more than 2-vs-3."""
    m = confusion(a, b, labels).to_numpy(dtype=float)
    n, k = m.sum(), len(labels)
    if n == 0 or k < 2:
        return float("nan")
    i, j = np.indices((k, k))
    w = (i - j) ** 2 / (k - 1) ** 2
    e = np.outer(m.sum(1), m.sum(0)) / n
    denom = (w * e).sum()
    return float(1 - (w * m).sum() / denom) if denom > 0 else 1.0


def confusion(a: list[str], b: list[str], labels: list[str]) -> pd.DataFrame:
    m = pd.DataFrame(0, index=labels, columns=labels)
    for x, y in zip(a, b):
        if x in labels and y in labels:
            m.loc[x, y] += 1
    return m


def interpret(k: float) -> str:
    """Landis & Koch (1977) bands."""
    if np.isnan(k):
        return ""
    for cut, name in [(0.0, "poor"), (0.20, "slight"), (0.40, "fair"), (0.60, "moderate"),
                      (0.80, "substantial"), (1.01, "almost perfect")]:
        if k <= cut:
            return name
    return "almost perfect"


def compare(name: str, a: pd.Series, b: pd.Series) -> tuple[dict, pd.DataFrame]:
    both = pd.concat([a.rename("a"), b.rename("b")], axis=1, join="inner").dropna()
    x, y = both["a"].tolist(), both["b"].tolist()
    numeric = both[both["a"].isin(LEVELS) & both["b"].isin(LEVELS)]
    k = cohen_kappa(x, y, CATEGORIES)
    row = {"pair": name, "n": len(both), "pct_agree": float(np.mean([p == q for p, q in zip(x, y)])) if x else np.nan,
           "kappa": k, "kappa_band": interpret(k),
           "weighted_kappa_0to3": weighted_kappa(numeric["a"].tolist(), numeric["b"].tolist(), LEVELS),
           "n_weighted": len(numeric)}
    conf = confusion(x, y, CATEGORIES)
    conf.index.name = name
    return row, conf


def read_human(path: Path) -> pd.Series:
    df = pd.read_excel(path, sheet_name="Labels", dtype={"passage_id": str})
    lv = df.set_index("passage_id")["level"].map(_norm_level)
    return lv.dropna()


def cmd_agree(cfg: Config, s: dict) -> pd.DataFrame:
    d = out_dir(cfg)
    labelers: dict[str, pd.Series] = {}
    for who in ("A", "B"):
        p = d / f"human_labels_{who}.xlsx"
        if p.exists():
            lv = read_human(p)
            if len(lv):
                labelers[f"human_{who}"] = lv
    llm_path = d / "llm_labels.csv"
    if llm_path.exists():
        llm = pd.read_csv(llm_path, dtype={"passage_id": str, "level": str})
        _, _, guide_sha = load_guide(s)
        cur = llm[llm["guide_sha256"] == guide_sha]
        if cur.empty:
            log.warning("No AI labels under the current guide text; comparing against the latest labels instead")
            cur = llm
        cur = cur.sort_values("labeled_at").drop_duplicates("passage_id", keep="last")
        labelers["ai"] = cur.set_index("passage_id")["level"].map(_norm_level).dropna()
    if len(labelers) < 2:
        raise LabelingError("Need at least two sets of labels (filled human sheets and/or llm_labels.csv)")

    names = list(labelers)
    rows, confs = [], []
    for i, p in enumerate(names):
        for q in names[i + 1:]:
            row, conf = compare(f"{p} vs {q}", labelers[p], labelers[q])
            if row["n"]:
                rows.append(row)
                confs.append(conf)
    report = pd.DataFrame(rows)
    report.to_csv(d / "agreement_report.csv", index=False)
    with open(d / "agreement_confusion.csv", "w", encoding="utf-8", newline="") as f:
        for conf in confs:
            f.write(f"{conf.index.name} (rows = first labeler, columns = second)\n")
            conf.to_csv(f)
            f.write("\n")
    print(report.round(3).to_string(index=False))
    for conf in confs:
        print(f"\n{conf.index.name} (rows = first, columns = second)\n{conf.to_string()}")
    return report


# ------------------------------------------------------------------ export for the NLP-20 classifier

CLASSIFIER_FILE = "nlp19_level_labels.csv"     # what `python -m ecnlp.model_checks levels train` reads
CLASSIFIER_COLS = ["sentence_id", "call_id", "ticker", "call_date_et", "section", "speaker_type", "tech_categories",
                   "sentence", "passage", "level", "level_2", "note", "level_source"]


def current_ai_levels(cfg: Config, s: dict) -> pd.Series:
    """Latest AI label per passage under the current guide text (empty if none)."""
    path = out_dir(cfg) / "llm_labels.csv"
    if not path.exists():
        return pd.Series(dtype=str)
    llm = pd.read_csv(path, dtype={"passage_id": str, "level": str})
    _, _, guide_sha = load_guide(s)
    cur = llm[llm["guide_sha256"] == guide_sha].sort_values("labeled_at").drop_duplicates("passage_id", keep="last")
    return cur.set_index("passage_id")["level"].map(_norm_level).dropna()


def cmd_export(cfg: Config, s: dict, force: bool = False) -> Path:
    """Write the labels in the format the NLP-20 classifier reads (data/checks/nlp19_level_labels.csv).

    `level` = human labeler A where filled in, otherwise the AI label; `level_2` = labeler B, only on
    rows where `level` is A's (so the classifier's kappa is human vs human). `level_source` says which.
    X (not technology) is dropped: the classifier predicts levels 0-3 only.
    """
    passages = load_passages(cfg)
    ai = current_ai_levels(cfg, s)
    d = out_dir(cfg)
    human = {who: read_human(d / f"human_labels_{who}.xlsx") if (d / f"human_labels_{who}.xlsx").exists()
             else pd.Series(dtype=str) for who in ("A", "B")}
    if ai.empty and human["A"].empty:
        raise LabelingError("No labels to export yet - run `llm` or fill human_labels_A.xlsx first")

    out = passages.rename(columns={"passage_id": "sentence_id"}).set_index("sentence_id", drop=False)
    a = human["A"].reindex(out.index)
    out["level"] = a.where(a.notna(), ai.reindex(out.index))
    out["level_source"] = np.where(a.notna(), "human_A", np.where(out["level"].notna(), "ai", ""))
    b = human["B"].reindex(out.index)
    out["level_2"] = b.where(out["level_source"] == "human_A")
    out["note"] = ""
    out = out[out["level"].isin(LEVELS)].reset_index(drop=True)
    for col in ("level", "level_2"):
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("Int64")

    path = cfg.paths.root / "checks" / CLASSIFIER_FILE
    if path.exists() and not force:
        old = pd.read_csv(path, nrows=1)
        if "level_source" not in old.columns:   # not written by us: may hold someone's hand labels
            raise LabelingError(f"{path} exists and was not written by this export (it may hold hand labels); "
                                "rename it, or pass --force to overwrite it")
    path.parent.mkdir(parents=True, exist_ok=True)
    out[CLASSIFIER_COLS].to_csv(path, index=False)
    log.info("Exported %d labeled passages for the classifier -> %s", len(out), path)
    log.info("  sources: %s; levels: %s", out["level_source"].value_counts().to_dict(),
             out["level"].value_counts().sort_index().to_dict())
    if (out["level_source"] == "ai").all():
        log.info("  All labels are AI labels: classifier scores will measure agreement with Gemini, not with people")
    return path


# ------------------------------------------------------------------ CLI

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="NLP-19 Level 0-3 technology-discussion labeling")
    ap.add_argument("command", choices=["models", "sample", "llm", "sheets", "agree", "export"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--limit", type=int, default=None, help="llm: label at most N passages (for a test run)")
    ap.add_argument("--force", action="store_true", help="sample/sheets/export: overwrite existing files")
    args = ap.parse_args(argv)
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 1
    cfg.paths.ensure()
    setup_logging(cfg.paths.logs, f"label_{args.command}")
    s = settings(cfg)
    try:
        if args.command == "models":
            cmd_models(cfg, s)
        elif args.command == "sample":
            cmd_sample(cfg, s, args.force)
        elif args.command == "llm":
            res = cmd_llm(cfg, s, args.limit)
            return 2 if res["stopped"] else 0
        elif args.command == "sheets":
            cmd_sheets(cfg, s, args.force)
        elif args.command == "agree":
            cmd_agree(cfg, s)
        elif args.command == "export":
            cmd_export(cfg, s, args.force)
    except LabelingError as exc:
        log.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
