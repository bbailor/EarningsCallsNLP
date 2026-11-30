# Sprint 3 Work Plan — Team GPT Gains

Sprint dates: 2026-11-16 to 2026-11-23
Source: `NLP_Work_Plan_Sprint3.pdf` (the plan submitted for Sprint 3). This file mirrors it so the repo uses the same IDs. Status column checked against the repo on 2026-11-28; `[____]` means there is no evidence in the repo either way.

## Sprint goals
1. Better data source: decide whether a different earnings-call API (or a better plan on earningscalls.dev) fits better, and add a permanent company identifier (GVKEY).
2. Broader, better-defined analysis: more technology and fintech words, more companies and more years, with a formal definition and equation for every variable.
3. Grounded in research: review published papers that use FinBERT and BERTopic, and check our own FinBERT and BERTopic results before building the Level 0-3 classifier.

## Necessary work units

| ID | Work unit | Priority | Done when | Status (2026-11-28) | Owner |
| --- | --- | --- | --- | --- | --- |
| NLP-09 | Better earnings-call API | High | Comparison table of at least three sources besides earningscalls.dev (coverage, speaker labels, prepared/Q&A split, timestamps, identifiers, price, limits) and a one-paragraph recommendation shared with the team. If we switch, a 10-call test pull runs through the pipeline. | Decided 2026-11-28: stay on earningscalls.dev for now, may switch later; comparison table deferred | Ben |
| NLP-10 | Seeking Alpha evaluation | Medium | Cost, terms (bulk/programmatic download), coverage and format added as a column in the NLP-09 table. | [____] | Ben |
| NLP-11 | Company identifier (GVKEY) | High | Every company has a GVKEY (CIK as backup) in the `companies` table, via WRDS; unmatched tickers listed with the reason. | Not started: no GVKEY or CIK column in `db.py` | Ben |
| NLP-12 | Formal variable definitions | High | Every column in `nlp_call_scores.csv` and `calls_master.csv` has a dictionary entry (name, definition, equation, range, level, source) that matches the code, reviewed with Prof. Glatzer. | Partial: `docs/nlp_variables.md` (commit `49c342c`) defines the text, sentiment and topic variables. Market variables, the Technology Sophistication Score and the Prof. Glatzer review are not done. Note: the plan appendix's entropy formula is unnormalized; the code divides by ln K (range 0-1) | Ben |
| NLP-13 | Expanded fintech and technology dictionary | High | Categorized term list (generative AI/LLMs, AI agents, crypto/blockchain, other fintech, with false-hit exclusions) in `config.yaml`; every sentence carries a category flag; >= 90% of 100 random hits are real technology mentions. | Not started: `config.yaml` has one uncategorized AI list (POT-02, Sprint 2) | Ben |
| NLP-14 | More companies and a longer horizon | High | Target (top 50 S&P 500, 2018-2026) in the coverage report with missing quarters flagged; NLP stages re-run on it. Estimate API requests first. | Configured 2026-11-28: top 50 by market cap (Berkshire replaced by Disney), 2020-01-01 start because the earningscalls.dev archive begins in 2020; pull not run yet. Ranking: `docs/sample/top50_sp500_2026-11-28.csv` | Ben |
| NLP-15 | Literature review: FinBERT and BERTopic | Medium | Annotated bibliography of at least 8 papers (data, variables, methods, validation, findings) with a note on what to adopt. | [____] | Ben |
| NLP-16 | Unity / AWS follow-up | Medium | A test job runs FinBERT on Unity and writes to project storage, or a written decision on AWS is recorded. | Decision recorded: AWS instead of Unity (`decisions.md`, 2026-11-18). Service, account, budget and reason still `[____]`; no test job run | Ben |
| NLP-17 | Check FinBERT | High | 100-200 hand-labeled sentences (positive/negative/neutral); accuracy, macro-F1 and confusion matrix vs FinBERT; keep-or-fine-tune decision. | Tooling built 2026-11-30 (`python -m ecnlp.model_checks finbert sample/score/finetune`, `src/ecnlp/finbert_check.py`, guide in `docs/model_checks.md`). Hand labels and results: [____]. Fine-tune path tested with a fake trainer only | Ben |
| NLP-18 | Check BERTopic | High | Each technology topic has a readable label and top words; 20 sentences per topic checked by hand. | Tooling built 2026-11-30: technology-only BERTopic model (`tech_contexts` corpus), topic label sheet and 20-passage sample per topic, ok/mixed verdicts (`python -m ecnlp.model_checks topics fit/sample/score`, `src/ecnlp/topic_check.py`). Not fit on real data yet; labels and hand check: [____]. Current whole-call model: 56 topics (2026-11-18 run) | Ben |
| NLP-19 | Level 0-3 labeling guide and labels | High | Guide written (0 mention only, 1 plans to use, 2 explains a specific use, 3 implemented with evidence or results); 300-500 technology passages labeled, about 100 double-labeled, Cohen's kappa reported. | Labeler built 2026-11-29 by Fireshoop547 (commit `443c1b5`): `python -m ecnlp.labeling` draws 400 executive passages, labels them with Gemini, makes blind human sheets and reports kappa; guide in `docs/labeling_guide.md`. Labels and kappa: [____] | Ben |
| NLP-20 | Simple classifier | High | SVM or logistic regression predicts Level 0-3; split by call; accuracy and macro-F1 on held-out calls vs a most-common-level baseline. | Classifier built 2026-11-30 (`python -m ecnlp.model_checks levels train`, `src/ecnlp/level_classifier.py`): trains on the NLP-19 labels (human first, then AI), TF-IDF + logistic regression / linear SVM, held-out calls, grouped CV, majority baseline, separate scores on human-labeled passages. Tested on synthetic labels only; real results: [____] | Ben |

## Potential work units

| ID | Work unit | Description | Status (2026-11-28) |
| --- | --- | --- | --- |
| POT-08 | Fine-tuned BERT or FinBERT classifier | Fine-tune on the NLP-19 labels, compare with NLP-20, keep the better model. Needs a GPU (now AWS). | Not started |
| POT-09 | Technology Sophistication Score | Score every technology passage with the selected classifier; TSS = mean Level per call (definition in NLP-12). | Not started |
| POT-10 | Hand-off to Prof. Glatzer | Call-level scores joined to market data. | Not started |
| POT-11 | Event windows and first regression | Event returns and abnormal volume for every scored call, then a baseline regression of returns on AI sentiment and AI density. | Partial: event returns for all 166 calls (2026-11-18); summary statistics and descriptive correlations with returns (`pipeline summary`, commit `49c342c`). No regression yet |

## Order of work (from the plan)
API decision (NLP-09, NLP-10) and expanded dictionary (NLP-13) before the large pull (NLP-14), so calls are pulled once and new terms are flagged in one pass. Model path: NLP-17 and NLP-18 -> NLP-19 labels -> NLP-20 -> POT-08 -> POT-09 -> POT-10.

## Work done in the sprint outside these units
- Returns for all tickers: `market`, `events`, `export` re-run 2026-11-18; 166 of 166 calls have `car_mkt_0_1` (feeds POT-11).
- NLP stages re-run on the current sample 2026-11-18 (163 calls, 56 topics).
- Run logs now record Python, package versions and model revisions (`src/ecnlp/runinfo.py`, commit `49c342c`).
- Summary statistics and figures (`src/ecnlp/summary_stats.py`, `data/processed/summary/`, commit `49c342c`). 26 tests pass.
- 2026-11-30: model-check tooling for NLP-17, NLP-18 and NLP-20 (`src/ecnlp/model_checks.py`, `docs/model_checks.md`); NLP-20 reads the NLP-19 labels from `ecnlp.labeling`. 47 tests pass.

## ID changes from the earlier draft
The earlier repo draft (2026-11-11) used different IDs. Mapping: old NLP-03 Unity -> NLP-16; old NLP-05 sample -> NLP-14 (larger target); old NLP-07 summary statistics -> done 2026-11-18, no new ID; old NLP-08 evaluation -> NLP-17, NLP-20; old NLP-09 model write-ups -> NLP-15; old NLP-10 labels -> NLP-19; old NLP-11 baseline -> NLP-20; old POT-05 Seeking Alpha -> NLP-10. Old POT-08 (non-AI control group) is not the new POT-08 (fine-tuned classifier); the control group is now part of NLP-14 via `include_non_ai_calls: true`.
