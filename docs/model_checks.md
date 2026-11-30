# Sprint 3 model checks: how to run them and how to label

Covers NLP-17 (check FinBERT), NLP-18 (check BERTopic) and NLP-20 (simple Level 0-3 classifier). NLP-19, the Level 0-3 labels NLP-20 trains on, is done with `python -m ecnlp.labeling` (Gemini labeler plus blind human sheets; rules in [`labeling_guide.md`](labeling_guide.md)). The code is in `src/ecnlp/finbert_check.py`, `topic_check.py`, `level_classifier.py` and `evaluation.py`, the command is `python -m ecnlp.model_checks`, and the settings are under `nlp.finbert_check`, `nlp.topic_check` and `nlp.level_classifier` in `config.yaml`.

Run everything from the repo root with the venv active, after `python -m ecnlp.pipeline nlp`. Each `sample` command writes a CSV to `data/checks/` and refuses to overwrite one that exists, so hand labels are never lost. Each `score` or `train` command writes a Markdown report, a JSON file and CSVs to `data/processed/evaluation/`. The draws use fixed seeds, so the same database gives the same sample.

Open the CSVs in Excel or Google Sheets, fill in the blank columns only, and save as CSV. Keep the `sentence_id` and `call_id` columns unchanged, because the scores join on them.

## NLP-17: check FinBERT

```
python -m ecnlp.model_checks finbert sample     # data/checks/nlp17_finbert_sample.csv
python -m ecnlp.model_checks finbert score      # data/processed/evaluation/nlp17_finbert_report.md
python -m ecnlp.model_checks finbert finetune   # only if the report says "fine-tune"; needs a GPU
```

**The sample:** 150 sentences that FinBERT already scored, half with an NLP-13 technology term and half without, at most 3 per call. FinBERT's answer is not in the file, so whoever labels is blind to it.

**Labeling (`label` column):** write `positive`, `negative` or `neutral` (or `pos`, `neg`, `neu`). Label the tone the sentence expresses about the company's business or outlook, from an investor's point of view:

| Label | Use when | Example |
| --- | --- | --- |
| positive | good news, growth, beats, confident outlook, improvement | "Data center revenue grew 40% year over year." |
| negative | decline, miss, headwind, risk that is materializing, cut | "Margins were pressured by higher input costs." |
| neutral | facts without a direction, procedure, questions, plans with no stated effect | "We will update you on the next call." |

- Judge the sentence alone. Do not use what you know about the company's results.
- A question from an analyst is neutral unless it states good or bad news itself.
- If you can't decide between two labels, pick neutral and write why in `note`.
- **Second annotator:** a second person fills `label_2` on at least 30 rows without looking at `label`. The report gives Cohen's kappa for those rows.

**What the report gives:**
- FinBERT's accuracy and macro-F1, with 95% intervals that resample whole calls.
- The same scores for the tech and non-tech halves.
- An always-the-most-common-label baseline.
- The confusion matrix, per-class precision and recall, and the list of disagreements (`nlp17_errors.csv`).
- **The decision:** keep FinBERT if macro-F1 ≥ `nlp.finbert_check.min_macro_f1` (0.70 by default, team to confirm), otherwise fine-tune.

**Fine-tuning:** the hand-labeled sentences are the only test set, so a model fine-tuned on all of them can't be scored on them. `finetune` uses 5-fold cross-validation grouped by call instead: each fold fine-tunes FinBERT on the other calls' labels and predicts its own. It then compares the result with FinBERT on the same sentences (macro-F1 and McNemar's test). Finally it fine-tunes on every label and saves the model to `data/models/finbert-finetuned`. To score with it, set `nlp.sentiment.model` to that path and rerun `pipeline sentiment`. This step was written and tested with a fake trainer only. The real Hugging Face run has not been tried.

## NLP-18: check BERTopic

```
python -m ecnlp.model_checks topics fit                        # technology-only model (corpus tech_contexts)
python -m ecnlp.model_checks topics sample                     # labels + 20 passages per topic
python -m ecnlp.model_checks topics score
python -m ecnlp.model_checks topics sample --corpus sentences  # same check on the whole-call model
```

**Why a second model:** the whole-call model (56 topics on 2026-11-18) is fit on every sentence, so technology talk ends up in a few broad topics. `topics fit` fits BERTopic only on technology passages: every NLP-13 sentence plus one sentence of context. It uses its own settings under `nlp.topic_check.tech_model`, with a smaller `min_topic_size` and "ai" and "technology" as stop words, so it can separate themes like AI in customer service, AI chips and digital payments. It is stored as corpus `tech_contexts` and does not change the call-level topic variables. Use `--corpus sentences` to check the existing model instead. There, a topic counts as technology when at least 25% of its sentences carry a technology term.

**Step 1: name each topic.** In `nlp18_<corpus>_topic_labels.csv`, each technology topic has its size, top words, main NLP-13 categories and an automatic label made from the top words. Replace `label` with a readable name, e.g. "AI in customer service" or "Supply-chain automation". The report lists topics still on their automatic label.

**Step 2: check 20 passages per topic.** In `nlp18_<corpus>_topic_sample.csv`:
- `fits_topic`: 1 if the passage is about the topic's label, 0 if not.
- `is_tech`: 1 if it is real technology talk, 0 for a false hit such as "travel agents".

**What the report gives:** per topic, the share of passages that fit and the share that are real technology. A topic is "ok" at ≥ 70% fit (`min_fit`) and "mixed" otherwise. The report also gives topic diversity (unique share of the top-10 words) and, for mixed topics, which setting to change:
- Lower `min_topic_size` to split broad topics.
- Add filler words to `extra_stop_words`.
- Set `nr_topics` to merge near-duplicates.

After changing a setting, refit, re-sample (rename the old CSVs first) and re-check.

## NLP-20: the Level 0-3 classifier

```
python -m ecnlp.labeling sample              # NLP-19 (see README and labeling_guide.md)
python -m ecnlp.labeling llm
python -m ecnlp.labeling sheets              # then two people fill human_labels_A.xlsx / _B.xlsx
python -m ecnlp.labeling agree               # kappa between labelers
python -m ecnlp.model_checks levels train    # data/processed/evaluation/nlp20_level_classifier.md
```

**The labels come from the NLP-19 labeling workflow** (`python -m ecnlp.labeling`, see the README). The one guide for Level 0-3 is [`docs/labeling_guide.md`](labeling_guide.md): it labels the whole passage (the technology sentence with one sentence of context), adds X for keyword hits that are not technology, and has the rules for hard cases. The Gemini labeler and the human labelers both use it.

**Which labels it uses:** `levels train` reads the NLP-19 files in `data/labels/`: `passages.csv`, `llm_labels.csv` (the latest AI label under the current guide) and the two human sheets.
- **One label per passage:** the first source in `nlp.level_classifier.label_priority` that has one. The default order is human_A, then human_B, then the AI.
- **X is left out:** passages labeled X (not technology) are dropped.
- **Your own file:** to train on a different labeled CSV, pass `--file path.csv`. It needs `passage_id` (or `sentence_id`), `call_id`, `passage` and `level` columns. `python -m ecnlp.labeling export` writes the NLP-19 labels in this format to `data/checks/nlp19_level_labels.csv` (`level` = labeler A where filled in, else the AI; `level_2` = labeler B on A's rows; `level_source` says which).
- While every label is an AI label, the classifier's score measures agreement with Gemini, not with people; the result to report is the one after the human sheets are filled in.

**The classifier:** TF-IDF on words and two-word phrases, with logistic regression and with a linear SVM (both class-balanced).
- **Split by call:** about 20% of calls are held out as the test set, and no passage from those calls is used for training.
- **Model choice:** 5-fold cross-validation grouped by call, on the training calls only.
- **The report:** accuracy and macro-F1 on the held-out calls for both models and for the always-the-most-common-level baseline, with 95% intervals that resample calls. It repeats the scores for the human-labeled held-out passages alone (when there are at least 10), because the AI labels are not ground truth. It also gives the confusion matrix and McNemar's test against the baseline.
- **The final model:** the chosen model is refit on every label and saved to `data/models/level_classifier.joblib`.
- **Agreement between labelers** (Cohen's kappa) comes from `python -m ecnlp.labeling agree`.
