# Sprint 3 model checks: how to run them and how to label

Covers NLP-17 (check FinBERT), NLP-18 (check BERTopic) and NLP-20 (simple Level 0-3 classifier), plus the NLP-19 labeling sample that NLP-20 needs. The code is in `src/ecnlp/finbert_check.py`, `topic_check.py`, `level_classifier.py` and `evaluation.py`, the command is `python -m ecnlp.model_checks`, and the settings are under `nlp.finbert_check`, `nlp.topic_check` and `nlp.level_classifier` in `config.yaml`.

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

## NLP-19 / NLP-20: Level 0-3 labels and the classifier

```
python -m ecnlp.model_checks levels sample   # data/checks/nlp19_level_labels.csv (400 passages)
python -m ecnlp.model_checks levels train    # data/processed/evaluation/nlp20_level_classifier.md
```

**The sample:** technology passages (the NLP-13 sentence in `sentence`, with one sentence of context in `passage`), at most 3 per call. It includes at least 40 per technology category, so crypto, fintech and AI-agent passages are labeled too.

**Labeling (`level` column, 0-3), about the technology in the `sentence`:**

| Level | Meaning | Example |
| --- | --- | --- |
| 0 | Mention only: the word appears, with no plan or use | "AI is a big theme across the industry." |
| 1 | Plans to use: intent, exploring, investing, piloting with no result | "We are exploring generative AI for our service teams." |
| 2 | Explains a specific use: what it does and where, but no result | "We use machine learning to route customer calls to the right agent." |
| 3 | Implemented with evidence or results: numbers, outcomes or scale | "Our AI forecasting cut inventory by 8% across 40 warehouses." |

- If two levels fit, take the lower one unless the higher one's evidence is stated in the passage.
- **Second annotator:** a second person fills `level_2` on about 100 passages without looking at `level`. The report gives Cohen's kappa for those rows.

**The classifier:** TF-IDF on words and two-word phrases, with logistic regression and with a linear SVM (both class-balanced).
- **Split by call:** about 20% of calls are held out as the test set, and no passage from those calls is used for training.
- **Model choice:** 5-fold cross-validation grouped by call, on the training calls only.
- **The report:** accuracy and macro-F1 on the held-out calls for both models and for the always-the-most-common-level baseline, with 95% intervals that resample calls. It also gives the confusion matrix, McNemar's test against the baseline and Cohen's kappa.
- **The final model:** the chosen model is refit on every label and saved to `data/models/level_classifier.joblib`.
