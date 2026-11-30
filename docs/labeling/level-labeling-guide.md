# Technology Level Labeling Guide (NLP-19)

Version 0.1 (draft, 2026-11-28). Team GPT Gains. Change the version number and add a line to the change log (Section 9) every time a rule changes, so labels can be traced to the rules they were made under.

## 1. What you are labeling and why

Each item is one **technology passage** from an earnings call: one sentence that contains a term from our technology dictionary (NLP-13), with one sentence before and one after from the same speaker turn. You give it one **Level from 0 to 3** that says how concrete the company's technology talk is:

| Level | Name | Short test |
| --- | --- | --- |
| 0 | Mention only | The technology is named, but nothing says what the company does with it. |
| 1 | Plans to use | The company says it will, intends to, is exploring, or is investing to use the technology, without describing a specific use that is already happening. |
| 2 | Explains a specific use | The passage says what the technology does or is used for: a task, a process, a product feature, a customer problem. |
| 3 | Implemented with evidence or results | The use is described as already in place **and** the passage gives evidence: a number, a named customer or deployment, or a measured effect. |

Your labels are used for two things, so consistency matters more than speed:
1. **The Technology Sophistication Score (TSS, POT-09)** is the mean Level of a call's passages. It is our measure of buzzword (low) versus substance (high).
2. **Our own classifier (NLP-20, later POT-08)** is trained and tested on these labels. If two labelers would give the same passage different Levels, the model cannot learn it.

## 2. Ground rules

1. **Label what the text says, not what you know.** If you know Microsoft's Copilot is a real product but the passage only says "Copilot continues to see strong momentum", it is a 0. Don't look the company up.
2. **Give the highest Level the passage fully supports.** Go down the decision steps in Section 3 and stop at the first one that is true.
3. **Use the context sentences.** The middle sentence (`sentence`) holds the dictionary hit. The sentences before and after (`context_text`) count as part of the passage. If the use is explained in the next sentence, the passage is a 2.
4. **The technology must be the thing being described.** If a number in the passage measures something else (total revenue, total capex, EPS), it is not evidence about the technology. See rule 6.3.
5. **Don't look at FinBERT scores, topics or another labeler's labels** while labeling. They are in other files; keep them closed.
6. **When unsure, write it down.** Put your best Level, set `confidence` to `low` and say why in `notes`. Low-confidence items get discussed; that is how the rules improve.
7. **About 30-60 seconds per passage** is normal [estimate; replace with our measured time after the calibration round]. If one takes several minutes, mark it low confidence and move on.

## 3. Decision steps

Stop at the first "yes".

1. **Is the dictionary hit a real technology mention?** No (a false hit, such as "agents" meaning sales agents) -> set `is_tech = 0`, leave `level` empty, go to the next passage.
2. **Does the passage say the use is already in place, and give evidence?** Evidence = a number about the technology's use or effect, a named customer, partner or deployment where it runs, or a measured outcome. Yes -> **3**.
3. **Does the passage say what the technology does or what it is used for** (a specific task, process, feature or problem), whether current or described as underway? Yes -> **2**.
4. **Does the passage state a plan, intention, exploration, pilot to come, or investment aimed at using the technology?** Yes -> **1**.
5. Otherwise -> **0**.

Two quick checks before you move on:
- A **3** must also pass the Level 2 test: you can say what the technology is used for. "AI revenue grew 40%" with no use described is a calibration case (Section 6.4), not an automatic 3.
- A **2** in the future tense ("we will use AI to route claims") is still a **1**: specific plans are plans. Note "specific plan" in `notes`; these may get their own code later.

## 4. Level definitions with examples from our transcripts

All examples are real sentences from our database (`sentence_id` in brackets, so they can be checked). The Levels shown are the guide's proposed labels, to be confirmed in the calibration round.

### Level 0: mention only

The technology is named as a theme, trend, market or priority, with no use described.

- [20595-2-5] NVDA 2026-02: "The transition to accelerated computing and the infusion of AI across existing hyperscale workloads continue to fuel our growth." AI as a demand trend; no use by anyone is described.
- [191269-12-2] META 2021-10: "But also in FRL, we've got a lot of priorities in advertising, AI, commerce, privacy." A list of priorities.
- [13801-2-141] CRWD 2025-12: "We're using AI to revolutionize cybersecurity." Present tense, but no task is named. A vague "we use AI" claim is a 0. This is exactly the buzzword talk the project is trying to measure.
- [210734-2-75] V 2021-01: "We think of the crypto market in 2 segments." Talk about a market.
- [14602-4-7] ORCL 2025-12: "AI models reasoning on private data will be an even larger and more valuable business." A forecast about a market, not a plan of action.

### Level 1: plans to use

Intentions, exploration, future launches, acquisitions or spending meant to build or adopt the technology, without a current specific use.

- [56211-2-39] META 2025-01: "We're planning to fund all of this by, at the same time, investing aggressively in initiatives that use these AI advances to increase revenue growth." Planned investment; "increase revenue growth" is a goal, not a use.
- [110144-18-163] PANW 2023-08: "...we're looking at all new technologies to see how they're going to impact our customers ... whether it's quantum, whether it's AI..." Exploration.
- [227006-3-38] MA 2020-07: "And we are excited about the planned acquisition of Finicity, which advances our open banking strategy here in North America and which we will leverage globally." Planned acquisition.
- [257198-2-12] NVDA 2026-08: "Amazon will also adopt our full physical AI stack, Omniverse, Cosmos, Isaac, and Jason to power its fleet of warehouse robots." A named customer, but future tense, so it is a plan. (Proposed 1 because "will adopt". If the context says the deployment has started, it becomes a 2 or 3.)
- [9068-3-7] AMD 2025-11: "Operating expenses were approximately $2.8 billion, an increase of 42% year-over-year as we continue to invest aggressively in R&D to capitalize on significant AI opportunities..." The numbers measure spending, not the technology's use or effect (rule 6.3). Spending to pursue AI = 1.

### Level 2: explains a specific use

The passage names a task, process, feature or problem the technology handles.

- [247765-3-15] GOOGL 2026-07: "We use Gemini's advanced reasoning to decode the nuances of longer, more detailed queries." Specific use: understanding long search queries.
- [247227-52-15] UNH 2026-07: "And then the scheduling, which Krista talked about, we're using AI to make sure that people get access to specialist care in a timely fashion." Specific use: scheduling specialist care.
- [30885-22-2] AMAT 2026-05: "So we're also driving service innovations with AI-enabled applications, predictive models to improve wafer fab output, yield and cost." Specific use: predictive models for fab yield.
- [86532-2-85] V 2024-04: "Powered by AI-based fraud detection models, this new service provides a real-time risk score that can be used to identify fraud on account-to-account payments." A specific product feature. No adoption number or named client, so not a 3.
- [245009-2-17] GOOGL 2020-02: "Verily and Calico are also partnering with industry leaders to use AI and cloud technologies to improve clinical trials, research and drug development." A specific application area (clinical trials) by named subsidiaries, with no results.

### Level 3: implemented with evidence or results

The use is in place, and the passage gives a number, a named customer or deployment, or a measured effect.

- [85755-2-80] MSFT 2024-04: "Features like LinkedIn AI-assisted messages are seeing a 40% higher acceptance rate and accepted over 10% faster by job seekers..." A named feature with measured effects.
- [247227-52-9] UNH 2026-07: "If something is not approved, we have a human look at that, but 96% first pass approval using AI, making the system simpler, better, faster..." A process in use with a measured rate.
- [246206-26-20] BAC 2020-01: "Another example is checks written since Zelle became really pushed out there about 2 years ago has started dropping 10% per year." A fintech product in use with a measured effect.
- [233-2-65] V 2025-07: "We recently expanded our capabilities by adding a euro-backed stablecoin, EURC, and through a partnership with Paxos, 2 additional regulated stablecoins, USDG and PYUSD." Implemented, with named partners and products.
- [59790-2-9] NVDA 2024-11: "The H200 delivers up to 2x faster inference performance and up to 50% improved TCO." A shipping product with measured performance. For companies that sell the technology, product performance and adoption numbers count as evidence.
- [260393-3-70] META 2026-10: "Meta One is rolling out gradually with more than 50 features across Instagram, Facebook and WhatsApp, including Meta Business Agent and Meta AI and has surpassed 15 million subscriptions and trials to date." A product in market with an adoption number.

## 5. Extra fields to fill in

| Column | Values | Meaning |
| --- | --- | --- |
| `is_tech` | 1 / 0 | 0 = the dictionary hit is not a technology mention (false hit). Leave `level` empty. |
| `level` | 0, 1, 2, 3 | Section 3. |
| `about` | `own`, `customer`, `market` | Whose technology use is described: the speaking company's own operations or products (`own`), a named or described customer or partner (`customer`), or the industry, economy or market in general (`market`). A vendor describing its own product is `own`. |
| `confidence` | `high`, `low` | Low = you would not be surprised if another labeler chose differently. |
| `notes` | free text | Required when `confidence = low`. Say which two Levels you were between and why. |
| `labeler` | initials | |

`about` lets us test later whether TSS should only count `own` passages. It does not change the Level rules.

## 6. Edge cases and rulings

### 6.1 Analyst questions
Analysts don't implement anything, so their questions mostly score 0 and would pull TSS down for calls with many questions. **Proposed:** the labeling sample draws executive passages only (`speaker_type = executive`); analyst passages are out of scope for TSS. [team to confirm]. If an analyst passage does show up, label it normally and put `analyst` in `notes`.

### 6.2 Vendors versus adopters
NVDA, AMD, MSFT and others sell the technology. Their product descriptions count as `own` use: a product feature explained = 2, a feature with performance or adoption numbers = 3. Pure demand talk ("demand for AI is accelerating") stays 0.

### 6.3 Numbers that are not about the technology
Total revenue, EPS, total capex, operating expenses or market sizes do not make a passage a 3, even when "AI" is in the sentence. Rate the rest of the passage.
- [16183-3-4] MSFT 2026-01: "Earnings per share was $4.14, an increase of 24% ... when adjusted for the impact from our investment in OpenAI." The number is EPS; OpenAI appears as an accounting item. Proposed 0.
- [247150-15-7] MS 2026-07 and [247078-57-0] JPM 2026-07: forecasts of total AI compute or capex in trillions of dollars. Market talk = 0, `about = market`.

### 6.4 Calibration cases (decide as a team in round 1)
The guide does not settle these yet. The proposed Level is a starting point for discussion.

| sentence_id | Passage (shortened) | Proposed | Question |
| --- | --- | --- | --- |
| 16341-2-41 | V 2026-01: "Our agentic solutions are live in the U.S. and CEMEA and we are initiating pilot programs in Asia Pacific and Europe." | 3 | Does "live in named regions" count as evidence, or is it a 2 because no use or result is given? |
| 123272-3-24 | PLTR 2023-05: "At a major insurance company, we deployed a prerelease version of AIP and, in a few days, built a collaborative AI agent to automate claims processing." | 3 | The customer is unnamed. Is "in a few days" a result? |
| 262513-3-21 | PLTR 2026-11: "...we closed $6.114 billion of U.S. commercial TCV bookings, a 62% increase ... highlighting the accelerating demand for AI that creates real operational value..." | 0 or 3 | Total bookings with an AI link claimed (rule 6.3 says 0), but Palantir's commercial business is largely its AI platform. |
| 16182-24-3 | TSLA 2026-01: "And this helps our strategy for the AI too because you can learn from how humans do these tasks..." | 2 | Robotics and autonomy are outside the dictionary (decision 2026-11-28, [team to confirm]). Label as AI or set `is_tech = 0`? |
| 18253-2-46 | CSCO 2026-02: "...we announced plans to form a joint venture with AMD and HUMAIN to deliver up to 1 gigawatt of AI infrastructure by 2030." | 1 | Named partners and a number, but it is a plan. Proposed rule: future tense caps a passage at 1 regardless of numbers. |

Write the team's ruling for each case in Section 9 and move it into Sections 4 or 6.

### 6.5 Several technologies in one passage
Give one Level for the passage, based on the most concrete technology statement in it. The categories are already stored by the dictionary; you don't need to split them.

### 6.6 Repeated boilerplate
Some companies repeat the same sentence every quarter (PLTR's bookings sentence appears in several calls). Label each occurrence the same way. If you notice a repeat, put `repeat` in `notes`.

## 7. Process

1. **Sample.** A script draws executive passages from the full 50-company sample, stratified by category (all five, including crypto_blockchain and fintech_other, which are rare) and spread across companies and years. It avoids overlapping passages from the same speaker turn. Target 300-500 passages (decision 2026-10-28). Script: `python scripts/level_label_sample.py` writes `data/labels/nlp19_label_sheet.xlsx` (500 passages, 100 per category, shuffled, IDs L001-L500) and `data/labels/nlp19_sample_key.csv` (`sentence_id`, `call_id`, stratum, `sample_weight` for reweighting to the population). Agreement: `python scripts/level_label_sample.py --compare A B [--first 30]`.
2. **Calibration round.** Both labelers label the same 30 passages separately, then meet, compare, and rule on every disagreement and every case in Section 6.4. Update this guide (version 0.2) before going further.
3. **Main labeling.** Split the rest between labelers. About 100 passages are labeled by both, mixed in without telling either labeler which ones they are.
4. **Agreement.** Compute Cohen's kappa (quadratic-weighted, since the Levels are ordered) and plain percent agreement on the double-labeled set. Target: weighted kappa >= [0.6, team to confirm]. If agreement is below target, find where labelers differ, fix the rules, and re-label the affected passages.
5. **Resolution.** Disagreements on the double-labeled set are settled by discussion. The final label goes in `level_final`, and both original labels are kept.
6. **Train/test split for NLP-20.** Split by `call_id`, never by passage, so a call's passages are all in train or all in test. This step is not part of labeling, but it is why `call_id` must stay in the file.

## 8. File format

One row per passage. The sampling script fills in the first block; labelers fill in the second.

| Filled by the script | Filled by labelers |
| --- | --- |
| `sentence_id`, `call_id`, `ticker`, `call_date_et`, `section`, `speaker_type`, `tech_categories`, `tech_terms`, `sentence`, `context_text` | `is_tech`, `level`, `about`, `confidence`, `notes`, `labeler` |

Keep `sentence_id` and `call_id` exactly as they come; labels are joined back to the data on them. `data/` is gitignored, so keep a backup copy of the label files outside the repo's `data/` folder [location ____].

## 9. Change log and rulings

| Version | Date | Change |
| --- | --- | --- |
| 0.1 | 2026-11-28 | First draft: Levels, decision steps, examples, edge cases, process. |
