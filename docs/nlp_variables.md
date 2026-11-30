# NLP Variable Definitions

Team GPT Gains. Formal definitions of every variable in `nlp_call_scores.csv` and `calls_master.csv` (NLP-12): text, sentiment, topic, call metadata, company, market reaction and the planned Technology Sophistication Score, with the formula and the code that computes each one.

Settings quoted below are the current values in `config.yaml`. If a setting changes, the variable changes with it, so cite the config value when reporting results.

Every entry gives name, definition (with equation), unit or range, level (sentence, call, company or topic: what one value describes) and source file. Source files are in `src/ecnlp/`.

## 1. Notation and units of analysis

| Symbol | Meaning |
| --- | --- |
| $c$ | an earnings call (`call_id`) |
| $s$ | a sentence (`sentence_id` = `<segment_id>-<sentence index>`) |
| $S_c$ | the analysis sentences of call $c$ (defined below) |
| $\mathbb{1}[\cdot]$ | indicator: 1 if the condition holds, else 0 |
| $\lvert A \rvert$ | number of elements in set $A$ |

**Segment (speaker turn).** One uninterrupted turn by one speaker, as returned by earningscalls.dev, with `speaker_type` in {executive, analyst, operator, shareholder, unknown}.

**Section.** Each turn is labeled `prepared_remarks` or `qa`. Q&A begins at the first analyst turn that comes after an executive has spoken (first shareholder turn if there are no analysts), and the operator turn just before it is also Q&A (`cleaning.assign_sections`).

**Sentence.** Cleaned turn text (Unicode-normalized, transcription notes removed) split with a rule-based splitter that handles abbreviations, decimals and initials (`cleaning.split_sentences`). Operator turns are dropped before splitting (`drop_operator_segments: true`).

**Word count.** $w(x)$ = number of tokens in text $x$ matching the regular expression `\b[\w'$%.-]+\b` (`cleaning.word_count`).

**Boilerplate.** $b(s) = 1$ if sentence $s$ matches the safe-harbor pattern (forward-looking statements, safe harbor, "actual results may differ materially", non-GAAP reconciliation, "this call is being recorded", Form 10-K/10-Q, etc.; `cleaning.is_boilerplate`).

**Technology dictionary (NLP-13).** `cleaning.tech_terms` in `config.yaml` groups regular-expression terms into categories $k \in K_{\text{tech}}$ = {`ai_general`, `genai_llm`, `ai_agents`, `crypto_blockchain`, `fintech_other`} (`cleaning.build_tech_matcher`). Terms match on word boundaries, either case-sensitive (`AI`, `ML`, `LLM(s)`, `Gemini`, `Apple Pay`, ...) or case-insensitive (artificial intelligence, inference, generative ai, agentic, blockchain, stablecoin, fintech, ...); `config.yaml` holds the full list. Two rules limit false hits:
- *Context terms.* A `needs_context` term (bare "agent(s)") counts only if the same sentence has a direct term from some category.
- *Exclusions.* A hit inside one of its category's `exclude` phrases is dropped ("sales agents", "insurance agents", "wallet share", ...).

The category flag is $t_k(s) = 1$ if sentence $s$ has at least one counted hit in category $k$. A sentence can be in several categories.

| Variable | Definition | Range | Level | Source |
| --- | --- | --- | --- | --- |
| `tech_categories` | Categories with $t_k(s)=1$, pipe-separated in `config.yaml` order | text | sentence | `cleaning.py` (`build_tech_matcher`), `prepare.py` |
| `tech_terms` | Matched terms across all categories, pipe-separated (case-insensitive terms lower-cased) | text | sentence | `cleaning.py` (`build_tech_matcher`), `prepare.py` |
| `has_tech_term` | $t(s) = \max_k t_k(s)$ | 0/1 | sentence | `cleaning.py` (`build_tech_matcher`), `prepare.py` |

**AI term flag.** $a(s) = \max_{k \in K_{\text{AI}}} t_k(s)$ with $K_{\text{AI}}$ = `cleaning.ai_categories` = {`ai_general`, `genai_llm`, `ai_agents`}. The matched AI terms are stored pipe-separated in `ai_terms`. From 2026-11-28 the AI list is wider than the POT-02 list it replaced (it adds inference, Gemini, Llama, OpenAI, foundation/frontier models and context-dependent "agents"): 8,305 AI sentences in the current sample versus 7,207 before, with no sentence losing its flag. Results from before and after the change are not directly comparable.

Precision check: `scripts/tech_precision_sample.py` draws 100 random hits plus 25 per category to `data/checks/nlp13_precision_sample.csv` for hand-checking (target: at least 90% real technology mentions).

**Analysis sentences.** Sentiment uses
$$S_c = \{\, s \in c : b(s) = 0,\ w(s) \ge 3 \,\}$$
(`nlp.sentiment.min_words: 3`). The topic model uses a stricter set with $w(s) \ge 8$ (`nlp.topics.min_words: 8`), written $S^{T}_c$, because short sentences make noisy topics.

**AI context (AI mention unit).** For each sentence $s$ with $a(s)=1$ and $b(s)=0$, the AI context $x_s$ is $s$ joined with up to $k$ sentences before and after it **from the same speaker turn**, with $k$ = `context_window` = 1 (`exports.build_ai_contexts`). Neighbors are not filtered for boilerplate or length. The context is keyed by the `sentence_id` of the AI sentence. $A_c$ denotes the set of AI contexts in call $c$.

## 2. Call-level text and AI-intensity variables

Source: `calls` table, `data/processed/calls_master.csv` and `nlp_call_scores.csv`.

| Variable | Definition | Range | Level | Source |
| --- | --- | --- | --- | --- |
| `mentions_ai` | 1 if the call matched the earningscalls.dev full-text search `ai_query` (`"artificial intelligence" OR AI OR "machine learning" OR "generative AI" OR GenAI OR LLM OR "large language model" OR agentic`), else 0. Set by the API when the call is downloaded, not by our own keyword list. The sample keeps both kinds of calls (`include_non_ai_calls: true` in `config.yaml`): calls with `mentions_ai = 0` form the non-AI comparison group. | 0/1 | call | `transcripts.py` |
| `n_sentences` | Number of sentences in non-operator turns, **including** boilerplate. | count | call | `prepare.py`, `transcripts.py` |
| `n_words_ex_operator` | $\sum_{g} w(g)$ over all non-operator turns $g$ of the call. | count | call | `prepare.py`, `transcripts.py` |
| `n_ai_sentences` | $\sum_{s \in c} a(s)\,(1 - b(s))$: non-boilerplate sentences with an AI term. Not filtered by length. | count | call | `prepare.py`, `transcripts.py` |
| `n_tech_sentences` | $\sum_{s \in c} t(s)\,(1 - b(s))$: non-boilerplate sentences with a term from any technology category. | count | call | `prepare.py`, `transcripts.py` |
| `ai_sentences_per_1000_words` | $\dfrac{\texttt{n\_ai\_sentences}}{\texttt{n\_words\_ex\_operator}} \times 1000$; missing if the denominator is 0. AI intensity, comparable across calls of different length. | $\ge 0$ | call | `exports.py`, `nlp_scores.py` |

## 3. FinBERT sentiment

### 3.1 Model

Model: `ProsusAI/finbert` (BERT-base further trained on Financial PhraseBank), used as-is, with no fine-tuning on our data. Text is tokenized and truncated to 256 tokens (`max_length`). For a unit of text $x$ (a sentence or an AI context), FinBERT outputs logits $z_j(x)$ for $j \in \{\text{pos}, \text{neg}, \text{neu}\}$, converted with softmax:

$$p_j(x) = \frac{e^{z_j(x)}}{\sum_{j'} e^{z_{j'}(x)}}, \qquad p_{\text{pos}} + p_{\text{neg}} + p_{\text{neu}} = 1$$

### 3.2 Unit-level variables

Source: `sentiment` table; sentence rows also in `nlp_sentence_scores.parquet`.

| Variable | Definition | Range | Level | Source |
| --- | --- | --- | --- | --- |
| `p_positive`, `p_negative`, `p_neutral` | $p_{\text{pos}}(x)$, $p_{\text{neg}}(x)$, $p_{\text{neu}}(x)$ | $[0, 1]$, sum to 1 | sentence or AI context | `sentiment.py` |
| `label` | $\ell(x) = \arg\max_j p_j(x)$, one of positive / negative / neutral | category | sentence or AI context | `sentiment.py` |
| `score` | $\sigma(x) = p_{\text{pos}}(x) - p_{\text{neg}}(x) \in [-1, 1]$ | $[-1, 1]$ | sentence or AI context | `sentiment.py` |

Two unit types are scored: `sentence` (every $s \in S_c$) and `ai_context` (every $x \in A_c$).

### 3.3 Call-level sentiment variables

Source: `nlp_call_scores.csv`. Let $U$ be a set of scored units in call $c$ (a "slice", defined below). With $N = \lvert U \rvert$, $N^{+} = \sum_{x \in U} \mathbb{1}[\ell(x) = \text{positive}]$ and $N^{-} = \sum_{x \in U} \mathbb{1}[\ell(x) = \text{negative}]$:

| Variable | Formula | Range | Level | Source |
| --- | --- | --- | --- | --- |
| `sent_<slice>_n` | $N$ | count | call | `nlp_scores.py` |
| `sent_<slice>_mean` | $\dfrac{1}{N} \sum_{x \in U} \sigma(x)$ | $[-1, 1]$ | call | `nlp_scores.py` |
| `sent_<slice>_net_tone` | $\dfrac{N^{+} - N^{-}}{N^{+} + N^{-}}$, missing if $N^{+} + N^{-} = 0$ | $[-1, 1]$ | call | `nlp_scores.py` |
| `sent_<slice>_pct_pos` | $N^{+} / N$ (denominator includes neutral units) | $[0, 1]$ | call | `nlp_scores.py` |
| `sent_<slice>_pct_neg` | $N^{-} / N$ | $[0, 1]$ | call | `nlp_scores.py` |
| `sent_ai_minus_nonai` | `sent_ai_ctx_mean` $-$ `sent_nonai_mean`: how much more positive AI talk is than the rest of the call | $[-2, 2]$ | call | `nlp_scores.py` |

`_mean` uses the probabilities, so it reflects confidence. `_net_tone` uses only the hard labels and ignores neutral sentences.

**Slices.** All sentence slices are subsets of $S_c$:

| Slice | Units $U$ |
| --- | --- |
| `all` | $S_c$ |
| `prepared` | $s \in S_c$ with section = prepared_remarks |
| `qa` | $s \in S_c$ with section = qa |
| `exec` | $s \in S_c$ spoken by an executive |
| `analyst` | $s \in S_c$ spoken by an analyst |
| `nonai` | $s \in S_c$ with $a(s) = 0$ |
| `ai_ctx` | AI contexts $A_c$ (unit type `ai_context`, not sentences) |

Note that `nonai` can include sentences that sit next to an AI mention and therefore also appear inside an AI context.

**AI tone gap:**
$$\texttt{sent\_ai\_minus\_nonai}_c = \texttt{sent\_ai\_ctx\_mean}_c - \texttt{sent\_nonai\_mean}_c$$
Positive values mean AI talk is more upbeat than the rest of the call. This differences out company- and call-wide tone, so it is the main sentiment variable for the AI question.

## 4. BERTopic topics

### 4.1 Model

One model is fit across all calls in the configured sample (`corpus: sentences`, documents = $\bigcup_c S^{T}_c$), so a topic ID means the same thing for every company and quarter. It is refit from scratch on every run, so topic IDs are not comparable across runs.

1. **Embedding.** Each sentence $s$ is mapped to $e(s) \in \mathbb{R}^{384}$ by `sentence-transformers/all-MiniLM-L6-v2`.
2. **Dimension reduction.** UMAP to 5 dimensions (cosine metric, `n_neighbors = 15`, `min_dist = 0`, seed 42).
3. **Clustering.** HDBSCAN (`min_cluster_size = 150`, excess-of-mass selection). Each cluster is a topic $k \in \{0, 1, \dots, K-1\}$; points in no cluster get $k = -1$ (outlier). With `reduce_outliers: true`, outliers are reassigned to the topic with the most similar embedding, so $k = -1$ is usually rare or absent.
4. **Topic words (class-based TF-IDF).** All sentences in topic $k$ are pooled into one document. For term $t$ (unigrams and bigrams, English plus earnings-call stop words removed):
$$W_{t,k} = \mathrm{tf}_{t,k} \cdot \log\!\left(1 + \frac{\bar{A}}{f_t}\right)$$
where $\mathrm{tf}_{t,k}$ is the frequency of $t$ in topic $k$, $f_t$ is the frequency of $t$ across all topics, and $\bar{A}$ is the average number of words per topic. The 10 terms with the highest $W_{t,k}$ are the topic's top words.

### 4.2 Topic-level and sentence-level variables

Source: `topics` and `topic_assignments` tables; `nlp_topics.csv`.

| Variable | Definition | Range | Level | Source |
| --- | --- | --- | --- | --- |
| `topic_id` | $k(s)$, the topic assigned to sentence $s$ | integer, $-1$ = outlier | sentence | `topics.py` |
| `topic_prob` / `prob` | HDBSCAN membership probability of $s$ in its topic; missing for sentences reassigned from outlier | $[0, 1]$ | sentence | `topics.py` |
| `name` | BERTopic's label: topic ID plus top words | text | topic | `topics.py` |
| `top_words` | top 10 terms by $W_{t,k}$, pipe-separated | text | topic | `topics.py` |
| `n_docs` | number of sentences assigned to topic $k$ | count | topic | `topics.py` |
| `representative_doc` | an example sentence BERTopic picks as typical of the topic | text | topic | `topics.py` |

### 4.3 Call-level topic variables

Source: `nlp_call_scores.csv` (wide) and `nlp_topic_shares.csv` (long, every topic). Let $n_{c,k} = \lvert\{ s \in S^{T}_c : k(s) = k \}\rvert$, including $k = -1$.

| Variable | Formula / definition | Range | Level | Source |
| --- | --- | --- | --- | --- |
| `share` (long file) and `topic_<kk>_share` | $\pi_{c,k} = \dfrac{n_{c,k}}{\sum_{j} n_{c,j}}$, where the sum includes outliers. Wide columns exist for the 20 topics with the largest total $\sum_c n_{c,k}$ (`wide_top_n: 20`); 0 if the call has no sentences in that topic. | $[0, 1]$ | call | `nlp_scores.py` |
| `topic_outlier_share` | $\pi_{c,-1}$; 0 if the call has no outlier sentences | $[0, 1]$ | call | `nlp_scores.py` |
| `topic_n_distinct` | $\lvert\{ k \ge 0 : n_{c,k} > 0 \}\rvert$ | count | call | `nlp_scores.py` |
| `topic_dominant` | $\arg\max_{k \ge 0} n_{c,k}$ (ties go to the lowest topic ID) | topic id | call | `nlp_scores.py` |
| `topic_entropy` | normalized Shannon entropy, defined below | $[0, 1]$ | call | `nlp_scores.py` |

**Topic entropy.** Using shares that exclude outliers,
$$\tilde{\pi}_{c,k} = \frac{n_{c,k}}{\sum_{j \ge 0} n_{c,j}}, \qquad H_c = -\frac{1}{\ln K} \sum_{k \ge 0,\ \tilde{\pi}_{c,k} > 0} \tilde{\pi}_{c,k} \ln \tilde{\pi}_{c,k}$$
where $K$ is the number of distinct non-outlier topics assigned anywhere in the sample ($H_c = 0$ if $K \le 1$). $H_c \in [0, 1]$: 0 means the whole call is one topic, and 1 means the call is spread evenly over all $K$ topics. Normalizing by the model's $K$ rather than the topics a call uses makes a 50/50 split over 2 topics score lower than an even spread over 40.

## 5. Things to keep in mind when using these variables

- **Different sentence sets.** Sentiment uses sentences with 3+ words; topics use 8+ words. Shares and sentiment for the same call are not over identical sentences.
- **Keyword vs API flag.** `mentions_ai` comes from the API's search; `n_ai_sentences` comes from our dictionary. A call can have `mentions_ai = 1` and `n_ai_sentences = 0` (the `prepare` stage logs these).
- **Topic IDs are per fit.** Re-running `topics` on a different sample renumbers topics. Record the run date with any topic result.
- **FinBERT measures tone, not substance.** It was not trained on AI language. Specific vs vague AI talk is the job of our own model (planned for Sprint 3, variables not defined yet).
- **Missing values.** A `sent_<slice>_*` variable is missing when the call has no units in that slice (for example, a call with no AI contexts). Topic variables are missing for calls with no sentences of 8+ words.

## 6. Where each variable is computed

| Variables | Code |
| --- | --- |
| Sections, sentences, boilerplate, AI flags, word counts | `src/ecnlp/cleaning.py`, `src/ecnlp/prepare.py`, `src/ecnlp/transcripts.py` |
| AI contexts | `src/ecnlp/exports.py` (`build_ai_contexts`) |
| FinBERT unit scores | `src/ecnlp/sentiment.py` |
| BERTopic fit and assignments | `src/ecnlp/topics.py` |
| Call-level sentiment and topic variables, NLP exports | `src/ecnlp/nlp_scores.py` |
| Call metadata, session, fiscal period | `src/ecnlp/transcripts.py`, `src/ecnlp/timeutils.py` |
| Company identifiers (GVKEY, CIK) | `src/ecnlp/identifiers.py` |
| Prices, returns, Yahoo company and EPS data | `src/ecnlp/market_data.py` |
| Day 0, event-window returns, abnormal volume, EPS surprise match | `src/ecnlp/events.py` |
| `calls_master.csv` assembly | `src/ecnlp/exports.py` (`export_all`) |

## 7. Call identifiers and metadata (`calls_master.csv`, `nlp_call_scores.csv`)

Level: call. Source: earningscalls.dev metadata (`transcripts.py`), stored in the `calls` table.

| Variable | Definition | Type / range | Level | Source |
| --- | --- | --- | --- | --- |
| `call_id` | earningscalls.dev earnings call id; primary key that joins every file | integer | call | `transcripts.py` |
| `call_key` | `<ticker>_<fiscal_year>Q<fiscal_quarter>`; a `_2`, `_3` suffix is added if one ticker has two calls for the same fiscal period | text | call | `transcripts.py` |
| `ticker` | Transcript ticker from the sample list in `config.yaml` | text | call | `transcripts.py` |
| `company_name` | Company name from the API | text | call | `transcripts.py` |
| `transcript_title` | Title of the call from the API | text | call | `transcripts.py` |
| `event_type` | API event type (`earnings` in the current sample) | text | call | `transcripts.py` |
| `fiscal_year`, `fiscal_quarter` | Company fiscal period from the API, or parsed from the title when missing | integer; quarter in 1-4 | call | `transcripts.py` |
| `event_datetime_raw` | Call time exactly as the API returned it | text | call | `transcripts.py` |
| `event_datetime_utc`, `event_datetime_et` | Call time in UTC and US Eastern; ET is missing when the API gave only a date | ISO timestamp | call | `timeutils.py` |
| `call_date_et` | Calendar date of the call in US Eastern time | date | call | `timeutils.py` |
| `call_session` | `pre_market` if ET time $< 09{:}30$, `intraday` if $< 16{:}00$, `after_close` otherwise; `unknown` if no time | category | call | `timeutils.py` |
| `mentions_ai`, `ai_query` | See section 2; `ai_query` stores the search string used | 0/1; text | call | `transcripts.py` |
| `text_source` | Where the text came from: `speakers` (labeled turns), `transcript` (one block), `none` | category | call | `transcripts.py` |
| `has_speaker_labels` | 1 if the text has speaker turns | 0/1 | call | `transcripts.py` |
| `n_segments` | Number of speaker turns, operator included | count | call | `prepare.py` |
| `n_words` | $\sum_g w(g)$ over all turns, operator included | count | call | `prepare.py` |
| `status`, `status_detail` | Pull result: `ok`, `no_text`, `error`, `pending`, with the reason | category; text | call | `transcripts.py` |
| `pulled_at` | UTC time the transcript was downloaded | ISO timestamp | call | `transcripts.py` |

`n_sentences`, `n_words_ex_operator`, `n_ai_sentences`, `n_tech_sentences` and `ai_sentences_per_1000_words` are defined in section 2.

## 8. Company attributes (`calls_master.csv`)

Level: company (repeated on every call of the company). Stored in the `companies` table.

| Variable | Definition | Unit / range | Level | Source |
| --- | --- | --- | --- | --- |
| `co_name` | Company name in the `companies` table | text | company | `transcripts.py`, `market_data.py` (earningscalls.dev, else Yahoo) |
| `gvkey` | Compustat Global Company Key, 6 digits with leading zeros. Permanent; joins to Compustat and CRSP (via the CCM link table). Missing until a Compustat export is loaded (NLP-11) | 6-digit text | company | `identifiers.py` (WRDS Compustat) |
| `cik` | SEC Central Index Key, 10 digits with leading zeros. Permanent; joins to EDGAR filings | 10-digit text | company | `identifiers.py` (SEC `company_tickers.json`) |
| `sector`, `industry` | Sector and industry from the transcript API | category | company | `transcripts.py` (earningscalls.dev) |
| `yf_sector`, `yf_industry` | Sector and industry from Yahoo Finance | category | company | `market_data.py` (yfinance) |
| `yf_market_cap` | Market capitalization when the data was pulled (not at the call date) | USD | company | `market_data.py` (yfinance, USD) |

`id_source` and `id_note` (in the `companies` table and `company_identifiers.csv`) record how each identifier was matched and why a GVKEY is missing.

## 9. Market reaction variables (`calls_master.csv`)

Level: call. Source: Yahoo Finance daily prices (`market_data.py`), event windows in `events.py`. Benchmark $m$ = SPY.

**Daily return.** For stock $i$ on trading day $t$,
$$r_{i,t} = \frac{P^{adj}_{i,t}}{P^{adj}_{i,t-1}} - 1$$
where $P^{adj}$ is the split- and dividend-adjusted close. $r_{m,t}$ is the same for SPY.

**Day 0.** The first trading session in which the market could react: the next trading day for `after_close` calls, otherwise the call date (or the next trading day if it was a holiday). Days $\tau$ are counted in trading days relative to day 0. Windows in `config.yaml`: $[0,1]$, $[-1,1]$, $[0,3]$, $[2,30]$, named `0_1`, `m1_1`, `0_3`, `2_30` ("m" = minus).

**Market model.** Estimated by OLS on the window $\tau \in [-250, -11]$, needing at least 100 days with both returns:
$$\hat\beta_i = \frac{\widehat{\mathrm{Cov}}(r_i, r_m)}{\widehat{\mathrm{Var}}(r_m)}, \qquad \hat\alpha_i = \bar r_i - \hat\beta_i \bar r_m$$

| Variable | Definition | Range / unit | Level | Source |
| --- | --- | --- | --- | --- |
| `benchmark` | Market proxy ticker | `SPY` | call | `events.py` |
| `day0` | Date of trading day 0 | date | call | `events.py` |
| `n_est_obs` | Days used in the estimation window | count, 0-240 | call | `events.py` |
| `alpha`, `beta` | $\hat\alpha_i$, $\hat\beta_i$; missing if `n_est_obs` < 100 | daily return; unitless | call | `events.py` |
| `bhr_<w>` | Buy-and-hold return $\prod_{\tau \in w}(1 + r_{i,\tau}) - 1$ | decimal return ($\ge -1$) | call | `events.py` |
| `car_mkt_<w>` | Market-adjusted CAR $\sum_{\tau \in w}(r_{i,\tau} - r_{m,\tau})$ | decimal return | call | `events.py` |
| `car_mm_<w>` | Market-model CAR $\sum_{\tau \in w}\big(r_{i,\tau} - \hat\alpha_i - \hat\beta_i r_{m,\tau}\big)$; missing without a beta | decimal return | call | `events.py` |
| `window_cols` | JSON of the `car_mkt` values that exist for the call | text | call | `events.py` |
| `abnormal_volume_0_1` | $\dfrac{\frac{1}{2}(V_{i,0} + V_{i,1})}{\overline{V}_{i,[-60,-11]}} - 1$, share volume on days 0-1 relative to its pre-event average | ratio; 0 = normal volume | call | `events.py` |
| `pre_event_close` | Unadjusted close on day $-1$ | USD | call | `events.py` |
| `eps_estimate`, `eps_reported` | Consensus and actual EPS from Yahoo's earnings-date row nearest the call (within 3 days) | USD per share | call | `events.py` |
| `surprise_pct` | Yahoo's EPS surprise, $\dfrac{\text{EPS}_{reported} - \text{EPS}_{estimate}}{\lvert \text{EPS}_{estimate} \rvert} \times 100$ as reported by Yahoo | percent | call | `events.py` |
| `yf_date_match_days` | Yahoo earnings date minus `call_date_et` | days, -3 to 3 | call | `events.py` |
| `quality_flags` | Pipe-separated problems: `session_unknown`, `no_price_data`, `short_estimation_window`, `window_<w>_out_of_range`, `window_<w>_missing_days`, `no_yahoo_earnings_date_match` | text | call | `events.py` |

A window variable is missing (not zero) when any day in the window has no return; the reason is in `quality_flags`.

## 10. Technology Sophistication Score (planned, POT-09)

Not in the code yet. Each technology passage $p$ (an AI or fintech context, section 1) gets a level $L(p) \in \{0, 1, 2, 3\}$ from the NLP-19 guide: 0 mention only, 1 plans to use, 2 explains a specific use, 3 implemented with evidence or results. Levels come from the NLP-20 classifier (or POT-08 if it does better). With $P_c$ the technology passages of call $c$:
$$\text{TSS}_c = \frac{1}{\lvert P_c \rvert} \sum_{p \in P_c} L(p)$$

| Variable | Definition | Range | Level | Source |
| --- | --- | --- | --- | --- |
| `tss` | $\text{TSS}_c$; missing if $\lvert P_c \rvert = 0$ | $[0, 3]$ | call | `nlp_scores.py` (planned) |
| `tss_n` | $\lvert P_c \rvert$ | count | call | `nlp_scores.py` (planned) |
| `tss_share_l<j>` | $\frac{1}{\lvert P_c \rvert}\sum_{p} \mathbb{1}[L(p) = j]$ for $j = 0..3$ | $[0, 1]$ | call | `nlp_scores.py` (planned) |

Column names are proposed and should be confirmed when POT-09 is built.
