# Technology Discussion Levels: Labeling Guide

Version: v1.1 (2026-11-29)
Work unit: NLP-19. Used by human labelers and, word for word, as the instructions for the AI labeler (`python -m ecnlp.labeling llm`). Change the version line whenever the rules change; labels record the version they were made under.

## 1. What you label

Each item is one **passage**: a sentence from an earnings call that contains a technology term (AI, generative AI, AI agents, crypto/blockchain, or other fintech), plus the sentence before and after it from the same speaker. Only executives' speech is sampled, so the speaker is always the company describing itself.

Label the **passage as a whole**: how concretely does the company describe **its own** use of the technology?

"Its own use" covers both:
- technology the company uses in its operations (fraud models, AI in customer service, automated underwriting), and
- technology products or services the company builds and sells (an AI assistant, a payments app, AI chips).

## 2. The four levels

| Level | Name | The passage... |
|---|---|---|
| **0** | Mention only | names the technology without saying what the company does with it: buzzwords, industry trends, the economy, other companies, general enthusiasm. |
| **1** | Plans to use | states an intention, plan, strategy, investment or exploration, but not a specific application. |
| **2** | Specific use | explains a specific application: what the technology does and where in the business. It may be live, a pilot or a planned rollout, but no results are given. |
| **3** | Implemented with evidence | describes a use that is already live **and** gives concrete evidence: a number (revenue, cost, time, accuracy, users, share), a measured outcome, or a named deployment at stated scale. |

Use **X** when the passage is not about technology at all (a false keyword hit, e.g. "insurance agents", "agents of change").

## 3. Decision steps

Ask these in order and stop at the first "yes":

1. Is the passage about one of the technologies at all? If **no**, label **X**.
2. Is a use **already live** and backed by **concrete evidence** (a number, a measured result, or a named deployment at stated scale)? If **yes**, label **3**.
3. Does it describe a **specific application**: what the technology does and where? If **yes**, label **2**.
4. Does it state a **plan, intention, investment or exploration** by the company? If **yes**, label **1**.
5. Otherwise label **0**.

## 4. Rules for hard cases

1. **Highest level present.** If the passage mixes levels, label the highest one the passage supports.
2. **Live but no evidence is 2, not 3.** "We launched an AI assistant for our bankers" is 2. "Our AI assistant is used by 20,000 bankers" is 3.
3. **Vague evidence does not count.** "Great results", "strong traction", "customers love it" are not evidence. A number, a measured change, or a named customer/deployment with scale is.
4. **Specific beats live.** "We're using AI across the company" (live but vague) is 1 at most, unless it names what the AI does (then 2).
5. **Pilots and tests.** A pilot of a specific application is 2. "We are exploring AI" or "testing AI in several areas" with no application named is 1.
6. **Money spent is not evidence of use.** "We invested $2 billion in AI" is a plan/investment: 1 (2 if it says what the AI will do). Capital spending is not a result of using the technology.
7. **Revenue from technology products counts as evidence.** For a company that sells the technology, "AI revenue grew 40%" or "our AI chips are in 300 data centers" is 3. "Demand for AI is strong" is 0.
8. **Other companies and the industry are 0.** "AI is transforming the industry", "customers are excited about AI", "competitors are investing in AI" describe someone else: 0.
9. **Questions are not answers.** If the executive only repeats or reframes a question, label what they actually say about the company.
10. **Negative or cautious statements.** "We are not using generative AI yet" is 0. "We decided against crypto" is 0. Risks of the technology with no company use are 0.
11. **Same scale for every technology.** Crypto, payments and fintech passages use the same levels: substitute that technology for "AI".
11a. **Holding an asset is not using the technology.** Owning crypto as an investment or on the balance sheet (e.g. "a Bitcoin mark-to-market gain of $290 million") is Level 0, even with a number. Building, running or selling crypto, payments or fintech products or services is use.
12. **Don't use outside knowledge.** Label only what the passage says, even if you know the company does more.
13. **When torn between two levels, choose the lower one** and write a short note. Notes on hard cases are how this guide gets better.

## 5. Examples

These examples are illustrative. Replace them with real passages from the pilot round.

| Passage | Level | Why |
|---|---|---|
| "AI is the most exciting opportunity of our lifetime, and we're thrilled to be part of it." | 0 | Enthusiasm, no company use |
| "Customers across every industry are talking to us about generative AI." | 0 | About customers' interest, not the company's use |
| "Over the next year we plan to bring AI into our customer service operations." | 1 | Plan; application area named but not what the AI does |
| "We're investing heavily in AI and expect it to be a big driver of efficiency." | 1 | Investment and intention, no specific application |
| "We now use machine learning to flag suspicious card transactions before they're approved." | 2 | Specific use, live, no results |
| "We're piloting an AI tool that drafts first versions of client reports for our advisors." | 2 | Specific pilot, no results |
| "Our AI fraud models cut card fraud losses by 18% this quarter." | 3 | Live use with a measured result |
| "Copilot now has over 1 million paid seats, and AI contributed 7 points of Azure growth." | 3 | Product live, concrete numbers |
| "Zelle volumes were up 25% year over year, with 30 million active users on our platform." | 3 | Fintech product, live, numbers |
| "Apple Pay adoption continues to increase and growth rates are very strong." | 2 | Live product, but "very strong" is not a number (rule 3) |
| "Net income included a Bitcoin mark-to-market gain of approximately $290 million." | 0 | Holding crypto as an asset, not using it (rule 11a) |
| "We work with independent insurance agents in every state." | X | "Agents" here is not technology |

## 6. Labeling procedure (humans)

1. Read this guide fully before starting. Re-read sections 3 and 4 after the first 20 passages.
2. Label independently. Do not discuss passages with the other labeler, and do not look at the AI labels, until both sheets are done.
3. For every X, every borderline case and every passage where you hesitated, write a short note.
4. Fill in your name in the `labeler` column.
5. After both labelers finish, run `python -m ecnlp.labeling agree`, then discuss each disagreement and settle a final label. Turn recurring disagreements into new rules or examples in this guide, and raise the version number.

## 7. Changes

- v1.1 (2026-11-29): added rule 11a (holding crypto is not use) and two examples, after the 20-passage AI test run labeled a Bitcoin holding gain and a vague Apple Pay "strong growth" claim as Level 3.

## 8. Open decisions for the team

These are the guide's current choices. Confirm or change them before the main labeling round:

- Rule 7: technology products the company sells count as "its own use".
- Rule 6: investment amounts alone are Level 1, not 3.
- Only executive speech is labeled (analyst questions are excluded from the sample).
