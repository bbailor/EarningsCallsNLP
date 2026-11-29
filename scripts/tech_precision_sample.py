"""NLP-13 precision check for the technology dictionary.

    python scripts/tech_precision_sample.py           # draw the sample (from the repo root)
    python scripts/tech_precision_sample.py --score   # score it after hand-checking

Draws 100 random non-boilerplate sentences that matched any `tech_terms`
entry (the "done when" check), plus up to 25 per category so the rare
categories (crypto, fintech, agents) are checked too; random hits are about
95% AI. Writes data/checks/nlp13_precision_sample.csv with an empty
`is_real_tech` column: fill in 1 (real technology mention in its category) or
0 (false hit) and a note for every 0, then run --score.

Reads the database only; it never changes it. Fixed seed, so re-running the
draw gives the same sample until `prepare` changes the flags.
"""
import argparse
import sqlite3
from pathlib import Path

import pandas as pd

DB = Path("data/earnings_nlp.sqlite")
OUT = Path("data/checks/nlp13_precision_sample.csv")
SEED = 13


def draw(n_random: int = 100, per_category: int = 25) -> pd.DataFrame:
    con = sqlite3.connect(DB)
    s = pd.read_sql("SELECT s.sentence_id, c.ticker, c.call_date_et, s.speaker_type, s.tech_categories, "
                    "s.tech_terms, s.text FROM sentences s JOIN calls c USING(call_id) "
                    "WHERE s.is_boilerplate=0 AND s.has_tech_term=1", con)
    con.close()
    rand = s.sample(min(n_random, len(s)), random_state=SEED).assign(sample="random")
    extra = []
    for cat in sorted(set(s["tech_categories"].str.split("|").explode())):
        pool = s[s["tech_categories"].str.split("|").map(lambda cs: cat in cs)
                 & ~s["sentence_id"].isin(rand["sentence_id"])]
        extra.append(pool.sample(min(per_category, len(pool)), random_state=SEED).assign(sample=f"category:{cat}"))
    out = pd.concat([rand, *extra], ignore_index=True).drop_duplicates("sentence_id")
    out["is_real_tech"] = ""
    out["note"] = ""
    return out[["sample", "sentence_id", "ticker", "call_date_et", "speaker_type", "tech_categories",
                "tech_terms", "text", "is_real_tech", "note"]]


def score(path: Path = OUT) -> None:
    d = pd.read_csv(path)
    d = d[d["is_real_tech"].astype(str).str.strip().isin(["0", "1"])]
    if d.empty:
        print(f"No rows with is_real_tech filled in ({path})")
        return
    d["ok"] = d["is_real_tech"].astype(int)
    r = d[d["sample"] == "random"]
    print(f"Random sample: {r['ok'].sum()} of {len(r)} real = {r['ok'].mean():.1%} (target >= 90%)")
    by = (d.assign(cat=d["tech_categories"].str.split("|")).explode("cat")
          .groupby("cat")["ok"].agg(["sum", "count", "mean"]).rename(columns={"sum": "real", "count": "checked",
                                                                              "mean": "precision"}))
    print(by.round(3).to_string())
    bad = d[d["ok"] == 0]
    if len(bad):
        print("\nFalse hits:")
        print(bad[["tech_terms", "note", "text"]].to_string(index=False, max_colwidth=110))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--score", action="store_true", help="score a hand-checked sample")
    args = ap.parse_args()
    if args.score:
        score()
    else:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        if OUT.exists():
            raise SystemExit(f"{OUT} exists; delete it first so hand-checked labels are not overwritten")
        sample = draw()
        sample.to_csv(OUT, index=False)
        print(f"Wrote {len(sample)} rows to {OUT}:", sample["sample"].value_counts().to_dict())
