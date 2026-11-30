"""NLP-19: draw the Level 0-3 labeling sample and compare labelers.

    python scripts/level_label_sample.py                      # draw 500 passages -> Excel sheet
    python scripts/level_label_sample.py --compare A B        # agreement between two label files
    python scripts/level_label_sample.py --compare A B --first 30   # calibration round only

Draw: 100 executive technology passages per category stratum (crypto,
fintech, agents, genAI/LLM, general AI), shuffled, with passage IDs L001...
Writes
  data/labels/nlp19_label_sheet.xlsx   the sheet to label (dropdowns for each column)
  data/labels/nlp19_sample_key.csv     passage_id -> sentence_id, call_id, stratum, sample_weight
Refuses to overwrite an existing sheet (it may hold labels) unless --force.

Compare: A and B are .xlsx (first sheet) or .csv files with passage_id,
is_tech, level. Prints agreement and writes the disagreements next to A.
Reads the database read-only; never changes it. Run from the repo root.
"""
import argparse
import sqlite3
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ecnlp.level_sample import compare, draw_sample, load_passages  # noqa: E402

DB = Path("data/earnings_nlp.sqlite")
OUT_DIR = Path("data/labels")
SHEET = OUT_DIR / "nlp19_label_sheet.xlsx"
KEY = OUT_DIR / "nlp19_sample_key.csv"

SHOWN = ["passage_id", "ticker", "call_date_et", "section", "tech_categories", "tech_terms",
         "context_before", "sentence", "context_after"]
LABEL_COLS = {  # column -> allowed values (None = free text)
    "is_tech": ["1", "0"],
    "level": ["0", "1", "2", "3"],
    "about": ["own", "customer", "market"],
    "confidence": ["high", "low"],
    "notes": None,
    "labeler": None,
}
WIDTHS = {"passage_id": 9, "ticker": 7, "call_date_et": 11, "section": 11, "tech_categories": 14,
          "tech_terms": 14, "context_before": 45, "sentence": 60, "context_after": 45,
          "is_tech": 7, "level": 6, "about": 10, "confidence": 10, "notes": 35, "labeler": 8}


def write_sheet(sample: pd.DataFrame, path: Path) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    ws = wb.active
    ws.title = "labels"
    cols = SHOWN + list(LABEL_COLS)
    ws.append(cols)
    for r in sample[SHOWN].itertuples(index=False):
        ws.append(list(r) + [None] * len(LABEL_COLS))
    n = len(sample) + 1
    head_fill, label_fill = PatternFill("solid", fgColor="DDDDDD"), PatternFill("solid", fgColor="FFF2CC")
    for j, c in enumerate(cols, start=1):
        letter = ws.cell(1, j).column_letter
        ws.cell(1, j).font = Font(bold=True)
        ws.cell(1, j).fill = label_fill if c in LABEL_COLS else head_fill
        ws.column_dimensions[letter].width = WIDTHS.get(c, 12)
        allowed = LABEL_COLS.get(c)
        if allowed:
            dv = DataValidation(type="list", formula1='"' + ",".join(allowed) + '"', allow_blank=True)
            dv.add(f"{letter}2:{letter}{n}")
            ws.add_data_validation(dv)
    for row in ws.iter_rows(min_row=2, max_row=n):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        row[SHOWN.index("sentence")].font = Font(bold=True)
    ws.freeze_panes = "B2"
    ws.auto_filter.ref = f"A1:{ws.cell(1, len(cols)).column_letter}{n}"
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def read_labels(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path, dtype=str) if path.suffix == ".xlsx" else pd.read_csv(path, dtype=str)
    return df.dropna(subset=["passage_id"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-stratum", type=int, default=100)
    ap.add_argument("--force", action="store_true", help="overwrite an existing label sheet")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    ap.add_argument("--first", type=int, help="compare only passages L001..L<first>")
    args = ap.parse_args()

    if args.compare:
        pa, pb = map(Path, args.compare)
        a, b = read_labels(pa), read_labels(pb)
        if args.first:
            keep = {f"L{i:03d}" for i in range(1, args.first + 1)}
            a, b = a[a["passage_id"].isin(keep)], b[b["passage_id"].isin(keep)]
        res = compare(a, b, names=(pa.stem, pb.stem))
        print(f"Joined passages: {res['n_joined']}; is_tech disagreements: {res['n_is_tech_disagree']}")
        print(f"Level compared on {res['n_level_compared']} passages")
        print(f"  exact agreement      {res['pct_agree']:.1%}")
        print(f"  within one Level     {res['pct_within_one']:.1%}")
        print(f"  weighted kappa (quadratic) {res['kappa_quadratic']:.3f}   unweighted kappa {res['kappa_unweighted']:.3f}")
        print("Confusion (rows = A, columns = B):")
        print(res["confusion"].to_string())
        out = pa.with_name(f"nlp19_disagreements_{pa.stem}_vs_{pb.stem}.csv")
        res["disagreements"].to_csv(out, index=False, encoding="utf-8-sig")
        print(f"Disagreements -> {out}")
        return

    if SHEET.exists() and not args.force:
        sys.exit(f"{SHEET} exists and may hold labels; use --force to overwrite (back it up first).")
    con = sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True)
    passages = load_passages(con)
    con.close()
    sample = draw_sample(passages, per_stratum=args.per_stratum)
    write_sheet(sample, SHEET)
    sample[["passage_id", "sentence_id", "call_id", "segment_id", "ticker", "call_date_et", "stratum",
            "sample_weight"]].to_csv(KEY, index=False)
    print(f"Candidate passages: {len(passages):,}")
    print(sample.groupby("stratum").agg(n=("passage_id", "size"), tickers=("ticker", "nunique"),
                                        weight=("sample_weight", "first")).to_string())
    print(f"Sheet -> {SHEET}\nKey   -> {KEY}")


if __name__ == "__main__":
    main()
