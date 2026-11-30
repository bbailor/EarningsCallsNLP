"""Model checks for Sprint 3 (run from the repo root, after `pipeline nlp`).

    python -m ecnlp.model_checks finbert sample      # NLP-17: draw sentences to hand-label
    python -m ecnlp.model_checks finbert score       #         compare hand labels with FinBERT
    python -m ecnlp.model_checks finbert finetune    #         only if `score` says fine-tune (GPU)

    python -m ecnlp.model_checks topics fit          # NLP-18: technology-only BERTopic model
    python -m ecnlp.model_checks topics sample       #         label topics + 20 passages per topic
    python -m ecnlp.model_checks topics score        #         score the hand check
        --corpus tech_contexts (default) | sentences | ai_contexts

    python -m ecnlp.model_checks levels sample       # NLP-19: passages to label Level 0-3
    python -m ecnlp.model_checks levels train        # NLP-20: classifier, split by call

Hand-check files go to <data_dir>/checks/ and are never overwritten; reports go
to <data_dir>/processed/evaluation/. See docs/model_checks.md for the labeling
rules. Options: --config PATH, --file PATH (labeled CSV), --verbose
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from . import db
from .config import ConfigError, load_config
from .logging_utils import setup_logging

log = logging.getLogger("ecnlp")

ACTIONS = {"finbert": ("sample", "score", "finetune"), "topics": ("fit", "sample", "score"),
           "levels": ("sample", "train")}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Sprint 3 model checks (NLP-17, NLP-18, NLP-19/20)")
    ap.add_argument("check", choices=list(ACTIONS))
    ap.add_argument("action")
    ap.add_argument("--config", default=None)
    ap.add_argument("--corpus", default="tech_contexts", help="topics: tech_contexts | sentences | ai_contexts")
    ap.add_argument("--file", default=None, help="labeled CSV (default: <data_dir>/checks/...)")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)
    if args.action not in ACTIONS[args.check]:
        ap.error(f"{args.check} actions: {', '.join(ACTIONS[args.check])}")
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 1
    cfg.paths.ensure()
    setup_logging(cfg.paths.logs, f"check_{args.check}_{args.action}", logging.DEBUG if args.verbose else logging.INFO)
    con = db.connect(cfg.paths.db)
    file = Path(args.file) if args.file else None
    try:
        out = run(cfg, con, args.check, args.action, args.corpus, file)
    except (ValueError, FileExistsError, FileNotFoundError) as exc:
        log.error("%s %s: %s", args.check, args.action, exc)
        return 1
    finally:
        con.close()
    print(json.dumps(out, indent=2, default=str))
    return 0


def run(cfg, con, check: str, action: str, corpus: str = "tech_contexts", file: Path | None = None) -> dict:
    if check == "finbert":
        from . import finbert_check as fc

        if action == "sample":
            return {"sample": str(fc.write_sample(cfg, con))}
        if action == "score":
            r = fc.evaluate(cfg, con, file)
            return {"decision": r["decision"], "n": r["overall"]["n"], "accuracy": round(r["overall"]["accuracy"], 3),
                    "macro_f1": round(r["overall"]["macro_f1"], 3),
                    "report": str(cfg.paths.processed / "evaluation" / "nlp17_finbert_report.md")}
        r = fc.run_finetune(cfg, con, file)
        return {"finbert_macro_f1": round(r["finbert"]["macro_f1"], 3),
                "finetuned_macro_f1": round(r["finetuned"]["macro_f1"], 3),
                "mcnemar_p": round(r["mcnemar"]["p_value"], 4), "saved_to": r.get("saved_to")}
    if check == "topics":
        from . import topic_check as tc

        if action == "fit":
            return tc.fit_tech_topics(cfg, con)
        if action == "sample":
            return {k: str(v) for k, v in tc.write_sample(cfg, con, corpus).items()}
        r = tc.score_sample(cfg, corpus)
        return {k: v for k, v in r.items() if k != "table"}
    from . import level_classifier as lc

    if action == "sample":
        return {"sample": str(lc.write_label_sample(cfg, con))}
    r = lc.train_and_evaluate(cfg, lc.load_levels(file or cfg.paths.root / "checks" / lc.LABEL_FILE))
    return {"best_model": r["best_model"], "test": r["test"],
            "held_out": {k: {"accuracy": round(v["accuracy"], 3), "macro_f1": round(v["macro_f1"], 3)}
                         for k, v in r["held_out"].items()}, "saved_to": r["saved_to"]}


if __name__ == "__main__":
    sys.exit(main())
