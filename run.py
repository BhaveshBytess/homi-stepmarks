"""Entry point: generate -> both arms -> score -> results.json

Usage:
    export MISTRAL_API_KEY=...
    python run.py [n_per_class]
"""
import json
import sys
import time

import baseline
import stepmarker
from generate import build_corpus
from score import fmt, summarize

SEED = 17


def main():
    n_per_class = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    corpus = build_corpus(n_per_class=n_per_class, seed=SEED)
    print(f"corpus: {len(corpus)} items "
          f"({n_per_class} each of correct / slip / method_break), seed={SEED}\n")

    arms = {"baseline": baseline.grade, "stepmarker": stepmarker.grade}
    results = {k: [] for k in arms}

    t0 = time.time()
    for arm, fn in arms.items():
        print(f"--- running {arm} ---")
        for n, item in enumerate(corpus, 1):
            r = fn(item)
            r["id"] = item["id"]
            results[arm].append(r)
            if n % 10 == 0:
                print(f"  {arm}: {n}/{len(corpus)}  ({time.time()-t0:.0f}s)")
        print()

    summaries = {arm: summarize(corpus, results[arm]) for arm in arms}

    print("=" * 64)
    for arm in arms:
        print(fmt(arm, summaries[arm]))
        print()

    b, s = summaries["baseline"], summaries["stepmarker"]
    if b.get("n") and s.get("n"):
        print("=" * 64)
        print("DELTA (stepmarker - baseline)")
        print(f"  localization accuracy : {s['localization_accuracy']-b['localization_accuracy']:+.1%}")
        print(f"  mark MAE              : {s['mark_mae']-b['mark_mae']:+.2f}  (negative is better)")
        print(f"  ECF over-credit rate  : {s.get('ecf_overcredit_rate',0)-b.get('ecf_overcredit_rate',0):+.1%}  (negative is better)")

    with open("results.json", "w") as f:
        json.dump(
            {
                "model": "mistral-small-latest",
                "seed": SEED,
                "n_per_class": n_per_class,
                "n_items": len(corpus),
                "summaries": summaries,
                "corpus": corpus,
                "results": results,
            },
            f,
            indent=2,
        )
    print("\nwrote results.json")


if __name__ == "__main__":
    main()
