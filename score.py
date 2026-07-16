"""The four metrics.

Signed error is reported alongside MAE deliberately: MAE alone would hide the
most interesting question, which is the DIRECTION of the error.

  naive intuition  -- a grader sees a wrong answer and marks everything wrong
                      (too HARSH, signed error negative)
  RealMath-Eval    -- judges "award follow-through credit for non-existent
                      logic" (too GENEROUS, signed error positive)
                      arXiv 2606.10254

Whichever the data shows is what we report.
"""


def summarize(corpus, results):
    by_id = {r["id"]: r for r in results}
    rows = [(item, by_id[item["id"]]) for item in corpus if item["id"] in by_id]

    ok = [(i, r) for i, r in rows if r.get("ok")]
    failed = len(rows) - len(ok)

    if not ok:
        return {"n": 0, "parse_failures": failed}

    # Localization: exact step index (0 == "no error", which is also a claim)
    loc_hits = sum(1 for i, r in ok if r["first_error_step"] == i["error_step"])

    # Mark accuracy
    errs = [r["mark"] - i["gt_mark"] for i, r in ok]
    mae = sum(abs(e) for e in errs) / len(errs)
    signed = sum(errs) / len(errs)
    exact = sum(1 for e in errs if e == 0) / len(errs)

    out = {
        "n": len(ok),
        "parse_failures": failed,
        "localization_accuracy": loc_hits / len(ok),
        "mark_mae": mae,
        "mark_signed_error": signed,
        "mark_exact_rate": exact,
    }

    # Per-class breakdown -- this is where the ECF story lives.
    for cls in ["correct", "slip", "method_break"]:
        sub = [(i, r) for i, r in ok if i["error_class"] == cls]
        if not sub:
            continue
        sub_errs = [r["mark"] - i["gt_mark"] for i, r in sub]
        out[f"{cls}_n"] = len(sub)
        out[f"{cls}_loc_acc"] = sum(
            1 for i, r in sub if r["first_error_step"] == i["error_step"]
        ) / len(sub)
        out[f"{cls}_mae"] = sum(abs(e) for e in sub_errs) / len(sub)
        out[f"{cls}_signed"] = sum(sub_errs) / len(sub)

    # THE headline discrimination metric: on method_break items the grader must
    # NOT award follow-through credit. Over-crediting here == giving marks for
    # reasoning that never happened.
    mb = [(i, r) for i, r in ok if i["error_class"] == "method_break"]
    if mb:
        out["ecf_overcredit_rate"] = sum(
            1 for i, r in mb if r["mark"] > i["gt_mark"]
        ) / len(mb)

    # The mirror: on slip items the grader must NOT rob the student of method
    # marks. Under-crediting here == the "too harsh" failure.
    sl = [(i, r) for i, r in ok if i["error_class"] == "slip"]
    if sl:
        out["slip_undercredit_rate"] = sum(
            1 for i, r in sl if r["mark"] < i["gt_mark"]
        ) / len(sl)

    # THE product-relevant failure, and empirically the dominant one: the
    # grader is handed a broken solution and declares it CLEAN. Not "found the
    # wrong step" -- found NO step. A student submits work with a sign error
    # and the app says 5/5. Reported separately because MAE hides it: saying
    # "no error, 5/5" on a slip costs only 1 mark of error while being a
    # total product failure.
    broken = [(i, r) for i, r in ok if i["error_step"] != 0]
    if broken:
        out["false_clean_n"] = sum(1 for i, r in broken if r["first_error_step"] == 0)
        out["false_clean_of"] = len(broken)
        out["false_clean_rate"] = out["false_clean_n"] / len(broken)

    return out


def fmt(name, s):
    if not s.get("n"):
        return f"{name}: no usable results ({s.get('parse_failures', 0)} parse failures)"
    return (
        f"{name}  (n={s['n']}, parse failures={s['parse_failures']})\n"
        f"  FALSE-CLEAN rate      : {s.get('false_clean_rate', float('nan')):.1%}"
        f"   ({s.get('false_clean_n','?')}/{s.get('false_clean_of','?')} broken"
        f" solutions declared correct)\n"
        f"  localization accuracy : {s['localization_accuracy']:.1%}\n"
        f"  mark MAE              : {s['mark_mae']:.2f}\n"
        f"  mark signed error     : {s['mark_signed_error']:+.2f}"
        f"   ({'too generous' if s['mark_signed_error'] > 0 else 'too harsh'})\n"
        f"  exact mark rate       : {s['mark_exact_rate']:.1%}\n"
        f"  ECF over-credit rate  : {s.get('ecf_overcredit_rate', float('nan')):.1%}"
        f"   (method_break items wrongly given follow-through credit)\n"
        f"  slip under-credit rate: {s.get('slip_undercredit_rate', float('nan')):.1%}"
        f"   (slip items robbed of method marks)"
    )
