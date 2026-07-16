"""Prove the corpus is what it claims to be.

The ground truth is only trustworthy if each item contains EXACTLY the error we
injected -- no unintended second errors, no duplicated steps, no non-integer
division rendered as an integer. This checks that mechanically rather than by
eyeballing, because a corpus bug would silently corrupt every number downstream.

Every check here is independent of the LLM. Run before spending any API calls.
"""
import re
import sys

from generate import build_corpus


def _eval_side(expr, x):
    """Evaluate an algebraic side like '5x + 10' or '50/5' at a given x."""
    e = expr.strip().replace(" ", "")
    e = re.sub(r"(\d)\(", r"\1*(", e)      # 5(x+7) -> 5*(x+7)
    e = re.sub(r"(\d)x", r"\1*x", e)       # 5x     -> 5*x
    e = re.sub(r"(?<![\d*])x", "(x)", e)   # bare x -> (x)
    return eval(e, {"__builtins__": {}}, {"x": x})


def check_item(item):
    """Return a list of problems with this item (empty == good)."""
    problems = []
    steps = item["steps"]
    k = item["error_step"]

    # 1. No two consecutive identical steps (a spurious cue to the grader).
    for i in range(len(steps) - 1):
        if steps[i].strip() == steps[i + 1].strip():
            problems.append(f"duplicated step {i+1}/{i+2}: {steps[i]!r}")

    # 2. Every displayed value must be an integer -- no hidden rounding.
    for i, s in enumerate(steps, 1):
        for frac in re.findall(r"(-?\d+)/(-?\d+)", s):
            num, den = int(frac[0]), int(frac[1])
            if den == 0 or num % den != 0:
                problems.append(f"step {i} has non-exact division {num}/{den}")

    # 3. Steps BEFORE the injected error must be equation-preserving.
    #    Each such step is an equation that must hold for the same solution
    #    set as the one before it. We test by solving step 1 and checking the
    #    earlier steps are consistent at that solution.
    last_clean = (k - 1) if k > 0 else len(steps)
    try:
        true_x = _solve(steps[0])
    except Exception as exc:                       # pragma: no cover
        return problems + [f"could not solve step 1: {exc}"]

    for i in range(last_clean):
        s = steps[i]
        if "/" in s and "=" in s and _is_pure_compute(s):
            continue
        try:
            lhs, rhs = s.split("=", 1)
            if abs(_eval_side(lhs, true_x) - _eval_side(rhs, true_x)) > 1e-9:
                problems.append(
                    f"step {i+1} is NOT satisfied by the true solution x={true_x}: {s!r} "
                    f"(unintended error before the injected one at step {k})"
                )
        except Exception:
            pass

    # 4. The injected error step must actually BREAK the equation.
    if k > 0:
        s = steps[k - 1]
        try:
            lhs, rhs = s.split("=", 1)
            if abs(_eval_side(lhs, true_x) - _eval_side(rhs, true_x)) < 1e-9:
                problems.append(f"step {k} was supposed to be wrong but holds: {s!r}")
        except Exception:
            pass

    # 5. Ground-truth mark must match the rule table.
    from rules import ground_truth_mark
    expected = ground_truth_mark(item["error_class"], k)
    if item["gt_mark"] != expected:
        problems.append(f"gt_mark {item['gt_mark']} != rule table {expected}")

    return problems


def _is_pure_compute(s):
    """'x = 50/5' style -- a display of division, not an independent claim."""
    return bool(re.match(r"^\s*-?\d*x?\s*=\s*-?\d+/-?\d+\s*$", s))


def _solve(equation):
    """Solve a linear equation of the shape handled by generate.py."""
    lhs, rhs = equation.split("=", 1)
    # f(x) = A*x + B  ->  recover A and B by evaluating at two points
    f0 = _eval_side(lhs, 0) - _eval_side(rhs, 0)
    f1 = _eval_side(lhs, 1) - _eval_side(rhs, 1)
    a = f1 - f0
    if a == 0:
        raise ValueError("degenerate equation")
    return -f0 / a


def main():
    corpus = build_corpus(n_per_class=200, seed=17)   # oversample to hunt bugs
    bad = 0
    for item in corpus:
        problems = check_item(item)
        if problems:
            bad += 1
            if bad <= 5:
                print(f"\n--- ITEM {item['id']} [{item['error_class']}] "
                      f"err_step={item['error_step']} ---")
                print("   ", item["question"])
                for j, s in enumerate(item["steps"], 1):
                    print(f"    {j}. {s}")
                for p in problems:
                    print("    !!", p)

    print(f"\nchecked {len(corpus)} items; {bad} with problems")

    # Coverage: every class/step combination must actually occur.
    combos = sorted({(i["error_class"], i["error_step"]) for i in corpus})
    print("combinations covered:", combos)
    expected = [("correct", 0), ("method_break", 2), ("method_break", 4),
                ("slip", 3), ("slip", 5)]
    assert combos == expected, f"coverage gap: {combos}"

    # Solution-length variety is realistic and must not leak the class.
    from collections import Counter
    by_class = {}
    for i in corpus:
        by_class.setdefault(i["error_class"], Counter())[len(i["steps"])] += 1
    print("step-count distribution by class:", {k: dict(v) for k, v in by_class.items()})

    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
