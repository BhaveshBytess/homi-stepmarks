"""Corpus construction: ground truth by CONSTRUCTION, not by labelling.

We generate a correct derivation, then inject an error at a KNOWN step of a
KNOWN class and propagate it forward. The correct mark then follows from
rules.py by definition -- there is no annotator to disagree with.

Two error classes, engineered to be CONFUSABLE (they can produce the same
wrong final answer). They are distinguishable only by reading the method:

  slip         -- the OPERATION is correct, but an arithmetic/sign computation
                  inside it is wrong. The student then continues correctly on
                  their own wrong value.            -> ECF-eligible, 4/5
  method_break -- the OPERATION ITSELF is invalid algebra (dropping a term,
                  mis-distributing, multiplying instead of dividing).
                                                    -> NOT ECF-eligible

DESIGN CONSTRAINT: every displayed arithmetic result must be exact, on the
correct path AND on every broken path. If a broken path produced a non-integer
division rendered as an integer, that would inject an UNINTENDED SECOND ERROR
and corrupt the "first error step" ground truth. Constants that get dropped or
mis-handled are therefore chosen as multiples of the relevant divisor.
"""
import random

from rules import ground_truth_mark

# Step 1 is always the given equation, so it can never host the error.
SLIP_STEPS = [3, 5]          # the "compute a value" steps
METHOD_STEPS = [2, 4]        # the "apply an operation" steps


def _linear(a, b, c, d, e):
    """ax + b = c   ->   x = (c-b)/a.  b is a multiple of a (see module docstring)."""
    return {
        "question": f"Solve for x:  {a}x + {b} = {c}",
        "steps": [
            f"{a}x + {b} = {c}",
            f"{a}x = {c} - {b}",
            f"{a}x = {d}",
            f"x = {d}/{a}",
            f"x = {e}",
        ],
        "slip3": lambda bad: [f"{a}x = {bad}", f"x = {bad}/{a}", f"x = {bad // a}"],
        "slip5": lambda bad: [f"x = {bad}"],
        # invalid: divides only the ax term by a, leaving b untouched
        "break2": [
            f"x + {b} = {c}/{a}",
            f"x + {b} = {c // a}",
            f"x = {c // a} - {b}",
            f"x = {c // a - b}",
        ],
        # invalid: multiplies by a instead of dividing
        "break4": [f"x = {d} * {a}", f"x = {d * a}"],
        "_slip3_val": d,
        "_slip3_divisor": a,
        "_slip5_val": e,
    }


def _bracket(a, b, c, d, e):
    """a(x + b) = c   ->   x = c/a - b.  b is a multiple of a."""
    return {
        "question": f"Solve for x:  {a}(x + {b}) = {c}",
        "steps": [
            f"{a}(x + {b}) = {c}",
            f"x + {b} = {c}/{a}",
            f"x + {b} = {d}",
            f"x = {d} - {b}",
            f"x = {e}",
        ],
        "slip3": lambda bad: [f"x + {b} = {bad}", f"x = {bad} - {b}", f"x = {bad - b}"],
        "slip5": lambda bad: [f"x = {bad}"],
        # invalid: distributes a to x but not to b
        "break2": [
            f"{a}x + {b} = {c}",
            f"{a}x = {c} - {b}",
            f"x = {c - b}/{a}",
            f"x = {(c - b) // a}",
        ],
        # invalid: adds b instead of subtracting it
        "break4": [f"x = {d} + {b}", f"x = {d + b}"],
        "_slip3_val": d,
        "_slip3_divisor": None,   # step 4 subtracts; no division follows
        "_slip5_val": e,
    }


def _both_sides(a, b, c, d, g, f, e):
    """ax + b = cx + d   ->   x = (d-b)/(a-c).  b is a multiple of g = a-c."""
    return {
        "question": f"Solve for x:  {a}x + {b} = {c}x + {d}",
        "steps": [
            f"{a}x + {b} = {c}x + {d}",
            f"{a}x - {c}x = {d} - {b}",
            f"{g}x = {f}",
            f"x = {f}/{g}",
            f"x = {e}",
        ],
        "slip3": lambda bad: [f"{g}x = {bad}", f"x = {bad}/{g}", f"x = {bad // g}"],
        "slip5": lambda bad: [f"x = {bad}"],
        # invalid: drops the b term entirely instead of moving it
        "break2": [
            f"{a}x - {c}x = {d}",
            f"{g}x = {d}",
            f"x = {d}/{g}",
            f"x = {d // g}",
        ],
        # invalid: multiplies instead of dividing
        "break4": [f"x = {f} * {g}", f"x = {f * g}"],
        "_slip3_val": f,
        "_slip3_divisor": g,
        "_slip5_val": e,
    }


def _make_template(rng):
    kind = rng.choice(["linear", "bracket", "both_sides"])

    if kind == "linear":
        # ax + b = c, with b a multiple of a so every broken path stays integral
        a = rng.choice([2, 3, 4, 5])
        e = rng.randint(2, 12)
        b = a * rng.choice([-3, -2, -1, 1, 2, 3])
        c = a * e + b
        d = c - b                      # == a*e
        return _linear(a, b, c, d, e)

    if kind == "bracket":
        # a(x + b) = c, with b a multiple of a
        a = rng.choice([2, 3, 4, 5])
        b = a * rng.choice([1, 2, 3])
        e = rng.randint(2, 12)
        d = e + b
        c = a * d
        return _bracket(a, b, c, d, e)

    # ax + b = cx + d, with g = a-c >= 2 (no degenerate "1x") and b a multiple of g
    a = rng.choice([6, 7, 8, 9])
    c = rng.choice([2, 3, 4])
    g = a - c
    while g < 2:
        a, c = rng.choice([6, 7, 8, 9]), rng.choice([2, 3, 4])
        g = a - c
    e = rng.randint(2, 10)
    b = g * rng.choice([1, 2])
    f = g * e
    d = f + b
    return _both_sides(a, b, c, d, g, f, e)


def _corrupt(value, rng, divisor=None):
    """A sign error or a small arithmetic slip -- never a no-op.

    If `divisor` is given, the corrupted value must remain divisible by it.
    Otherwise the NEXT step would render a non-exact division as an integer,
    injecting an unintended SECOND error and destroying the ground truth for
    "first error step". (Caught by validate_corpus.py, not by eye.)
    """
    if divisor:
        step = abs(divisor)
        bad = rng.choice([-value, value + step * rng.choice([-3, -2, -1, 1, 2, 3])])
        while bad == value:
            bad = value + step * rng.choice([-2, -1, 1, 2])
        return bad

    bad = rng.choice([-value, value + rng.choice([-3, -2, -1, 1, 2, 3])])
    while bad == value:
        bad = value + rng.choice([-2, -1, 1, 2])
    return bad


def build_item(rng, error_class):
    t = _make_template(rng)
    steps = list(t["steps"])

    if error_class == "correct":
        error_step = 0

    elif error_class == "slip":
        error_step = rng.choice(SLIP_STEPS)
        if error_step == 3:
            steps[2:5] = t["slip3"](_corrupt(t["_slip3_val"], rng, t["_slip3_divisor"]))
        else:
            steps[4:5] = t["slip5"](_corrupt(t["_slip5_val"], rng))

    elif error_class == "method_break":
        error_step = rng.choice(METHOD_STEPS)
        steps[1:5] = t["break2"] if error_step == 2 else steps[1:3] + t["break4"]

    else:
        raise ValueError(error_class)

    return {
        "question": t["question"],
        "steps": steps,
        "error_class": error_class,
        "error_step": error_step,
        "gt_mark": ground_truth_mark(error_class, error_step),
    }


def build_corpus(n_per_class=20, seed=17):
    rng = random.Random(seed)
    corpus = []
    for cls in ["correct", "slip", "method_break"]:
        for _ in range(n_per_class):
            corpus.append(build_item(rng, cls))
    rng.shuffle(corpus)
    for i, item in enumerate(corpus):
        item["id"] = i
    return corpus


if __name__ == "__main__":
    for item in build_corpus(n_per_class=2, seed=5):
        print(f"[{item['error_class']}] step={item['error_step']} gt={item['gt_mark']}")
        print("  Q:", item["question"])
        for j, s in enumerate(item["steps"], 1):
            print(f"   {j}. {s}")
        print()
