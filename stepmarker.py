"""Arm B -- StepMarker: two narrow judgements, then deterministic arithmetic.

The design thesis:
    The LLM should NOT be doing the mark arithmetic.
    Ask it only for the two judgements a model can actually make --
      (a) which step is the first one that breaks, and
      (b) is the method after that step still valid GIVEN the student's own
          wrong value (Error Carried Forward)
    -- and compute the mark from those in deterministic code (rules.py).

The payoff is auditability as much as accuracy: when StepMarker says 4/5 you
can point at the rule that produced it. When the baseline says 4/5 that is an
opinion.
"""
from llm import chat_json, render_steps
from rules import mark

LOCALIZE = """You are a maths teacher reading a student's solution.

Question: {question}

The student's solution, step by step:
{steps}

Find the FIRST step that contains an error. A step is in error if it does not
follow correctly from the step before it. Do not judge the solution by whether
the final answer is right -- judge each step against the one before it.

If every step is correct, answer 0.

Reply with JSON only:
{{"first_error_step": <integer>}}"""

METHOD_VALID = """You are a maths teacher applying "error carried forward" marking.

Question: {question}

The student's solution, step by step:
{steps}

Step {k} contains an error. That is already established -- do not re-check it.

Your ONLY question is about the steps AFTER step {k}:
Taking the student's own (incorrect) value from step {k} as given, did the
student go on to apply VALID algebra to it?

- Answer true if the later steps are the correct method applied to their own
  wrong number (they slipped, but the method held).
- Answer false if the student applied an INVALID operation -- for example
  dropping a term, mis-distributing, or multiplying where they should divide.

Ignore whether the final answer matches the correct answer. It will not.
If there are no steps after step {k}, answer true.

Reply with JSON only:
{{"method_valid_after_error": <true or false>}}"""


def grade(item):
    steps_text = render_steps(item)
    n = len(item["steps"])

    # (a) Localize the first broken step.
    parsed, raw = chat_json(LOCALIZE.format(question=item["question"], steps=steps_text))
    if parsed is None or "first_error_step" not in parsed:
        return {"ok": False, "raw": raw, "stage": "localize"}
    try:
        k = int(parsed["first_error_step"])
    except (TypeError, ValueError):
        return {"ok": False, "raw": raw, "stage": "localize"}

    if k <= 0 or k > n:
        # No error claimed (or an out-of-range index): mark is fully determined.
        return {"ok": True, "first_error_step": 0, "method_valid": True, "mark": mark(0, True)}

    # If the error is the LAST step, there is no subsequent method to
    # invalidate, so ECF is vacuously satisfied. Decide in code, save a call.
    if k == n:
        return {"ok": True, "first_error_step": k, "method_valid": True,
                "mark": mark(k, True), "vacuous": True}

    # (b) Is the method after step k valid given the student's own wrong value?
    parsed, raw = chat_json(
        METHOD_VALID.format(question=item["question"], steps=steps_text, k=k)
    )
    if parsed is None or "method_valid_after_error" not in parsed:
        return {"ok": False, "raw": raw, "stage": "method_valid"}

    valid = bool(parsed["method_valid_after_error"])

    # (c) The mark is COMPUTED, not opined.
    return {"ok": True, "first_error_step": k, "method_valid": valid, "mark": mark(k, valid)}
