"""Arm A -- the baseline: ONE prompt, the model does everything, including the
mark arithmetic.

FAIRNESS: the baseline is handed the SAME marking policy as StepMarker (from
rules.POLICY). The comparison therefore isolates STRUCTURE, not information.
The baseline is not disadvantaged by ignorance of the rules.
"""
from llm import chat_json, render_steps
from rules import POLICY

PROMPT = """You are a maths teacher marking a student's handwritten solution.

{policy}

Question: {question}

The student's solution, step by step:
{steps}

Mark this solution. Identify the first step that contains an error (use 0 if
every step is correct), and award the mark.

Reply with JSON only:
{{"first_error_step": <integer>, "mark": <integer 0-{max_mark}>}}"""


def grade(item, max_mark=5):
    prompt = PROMPT.format(
        policy=POLICY,
        question=item["question"],
        steps=render_steps(item),
        max_mark=max_mark,
    )
    parsed, raw = chat_json(prompt)
    if parsed is None:
        return {"ok": False, "raw": raw}
    try:
        return {
            "ok": True,
            "first_error_step": int(parsed["first_error_step"]),
            "mark": max(0, min(max_mark, int(parsed["mark"]))),
        }
    except (KeyError, TypeError, ValueError):
        return {"ok": False, "raw": raw}
