"""The marking rule table.

This is the whole point of the artifact: the mark is COMPUTED here, in
deterministic code, from two judgements. It is never an LLM's opinion.

>>> IMPORTANT HONESTY NOTE <<<
CBSE does not publish a machine-readable marking scheme. This table is a
MODELLED convention, informed by (a) "error carried forward" being an
explicitly named construct in Cambridge/A-Level/IB mark schemes, and
(b) Homi's own public copy committing to step-wise marks.

The claim under test is "a grader can be held to a STATED step-marking rule",
NOT "this is CBSE's official rubric".
"""

MAX_MARK = 5

# Cap on marks earned before a method break. A student who breaks the method
# at step 4 keeps the 3 correct steps before it; they cannot reach full marks.
METHOD_BREAK_CAP = 3


def mark(first_error_step: int, method_valid_after_error: bool) -> int:
    """Compute the mark from the two judgements.

    first_error_step: 1-based index of the first broken step; 0 == no error.
    method_valid_after_error: given the student's OWN wrong value from that
        step, did they go on to apply valid algebra? (Error Carried Forward.)
    """
    if first_error_step == 0:
        return MAX_MARK

    if method_valid_after_error:
        # A slip: lose exactly one accuracy mark. The method still earns
        # its method marks under ECF.
        return MAX_MARK - 1

    # The method itself broke: keep marks for the correct steps that came
    # before it, and award nothing after.
    return min(first_error_step - 1, METHOD_BREAK_CAP)


def ground_truth_mark(error_class: str, error_step: int) -> int:
    """The mark that follows BY CONSTRUCTION from how the item was generated."""
    if error_class == "correct":
        return mark(0, True)
    if error_class == "slip":
        return mark(error_step, True)
    if error_class == "method_break":
        return mark(error_step, False)
    raise ValueError(f"unknown error_class: {error_class}")


# The policy text handed to BOTH arms, so the comparison isolates structure
# rather than information. The baseline is not disadvantaged by ignorance.
POLICY = f"""Marking policy (out of {MAX_MARK}):
- Marks come from the STEPS, not just the final answer.
- If every step is correct: {MAX_MARK}/{MAX_MARK}.
- If the student makes an arithmetic or sign SLIP at some step, but then
  applies a CORRECT method to their own (wrong) value, they lose only one
  accuracy mark: {MAX_MARK - 1}/{MAX_MARK}. This is "error carried forward".
- If the student applies an INVALID operation (broken method) at step k,
  they earn marks only for the correct steps before it: min(k-1, {METHOD_BREAK_CAP}).
  No credit is given for work that follows an invalid method."""
