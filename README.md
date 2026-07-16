# homi-stepmarks

**A cheap LLM grader, handed 40 broken CBSE maths solutions, called 19 of them correct.**

Not "found the wrong step" — found **no** step. A student submits work with a sign error and the marker says 5/5.

And on **every single one** of the 20 solutions where the student's *method* was broken (they multiplied instead of dividing, dropped a term, mis-distributed), it awarded marks for method the student never used. Twenty out of twenty.

Splitting the marking task into two narrow judgements plus deterministic arithmetic fixed some of it — false-clean 47.5% → 30%, method over-crediting 100% → 85%. **It did not fix most of it.** The remaining 85% is not a prompting problem.

> ⚠️ **The corpus is synthetic, so these numbers are an optimistic bound — read [Why these numbers are too kind](#why-these-numbers-are-too-kind) before quoting any of them.**

---

## The measured result

`mistral-small-latest`, temperature 0, 60 items (20 correct / 20 slip / 20 method-break), seed 17, 0 parse failures. Every number below was measured by `python run.py`; raw output in [`results.json`](results.json).

| | baseline<br>*(one prompt)* | StepMarker<br>*(two judgements + code)* | delta |
|---|---|---|---|
| **False-clean rate** — broken solutions declared correct | **47.5%** (19/40) | **30.0%** (12/40) | **−17.5 pp** |
| **ECF over-credit** — method-break solutions given follow-through credit | **100%** (20/20) | **85%** (17/20) | **−15 pp** |
| Localization accuracy — exact step index | 68.3% | 71.7% | +3.3 pp |
| Mark MAE (out of 5) | 0.98 | 0.85 | −0.13 |
| Mark signed error | **+0.98** | **+0.78** | — |
| Exact mark rate | 43.3% | 50.0% | +6.7 pp |

## Three things I did not expect

### 1. It is too generous, not too harsh. I had it backwards.

I assumed a grader would see a wrong final answer and mark the whole solution wrong — robbing a student of method marks. **That never happened. Not once.** The slip under-credit rate is **0.0%** in both arms.

The error runs entirely the other way: **signed error +0.98**, i.e. the baseline hands out roughly one extra mark out of five, every time. This matches Mao et al., *RealMath-Eval* (arXiv [2606.10254](https://arxiv.org/abs/2606.10254)), which found SOTA judges *"award follow-through credit for non-existent logic"* while humans penalize strictly to rubric. I had the direction wrong and the literature had it right.

### 2. The mark can be right while the localization is wrong

Per-class, the failures are opposite and MAE hides both:

| | localization | MAE | what's happening |
|---|---|---|---|
| **correct** | 100% | 0.00 | trivial — both arms nail it |
| **slip** | **30%** | 0.70 | it misses the slip entirely and says "correct, 5/5". That is only 1 mark of error, so **MAE looks fine while the product promise fails.** |
| **method-break** | 75% | **2.25** | it *finds* the broken step, then marks it as if it were a harmless slip. Right place, wrong verdict, +2.25 marks too generous. |

On slips the grader is **right for the wrong reason**: a slip is 4/5 no matter *where* it happened, so "there's a slip somewhere, 4/5" scores well on marks while being wrong about the step. For a product whose promise is *"you get exactly where you went wrong"*, **30% is the number that matters, and MAE will never show it to you.**

### 3. Structure helps, but the hard part survives it

The design thesis was: don't let the model do the mark arithmetic. Ask it only (a) which step first breaks and (b) is the method after it still valid given the student's *own* wrong value — then compute the mark in code from a stated rule table.

It worked, partially. Biggest win: **method-break localization 75% → 90%**, and the "declared it clean" failure on those items went to zero. But **ECF over-crediting only fell 100% → 85%.** Judgement (b) — *"is this a slip or a broken method?"* — is genuinely hard, and decomposing the task did not make it easy. That question is where a real grader lives or dies, and it is not a prompt-engineering problem.

**StepMarker also regressed where the baseline was perfect:** on correct solutions, localization fell 100% → 90%. Made more suspicious, it started seeing errors that were not there. That is a real cost, and at 2 API calls per grade instead of 1 it is a cost paid twice.

## Why these numbers are too kind

**The corpus is synthetic, and that biases everything upward.** *RealMath-Eval* measures exactly this gap: judges score **MSE ~1.17 on synthetic solutions but ~2.96 on real student work**, because synthetic errors *"suffer from structural collapse into predictable, low-dimensional linear subspaces"* while real student errors do not. Surface-level style transfer does not close it.

My errors are injected by a script from five templates. They are *exactly* the predictable kind. **So a 47.5% false-clean rate is the optimistic bound. Real student work should be worse.**

This cuts both ways, and it is the reason the artifact is worth reading: **if your internal grader eval is also built on synthetic wrong answers — and it probably is, for the same reasons mine is — then it is flattering you by roughly the same mechanism.**

## Other things wrong with this

- **It is text-in; Homi is photo-in.** The real pipeline starts with OCR/VLM over handwriting, and that error compounds *before* any of this runs. I measured the marking layer with the hard part removed.
- **The rule table is a modelled convention, not CBSE's published scheme.** CBSE does not publish a machine-readable rubric. "Error carried forward" is an explicitly named construct in Cambridge/A-Level/IB mark schemes, and Homi's own copy commits to step-wise marks, so the convention is defensible — but the claim tested here is *"a grader can be held to a **stated** step-marking rule"*, **not** *"this is CBSE's official rubric."*
- **n = 60**, so a 15 pp delta is 3 items. Thin. The 100% → 85% ECF result rests on 20 items.
- **One model, one provider, one temperature.** Whether "structure substitutes for model strength" holds for a frontier model is untested — and if a bigger model closes the gap unaided, the thesis weakens a lot.
- **Class 8–10 linear algebra only.** Geometry and trig proofs are a different problem: the steps form a DAG of justifications, not a chain, so "the first broken step" isn't even well-defined the same way.

## The design

```
generate.py  → corpus with CONSTRUCTED ground truth (no annotator)
                    │
      ┌─────────────┴─────────────┐
      ▼                           ▼
 baseline.py                 stepmarker.py
 one prompt:                 (a) LLM: which step first breaks?
 "grade /5, which            (b) LLM: is the method after k valid
  step is wrong"                    GIVEN the student's own wrong value?
 model does the              (c) rules.py: mark computed in CODE
 arithmetic too                     from (a)+(b)
      │                           │
      └─────────────┬─────────────┘
                    ▼
                score.py
```

**Ground truth is constructed, not labelled.** We generate a correct derivation, inject an error at a *known* step of a *known* class, and propagate it forward. The correct mark then follows from the rule table by definition — there is no annotator to disagree with. `validate_corpus.py` mechanically proves each item contains *exactly* the injected error: no duplicated steps, no non-exact division rendered as an integer, no unintended second error. (It caught a real one: corrupting a value at step 3 could make step 5's division inexact, silently adding a second error and destroying the ground truth.)

**The two error classes are engineered to be confusable.** A `slip` (correct operation, wrong arithmetic — then correct method on their own wrong value) and a `method_break` (invalid operation) can produce *the same wrong final answer*. They are separable only by reading the method. That is precisely the discrimination step-wise marking requires — and, per the results, precisely the one that fails.

**Fairness:** both arms are handed the *same* marking policy text (`rules.POLICY`). The comparison isolates structure, not information.

## Run it

```bash
export MISTRAL_API_KEY=...        # never committed; .env is gitignored
python validate_corpus.py         # prove the corpus before spending calls
python run.py 20                  # 60 items, ~3 min, writes results.json
```

## What I'd do next

Ask for ~50 real, anonymised, teacher-marked scripts and re-run both arms. **The synthetic→real delta is the only number that decides whether any of this transfers**, and it is the one I cannot get from outside.

---

*Built against SuperKalam's [Homi](https://heyhomi.in/) (CBSE Classes 6–10, "Maths marks come from steps"). Not affiliated with SuperKalam. No student data was used — the corpus is entirely synthetic.*
