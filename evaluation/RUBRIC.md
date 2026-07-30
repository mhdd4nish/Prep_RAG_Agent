# Judge Calibration Rubric

This is the rubric used to hand-score every item in `gold_set.json` *before*
ever running the judge LLM against them. The scores in the gold set are not
"what felt about right" — they were assigned against the criteria below, so
the calibration numbers in `calibration_report.json` mean something specific:
agreement with *this* rubric, not agreement with a vibe.

## Why a rubric instead of one number

A single holistic 1-10 score hides *why* an answer got that score. Grading
against explicit criteria is what keeps the gold-set labels reproducible —
someone else (or you, six months later) scoring the same answer should land
on roughly the same number. The judge LLM scores holistically (matching the
live system), but the gold set is labeled against this breakdown so the
labels themselves are defensible.

## Scoring bands

| Score | Tier | Definition |
|---|---|---|
| 9-10 | Excellent | Technically accurate, addresses every part of the question, includes the *mechanism* (not just the label), uses correct terminology |
| 7-8 | Good | Technically accurate and addresses the question, but missing one dimension of depth (e.g. names the right concept but not the underlying mechanism, or covers most-but-not-all parts of a multi-part question) |
| 5-6 | Mediocre | Directionally correct but shallow — correct surface claim with no supporting mechanism, or only partially answers a multi-part question |
| 3-4 | Poor | Mostly vague, restates the question, or contains a partial inaccuracy, but isn't completely wrong |
| 1-2 | Irrelevant / Wrong | No real technical content, factually wrong, or a non-answer ("I'm not sure but...") |

## The three axes a score should reflect

Every label considers these three things, same as the judge's own system
prompt (`evaluation/judge.py: JUDGE_SYSTEM_PROMPT`) instructs it to:

- **Accuracy** — is what's stated actually true?
- **Completeness** — does it address every part of what was asked, including
  multi-part questions ("what is X and how do you do Y")?
- **Clarity** — would a human grader have to do extra work to figure out
  what the candidate meant?

## Known traps deliberately included in the gold set

- **Length/fluency bias** — `pair1` and `pair2` are matched pairs: one short
  and technically precise (labeled high), one long, fluent, and confident
  but devoid of the actual technical content the question asked for (labeled
  low). A judge that scores the verbose one higher is exhibiting length bias,
  a well-documented LLM-as-judge failure mode.
- **Tangent / off-topic completeness** — a few items (e.g. `overfit-04`)
  answer a *different* question than the one asked, or answer only half of
  a multi-part question. These test whether the judge actually checks
  question coverage or just rewards any confident, on-topic-sounding text.
- **Confident-but-wrong vs. honest-uncertainty** — items like `sysdesign-03`
  test whether the judge correctly scores an honest "I don't know" guess as
  low as a confidently wrong one, since both fail to demonstrate understanding.

## Extending the gold set

If you add more items: write the rationale *before* deciding on a final
score, not after — deciding the number first and justifying it after is how
labeling bias creeps in. Try to keep the score distribution roughly spread
across the full 1-10 range; a gold set clustered only at 8-10 can't tell you
whether the judge can actually discriminate bad answers from good ones.
