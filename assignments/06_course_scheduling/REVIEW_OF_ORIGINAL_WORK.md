# Review of the earlier group draft (`original_group_work/`)

## What it was
A standalone CSP / backtracking implementation with MRV, LCV and AC-3, a small made-up course catalogue
(6 courses, quarters 1-4), an alarm Bayesian network, tests, a benchmark, and a short theory note.

## Strengths (kept)
* Clean, documented code; a working generic backtracking + AC-3 solver; unit tests that run.
* Correct AC-3 complexity argument, O(e d^3) — kept in the PDF (Section 0), credited to the draft.

## Problems found (each checked by running the code)
1. **Not the Stanford assignment.** It does not use Stanford's `util.py` CSP class, `courses.json`, profiles, requests,
   weights, units, or `None` values, so Stanford's grader cannot test it.
2. **A stated constraint is never enforced.** The catalogue defines `max_per_quarter` and a docstring promises a quarter
   limit, but no code uses it. Setting the cap to 1 still produced two courses in quarters 1 and 2.
3. **Default `solve()` returns the first solution, not the best one** (a weighted test CSP with best weight 5 returned weight 1).
4. **MRV does nothing without AC-3** (domains never shrink), and the benchmark showed MRV+LCV using more assignments
   (38) than plain backtracking (31); the benchmark also does not use the official 8-queens figures.
5. **Written part is generic** and answers none of the official written questions (1a, 1b, 3c, 4).
6. The alarm Bayesian network belongs to a different assignment; it was not part of the Course Scheduling assignment.

## What replaced it
All five programming tasks implemented on the official starter code (1c, 2a, 2b, 3a, 3b), the written answers, the 3c profile
and schedule, and a notebook that runs the official tests. Official basic autograder result: 10/10.
