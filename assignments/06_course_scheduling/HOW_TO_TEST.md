# How to Test — Assignment 6: Course Scheduling (CSP)

**Author:** Joseph Mary Yiga (Student No. 2500703615)  
**Assignment:** Stanford CS221 Spring 2026, `hw6_scheduling`  
**Folder:** `06_course_scheduling_final/`

Python 3.12 is recommended. No extra packages are needed (standard library only).  
**Run every command from inside this folder**, because the code opens `courses.json` by relative path.

---

## Quick Start

```powershell
cd 06_course_scheduling_final
python test_scheduling.py
```

Expected output:
```text
Testing Problem 1c: chain CSP with XOR factors...
  [PASS] n-chain has exactly the two alternating solutions (0101.. and 1010..).
Testing Problem 2a: n-queens CSP...
  [PASS] 8-queens: 92 solutions in 2057 calls, all independently verified; 3-queens has none.
Testing Problem 2b: Most Constrained Variable...
  [PASS] MCV keeps all 92 solutions and cuts calls 2057 -> 1361.
Testing AC-3 lookahead...
  [PASS] MCV+AC-3 gives the same 92 solutions in only 739 calls.
Testing solver on util.py example CSPs...
  [PASS] Map colouring (18 colourings) and weighted CSP (best A=3, B=1, weight 1.0).
Testing Problem 3a: quarter constraints (profile3a.txt)...
  [PASS] 3 solutions, all respect the requested quarters (the unsatisfiable CS246 request is skipped).
Testing Problem 3b: unit constraints (profile3b*.txt)...
  [PASS] 15 / 9 / 1 / 1 solutions on the four official profiles, every one verified.
Testing that the per-quarter unit cap is enforced...
  [PASS] With maxUnits 3, no quarter in any solution has more than 3 units.
Testing Problem 3c: our own profile (profile.txt)...
  [PASS] 16 optimal schedules, weight 144, all valid; CS221 + CS229 land in Aut2027.
Running Stanford's official grader (basic tests)...
  [PASS] grader.py basic -> 10/10 points.

ALL COURSE SCHEDULING TESTS PASSED!
```

If any line fails you get an `AssertionError` that says which check broke and what value was expected.

---

## What each test checks

| # | Problem | What is verified |
|---|---------|------------------|
| 1 | 1c chain CSP | `n` variables, 2 optimal solutions (`0101…` / `1010…`), search calls = `2n + 1` |
| 2 | 2a n-queens | Known solution counts (n = 3, 4, 5, 6, 8 → 0, 2, 10, 4, 92); every 8-queens solution re-checked for row/column/diagonal clashes |
| 3 | 2b MCV | Same 92 solutions as plain search, but 1361 calls instead of 2057 |
| 4 | AC-3 | Same answers, fewer calls (739 with MCV + AC-3) |
| 5 | Solver sanity | Stanford's map-colouring (18 solutions) and weighted CSP (best weight 1.0) |
| 6 | 3a quarters | `profile3a.txt` gives 3 solutions; each checked by an independent verifier |
| 7 | 3b units | `profile3b/3b1/3b2/3b3.txt` give 15 / 9 / 1 / 1 solutions; each verified for offering, prerequisites, per-course and per-quarter units |
| 8 | Unit cap | Lowering `maxUnits` to 3 really stops any quarter exceeding 3 units |
| 9 | 3c profile | `profile.txt` gives best weight 144 with 16 optimal schedules, all valid |
| 10 | Official grader | `python grader.py basic` reports 10/10 |

---

## Run the official autograder on its own

```powershell
python grader.py            # all parts
python grader.py basic      # basic tests only
```

Expected ending:
```text
========== END GRADING [10/10 points + 0/0 extra credit]
```
Lines marked `???/N points (hidden test ungraded)` are normal: Stanford's hidden tests only check that the code
runs within the time limit, they do not score it.

---

## Run Benchmark Experiments

```powershell
python run_scheduling_experiments.py
```

This prints the 8-queens ablation (plain 2057 → MCV 1361 → AC-3 769 → MCV + AC-3 739 backtrack calls), how the
search scales with board size, the linear `2n + 1` growth of the chain CSP, and our Problem 3c schedule.
Compare the **call counts**, which are exact and repeatable; millisecond timings vary from machine to machine
(MCV and AC-3 do extra work per call, so they can be slower in wall-clock time on tiny problems even when they
make far fewer calls).

---

## Reproduce our Problem 3c schedule

```powershell
python run_p3.py profile.txt
```

Expected best schedule (weight 144):
```text
  Aut2027   3   CS221
  Aut2027   3   CS229
  Aut2027   3   CS224W
  Win2028   3   CS228
  Win2028   3   CS124
```
Other equally good schedules exist (16 optimal ones), so the exact list can differ in which one is shown.

---

## Run the notebook

```powershell
jupyter notebook 06_course_scheduling.ipynb
```
Use **Kernel → Restart & Run All**. It re-runs the code, the tests above, the 3c schedule and the autograder.

---

## Troubleshooting

* **`FileNotFoundError: courses.json`**: you are not inside this folder. `cd 06_course_scheduling_final` first.
* **`WARNING: missing prerequisite of CS221 -- CS106X ...`** when loading `profile.txt`: this is a harmless notice
  from Stanford's `util.py`. `courses.json` lists CS106B and CS106X as alternatives and we have taken CS106B.
  `test_scheduling.py` hides it; `run_p3.py` shows it.
* **`python` not found**: try `py` (Windows) or `python3` (Linux / macOS).
* **Tests fail after you edit code**: only `submission.py` was changed from Stanford's starter files, so restore the
  other files if you touched them. Use `original_group_work/` only for reference; it is not tested by these scripts.
