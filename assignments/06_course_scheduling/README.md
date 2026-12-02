# Assignment 6 — Course Scheduling (CSP)  [Stanford CS221 Spring 2026, hw6_scheduling]

**Author:** Joseph Mary Yiga (Student No. 2500703615) — Makerere University, AI mini-projects (CSC 2114)

## Run it
Python 3.12 recommended. From this folder:

    python test_scheduling.py      # our own test suite (10 checks, ends with ALL ... TESTS PASSED!)
    python grader.py               # official autograder (basic tests: 10/10)
    python run_scheduling_experiments.py   # benchmarks: MCV / AC-3 ablation, scaling, 3c schedule
    python run_p3.py profile.txt   # our Problem 3c schedule
    jupyter notebook 06_course_scheduling.ipynb   # the notebook section for the group notebook

## Files
| File | What it is |
|---|---|
| `06_course_scheduling.ipynb` | Notebook section: code, explanations, tests, 3c schedule, autograder run |
| `submission.py` | Stanford's starter + our implementations (1c, 2a, 2b, 3a, 3b) — the file the grader tests |
| `profile.txt` | Our Problem 3c profile |
| `test_scheduling.py` | Our own automated tests for 1c, 2a, 2b, 3a, 3b, 3c + the official grader (see `HOW_TO_TEST.md`) |
| `HOW_TO_TEST.md` | Step-by-step testing guide with expected output |
| `run_scheduling_experiments.py` | Benchmark runner (plain vs MCV vs AC-3 on 8-queens, scaling, our 3c schedule) |
| `written/06_course_scheduling_written.pdf` | Written answers (1a, 1b, 3c, Problem 4 prompt) to merge into the group PDF — set in Calibri |
| `util.py`, `courses.json`, `grader.py`, `graderUtil.py`, `run_p*.py`, `profile*.txt` | Unchanged Stanford helper files |
| `original_group_work/` | Teammate's earlier draft, kept exactly as received |
| `REVIEW_OF_ORIGINAL_WORK.md` | What was reviewed, what was kept, what changed |

Only `submission.py` was changed among Stanford's files. New files added by us: `test_scheduling.py`, `run_scheduling_experiments.py`, `HOW_TO_TEST.md`.
