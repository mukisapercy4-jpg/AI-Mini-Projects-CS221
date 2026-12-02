"""
Experiment & Benchmark Runner -- Assignment 6: Course Scheduling (CSP)
Stanford CS221 Spring 2026 -- hw6_scheduling
Author: Joseph Mary Yiga (Student No. 2500703615)

Run from this folder:
    python run_scheduling_experiments.py
"""

import contextlib
import io
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)

import util          # noqa: E402
import submission    # noqa: E402


def solve(csp, **flags):
    """Run BacktrackingSearch quietly; return (solver, milliseconds)."""
    solver = submission.BacktrackingSearch()
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        solver.solve(csp, **flags)
    return solver, (time.perf_counter() - t0) * 1000.0


def run_experiments():
    print("=" * 70)
    print("CS221 ASSIGNMENT 6: COURSE SCHEDULING (CSP) EXPERIMENTS")
    print("=" * 70)

    # 1. Solver ablation on 8-queens (the figures the assignment itself uses) ----
    print("\n[CSP BENCHMARK] 8-Queens solver ablation (finds ALL 92 solutions):")
    print(f"{'Configuration':<20} | {'Solutions':>9} | {'Backtrack calls':>15} | {'Time (ms)':>9}")
    print("-" * 66)
    for name, flags in [("Plain backtracking", {}),
                        ("MCV",                {'mcv': True}),
                        ("AC-3",               {'ac3': True}),
                        ("MCV + AC-3",         {'mcv': True, 'ac3': True})]:
        s, ms = solve(submission.create_nqueens_csp(8), **flags)
        assert s.numOptimalAssignments == 92
        print(f"{name:<20} | {s.numOptimalAssignments:9d} | {s.numOperations:15d} | {ms:9.2f}")

    # 2. How the search grows with board size -------------------------------------
    print("\n[SCALING] n-Queens, MCV + AC-3:")
    print(f"{'n':>3} | {'Solutions':>9} | {'Backtrack calls':>15} | {'Time (ms)':>9}")
    print("-" * 46)
    for n in range(4, 9):
        s, ms = solve(submission.create_nqueens_csp(n), mcv=True, ac3=True)
        print(f"{n:>3} | {s.numOptimalAssignments:9d} | {s.numOperations:15d} | {ms:9.2f}")

    # 3. Chain CSP: tree-structured, so work grows linearly -------------------------
    print("\n[CHAIN CSP] XOR chain (Problem 1c): calls grow as 2n + 1:")
    print(f"{'n':>4} | {'Solutions':>9} | {'Backtrack calls':>15}")
    print("-" * 36)
    for n in (4, 10, 50, 200):
        s, _ = solve(submission.create_chain_csp(n))
        print(f"{n:>4} | {s.numOptimalAssignments:9d} | {s.numOperations:15d}")

    # 4. Our Problem 3c schedule ------------------------------------------------------
    print("\n[COURSE SCHEDULE] Problem 3c profile (profile.txt), MCV + AC-3:")
    with contextlib.redirect_stdout(io.StringIO()):
        bulletin = util.CourseBulletin('courses.json')
        profile = util.Profile(bulletin, 'profile.txt')
        builder = submission.SchedulingCSPConstructor(bulletin, profile)
        csp = builder.get_basic_csp()
        builder.add_all_additional_constraints(csp)
    s, ms = solve(csp, mcv=True, ac3=True)
    print(f"  Best weight {s.optimalWeight}, {s.numOptimalAssignments} optimal schedules, "
          f"{s.numOperations} calls, {ms:.1f} ms")
    for assignment in s.allOptimalAssignments:
        schedule = util.extract_course_scheduling_solution(profile, assignment)
        if schedule:
            util.print_course_scheduling_solution(schedule)
            break

    print("=" * 70)
    print("Assignment 6 experiments completed successfully.")


if __name__ == "__main__":
    run_experiments()
