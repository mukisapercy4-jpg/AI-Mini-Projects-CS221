"""
Unit Test Suite for Assignment 6: Course Scheduling (CSP)
Stanford CS221 Spring 2026 -- hw6_scheduling
Author: Joseph Mary Yiga (Student No. 2500703615)

These are OUR OWN tests, on top of Stanford's grader.py. They test the real
submission.py (problems 1c, 2a, 2b, 3a, 3b) and our Problem 3c profile.

Run from this folder:
    python test_scheduling.py
"""

import collections
import contextlib
import copy
import io
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)                       # util.CourseBulletin('courses.json') uses a relative path
sys.path.insert(0, HERE)

import util                          # noqa: E402  (Stanford's CSP / Course / Profile classes)
import submission                    # noqa: E402  (Stanford's starter + our implementations)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def solve(csp, **flags):
    """Run Stanford's BacktrackingSearch quietly and return the solver object."""
    solver = submission.BacktrackingSearch()
    with contextlib.redirect_stdout(io.StringIO()):
        solver.solve(csp, **flags)
    return solver


def verify_schedule(bulletin, profile, schedule, checkUnits=True):
    """
    Independent checker for a schedule [(quarter, course, units), ...].
    Same rules as Stanford's grader.verify_schedule (copied here because
    importing grader.py would run the whole autograder).
    Returns (ok, reason).
    """
    taking = {s[1]: s[0] for s in schedule}
    if len(taking) != len(schedule):
        return False, "course repeated"
    if not all(bulletin.courses[c].is_offered_in(q) for q, c, _ in schedule):
        return False, "course not offered in that quarter"
    for req in profile.requests:                     # requested quarters only
        if req.quarters and not all(q in req.quarters for q, c, _ in schedule if c in req.cids):
            return False, "course taken at wrong time"
    for req in profile.requests:                     # at most one course per "A or B" request
        if len(req.cids) > 1 and len([1 for _, c, _ in schedule if c in req.cids]) > 1:
            return False, "more than one course of an 'or' request taken"
    for req in profile.requests:                     # prerequisites come in an earlier quarter
        hit = [s for s in schedule if s[1] in req.cids]
        if not req.prereqs or not hit:
            continue
        quarter = hit[0][0]
        for pre in req.prereqs:
            if pre in profile.taking:
                if pre not in taking:
                    return False, "prerequisite not scheduled"
                if profile.quarters.index(quarter) <= profile.quarters.index(taking[pre]):
                    return False, "course taken before its prerequisite"
    if not checkUnits:
        return True, "ok"
    for q, c, u in schedule:                         # per-course unit bounds
        course = bulletin.courses[c]
        if not (course.minUnits <= u <= course.maxUnits):
            return False, "per-course units out of bounds"
    load = collections.Counter()
    for q, c, u in schedule:
        load[q] += u
    if not all(profile.minUnits <= load[q] <= profile.maxUnits for q in profile.quarters):
        return False, "quarter unit load outside [minUnits, maxUnits]"
    return True, "ok"


def build(bulletin, profile_file, add, **flags):
    """Profile file -> CSP -> solve. Returns (profile, solver)."""
    with contextlib.redirect_stdout(io.StringIO()):      # hides Stanford's "missing prerequisite" notices
        profile = util.Profile(bulletin, profile_file)
        builder = submission.SchedulingCSPConstructor(bulletin, copy.deepcopy(profile))
        csp = builder.get_basic_csp()
        add(builder, csp)
    return profile, solve(csp, **flags)


def all_valid(bulletin, profile, solver, check_units):
    """Check EVERY solution the solver found with the independent verifier."""
    bad = []
    with contextlib.redirect_stdout(io.StringIO()):
        for assignment in solver.allAssignments:
            schedule = util.extract_course_scheduling_solution(profile, assignment)
            ok, why = verify_schedule(bulletin, profile, schedule, check_units)
            if not ok:
                bad.append(why)
    return bad


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #

def run_tests():
    with contextlib.redirect_stdout(io.StringIO()):
        bulletin = util.CourseBulletin('courses.json')

    # 1. Problem 1c: chain CSP with XOR factors -------------------------------
    print("Testing Problem 1c: chain CSP with XOR factors...")
    for n in (1, 2, 4, 10):
        s = solve(submission.create_chain_csp(n))
        assert s.numOptimalAssignments == 2, f"n={n}: expected 2 alternating solutions"
        assert s.optimalWeight == 1, f"n={n}: expected weight 1"
        assert s.numOperations == 2 * n + 1, f"n={n}: expected {2 * n + 1} calls, got {s.numOperations}"
    s = solve(submission.create_chain_csp(4))
    found = sorted(tuple(a.values()) for a in s.allAssignments)
    assert found == [(0, 1, 0, 1), (1, 0, 1, 0)], f"unexpected solutions {found}"
    print("  [PASS] n-chain has exactly the two alternating solutions (0101.. and 1010..).")

    # 2. Problem 2a: n-queens CSP ----------------------------------------------
    print("Testing Problem 2a: n-queens CSP...")
    known = {3: 0, 4: 2, 5: 10, 6: 4, 8: 92}          # well-known solution counts
    for n, count in known.items():
        s = solve(submission.create_nqueens_csp(n))
        assert s.numOptimalAssignments == count, f"n={n}: expected {count}, got {s.numOptimalAssignments}"
    s = solve(submission.create_nqueens_csp(8))
    assert s.numOperations == 2057, f"expected 2057 backtrack calls, got {s.numOperations}"
    for a in s.allAssignments:                         # independent check: no two queens attack
        cols = [a[f'Q{r}'] for r in range(8)]
        for r1 in range(8):
            for r2 in range(r1 + 1, 8):
                assert cols[r1] != cols[r2], "two queens share a column"
                assert abs(cols[r1] - cols[r2]) != r2 - r1, "two queens share a diagonal"
    print("  [PASS] 8-queens: 92 solutions in 2057 calls, all independently verified; 3-queens has none.")

    # 3. Problem 2b: MCV heuristic ----------------------------------------------
    print("Testing Problem 2b: Most Constrained Variable...")
    plain = solve(submission.create_nqueens_csp(8))
    mcv = solve(submission.create_nqueens_csp(8), mcv=True)
    assert mcv.numOptimalAssignments == plain.numOptimalAssignments == 92, "MCV must not change the answers"
    assert mcv.numOperations == 1361, f"expected 1361 calls with MCV, got {mcv.numOperations}"
    assert mcv.numOperations < plain.numOperations, "MCV should reduce the search"
    print(f"  [PASS] MCV keeps all 92 solutions and cuts calls {plain.numOperations} -> {mcv.numOperations}.")

    # 4. AC-3 lookahead (provided by Stanford, used by our MCV runs) -------------
    print("Testing AC-3 lookahead...")
    ac3 = solve(submission.create_nqueens_csp(8), ac3=True)
    both = solve(submission.create_nqueens_csp(8), mcv=True, ac3=True)
    assert ac3.numOptimalAssignments == both.numOptimalAssignments == 92, "AC-3 must not change the answers"
    assert both.numOperations < mcv.numOperations < plain.numOperations
    assert solve(submission.create_nqueens_csp(3), ac3=True).numOptimalAssignments == 0
    print(f"  [PASS] MCV+AC-3 gives the same 92 solutions in only {both.numOperations} calls.")

    # 5. Solver on Stanford's own example CSPs -----------------------------------
    print("Testing solver on util.py example CSPs...")
    m = solve(util.create_map_coloring_csp())
    assert m.numOptimalAssignments == 18, f"map colouring: expected 18, got {m.numOptimalAssignments}"
    w = solve(util.create_weighted_csp())
    assert w.optimalAssignment == {'A': 3, 'B': 1} and w.optimalWeight == 1.0, "weighted CSP best = A=3,B=1"
    print("  [PASS] Map colouring (18 colourings) and weighted CSP (best A=3, B=1, weight 1.0).")

    # 6. Problem 3a: quarter constraints ------------------------------------------
    print("Testing Problem 3a: quarter constraints (profile3a.txt)...")
    profile, s = build(bulletin, 'profile3a.txt', lambda b, c: b.add_quarter_constraints(c))
    assert s.numOptimalAssignments == 3, f"expected 3 solutions, got {s.numOptimalAssignments}"
    bad = all_valid(bulletin, profile, s, check_units=False)
    assert not bad, f"invalid schedules: {bad}"
    print("  [PASS] 3 solutions, all respect the requested quarters (the unsatisfiable CS246 request is skipped).")

    # 7. Problem 3b: unit constraints ----------------------------------------------
    print("Testing Problem 3b: unit constraints (profile3b*.txt)...")
    profile, s = build(bulletin, 'profile3b.txt', lambda b, c: b.add_unit_constraints(c))
    assert s.numOptimalAssignments == 15, f"expected 15 solutions, got {s.numOptimalAssignments}"
    assert not all_valid(bulletin, profile, s, check_units=True), "profile3b: invalid schedule found"
    for name, expected, uses_all, flags in [('profile3b1.txt', 9, False, {}),
                                            ('profile3b2.txt', 1, True, {}),
                                            ('profile3b3.txt', 1, True, {'mcv': True, 'ac3': True})]:
        add = (lambda b, c: b.add_all_additional_constraints(c)) if uses_all \
            else (lambda b, c: b.add_unit_constraints(c))
        profile, s = build(bulletin, name, add, **flags)
        assert len(s.allAssignments) == expected, f"{name}: expected {expected}, got {len(s.allAssignments)}"
        assert not all_valid(bulletin, profile, s, check_units=True), f"{name}: invalid schedule found"
    print("  [PASS] 15 / 9 / 1 / 1 solutions on the four official profiles, every one verified.")

    # 8. Unit cap really is enforced (the bug found in the earlier group draft) ----
    print("Testing that the per-quarter unit cap is enforced...")
    text = open('profile3b.txt').read().replace('minUnits 6', 'minUnits 0').replace('maxUnits 6', 'maxUnits 3')
    with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False, dir=HERE) as f:
        f.write(text)
        tmp = f.name
    try:
        profile, s = build(bulletin, os.path.basename(tmp), lambda b, c: b.add_unit_constraints(c))
        assert s.numOptimalAssignments > 0, "a 3-unit cap should still allow some schedule"
        for a in s.allAssignments:
            sched = util.extract_course_scheduling_solution(profile, a)
            load = collections.Counter()
            for q, c, u in sched:
                load[q] += u
            assert all(v <= 3 for v in load.values()), f"unit cap of 3 broken: {dict(load)}"
    finally:
        os.remove(tmp)
    print("  [PASS] With maxUnits 3, no quarter in any solution has more than 3 units.")

    # 9. Problem 3c: our own profile -------------------------------------------------
    print("Testing Problem 3c: our own profile (profile.txt)...")
    with contextlib.redirect_stdout(io.StringIO()):          # hides Stanford's CS106X info warning
        profile = util.Profile(bulletin, 'profile.txt')
        builder = submission.SchedulingCSPConstructor(bulletin, profile)
        csp = builder.get_basic_csp()
        builder.add_all_additional_constraints(csp)
    s = solve(csp, mcv=True, ac3=True)
    assert s.optimalAssignment, "profile.txt should be satisfiable"
    assert s.optimalWeight == 144.0, f"expected best weight 144, got {s.optimalWeight}"
    assert s.numOptimalAssignments == 16, f"expected 16 optimal schedules, got {s.numOptimalAssignments}"
    for a in s.allOptimalAssignments:
        sched = util.extract_course_scheduling_solution(profile, a)
        ok, why = verify_schedule(bulletin, profile, sched, True)
        assert ok, f"3c schedule invalid: {why}"
        courses = {c: q for q, c, _ in sched}
        assert courses.get('CS221') == 'Aut2027' and courses.get('CS229') == 'Aut2027', \
            "CS221 and CS229 were requested for Autumn 2027"
    print("  [PASS] 16 optimal schedules, weight 144, all valid; CS221 + CS229 land in Aut2027.")

    # 10. Official autograder ----------------------------------------------------------
    print("Running Stanford's official grader (basic tests)...")
    result = subprocess.run([sys.executable, 'grader.py', 'basic'], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-500:]
    assert "10/10 points" in result.stdout, "autograder did not give 10/10"
    print("  [PASS] grader.py basic -> 10/10 points.")

    print("\nALL COURSE SCHEDULING TESTS PASSED!")


if __name__ == "__main__":
    run_tests()
