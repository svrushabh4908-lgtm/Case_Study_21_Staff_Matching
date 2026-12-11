"""
Case Study 21 - Bipartite Matching for Staff Allocation
=======================================================

Problem
-------
Staff on the left, shifts on the right. An edge (staff, shift) means
"this staff member is eligible for this shift". Each staff member and each
shift can be used at most once. We want as many assignments as possible.

Input format (a plain Python dict):
    eligibility = {
        "Asha":  ["Mon-AM", "Mon-PM"],
        "Ben":   ["Mon-AM"],
        ...
    }
    shifts = ["Mon-AM", "Mon-PM", ...]      # optional full list of shifts

Output format (a dict):
    {"Asha": "Mon-PM", "Ben": "Mon-AM"}    # staff -> assigned shift
    Unmatched staff simply do not appear.

Algorithms provided:
    1. greedy_matching            - baseline (fast, not always best)
    2. augmenting_path_matching   - primary (Kuhn's algorithm, always maximum)
    2b. greedy_then_augment       - primary, improved (greedy start + Kuhn)
    3. brute_force_max_size       - oracle for tiny inputs (used only in tests)

Every algorithm also counts "operations" = number of edges it looked at,
so we can compare work done, not just time.
"""

import sys

sys.setrecursionlimit(100000)


# ---------------------------------------------------------------------------
# 1. BASELINE: greedy
# ---------------------------------------------------------------------------
def greedy_matching(eligibility):
    """Go through staff in input order. Give each one the FIRST eligible
    shift that is still free. Never change a decision later.

    Time:  O(V + E)   (each edge looked at at most once)
    Space: O(V)       (the 'taken' set and the result)
    """
    taken = set()          # shifts already used
    assignment = {}        # staff -> shift
    ops = 0
    for staff, shifts in eligibility.items():
        for shift in shifts:
            ops += 1
            if shift not in taken:
                taken.add(shift)
                assignment[staff] = shift
                break
    return assignment, ops


# ---------------------------------------------------------------------------
# 2. PRIMARY: augmenting paths (Kuhn's algorithm)
# ---------------------------------------------------------------------------
def augmenting_path_matching(eligibility):
    """For each staff member, try to find a shift for them.
    If the shift they want is already taken, ask the person holding it
    "can YOU move to another shift?" (recursively). If the chain of moves
    succeeds, everybody shifts along by one and one more person is matched.
    That chain is called an AUGMENTING PATH.

    Time:  O(V * E)   (one search per staff, each search is O(E))
    Space: O(V)       (owner map, visited set, recursion stack)
    """
    owner = {}             # shift -> staff currently holding it
    ops = [0]              # list so the inner function can change it

    def try_assign(staff, visited):
        for shift in eligibility[staff]:
            ops[0] += 1
            if shift in visited:
                continue
            visited.add(shift)
            # shift is free, OR the current holder can move somewhere else
            if shift not in owner or try_assign(owner[shift], visited):
                owner[shift] = staff
                return True
        return False

    for staff in eligibility:
        try_assign(staff, set())

    assignment = {staff: shift for shift, staff in owner.items()}
    return assignment, ops[0]


# ---------------------------------------------------------------------------
# 2b. IMPROVED PRIMARY: greedy first, then augmenting paths for the rest
# ---------------------------------------------------------------------------
def greedy_then_augment(eligibility):
    """Step 1: run greedy (cheap) to match most people.
    Step 2: for each staff member greedy could NOT place, search for an
    augmenting path exactly like Kuhn's algorithm.
    Same answer quality as augmenting_path_matching (always maximum),
    usually much less work, because few searches are needed.

    Time:  O(V * E) worst case, but only (unmatched after greedy) searches
    Space: O(V)
    """
    first, ops0 = greedy_matching(eligibility)
    owner = {shift: staff for staff, shift in first.items()}
    ops = [ops0]

    def try_assign(staff, visited):
        for shift in eligibility[staff]:
            ops[0] += 1
            if shift in visited:
                continue
            visited.add(shift)
            if shift not in owner or try_assign(owner[shift], visited):
                owner[shift] = staff
                return True
        return False

    for staff in eligibility:
        if staff not in first:
            try_assign(staff, set())

    assignment = {staff: shift for shift, staff in owner.items()}
    return assignment, ops[0]


# ---------------------------------------------------------------------------
# 3. ORACLE: brute force (only for tiny inputs, used to check the others)
# ---------------------------------------------------------------------------
def brute_force_max_size(eligibility):
    """Try every possible choice for every staff member (including 'no shift').
    Exponential time - only use with about 8 staff or fewer."""
    staff_list = list(eligibility)

    def best(i, used):
        if i == len(staff_list):
            return 0
        result = best(i + 1, used)                     # leave staff i unmatched
        for shift in eligibility[staff_list[i]]:
            if shift not in used:
                result = max(result, 1 + best(i + 1, used | {shift}))
        return result

    return best(0, frozenset())


# ---------------------------------------------------------------------------
# Validation rules (the correctness invariants we check on EVERY output)
# ---------------------------------------------------------------------------
def validate_matching(eligibility, assignment):
    """Returns a list of problems. Empty list = valid matching.
    Rule 1: every assigned staff member exists in the input.
    Rule 2: every assignment is eligible (edge exists).
    Rule 3: no shift is used twice (uniqueness).
    (Rule 4, each staff at most once, is automatic because it is a dict.)"""
    problems = []
    used = {}
    for staff, shift in assignment.items():
        if staff not in eligibility:
            problems.append(f"unknown staff {staff}")
            continue
        if shift not in eligibility[staff]:
            problems.append(f"{staff} is not eligible for {shift}")
        if shift in used:
            problems.append(f"{shift} given to both {used[shift]} and {staff}")
        used[shift] = staff
    return problems


def is_maximum(eligibility, assignment):
    """Independent check: a matching is maximum if NO augmenting path exists
    (Berge's theorem). We search with a simple BFS from every free staff."""
    owner = {shift: staff for staff, shift in assignment.items()}
    for start in eligibility:
        if start in assignment:
            continue
        seen_shifts = set()
        queue = [start]
        while queue:
            staff = queue.pop()
            for shift in eligibility[staff]:
                if shift in seen_shifts:
                    continue
                seen_shifts.add(shift)
                if shift not in owner:
                    return False          # found a path to a free shift
                queue.append(owner[shift])
    return True


if __name__ == "__main__":
    # The classic example where greedy makes a bad choice
    example = {
        "Asha": ["Mon-AM", "Mon-PM"],
        "Ben":  ["Mon-AM"],
        "Chen": ["Mon-PM", "Tue-AM"],
    }
    g, g_ops = greedy_matching(example)
    a, a_ops = augmenting_path_matching(example)
    h, h_ops = greedy_then_augment(example)
    print("Greedy          :", g, "size", len(g), "ops", g_ops)
    print("Augmenting path :", a, "size", len(a), "ops", a_ops)
    print("Greedy + augment:", h, "size", len(h), "ops", h_ops)
    print("Oracle max size :", brute_force_max_size(example))
