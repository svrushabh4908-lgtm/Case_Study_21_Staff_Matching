"""Tests for Case Study 21. Run with:  python -m unittest test_matching -v"""

import random
import unittest

from matching import (augmenting_path_matching, brute_force_max_size,
                      greedy_matching, greedy_then_augment, is_maximum,
                      validate_matching)


class HandWorkedExamples(unittest.TestCase):
    """Small cases worked out by hand. Expected answers are written in."""

    def test_greedy_blocks_larger_matching(self):
        # Asha takes Mon-AM first, so Ben (who can ONLY do Mon-AM) is stuck.
        g = {"Asha": ["Mon-AM", "Mon-PM"], "Ben": ["Mon-AM"]}
        greedy, _ = greedy_matching(g)
        best, _ = augmenting_path_matching(g)
        self.assertEqual(greedy, {"Asha": "Mon-AM"})                 # size 1
        self.assertEqual(best, {"Asha": "Mon-PM", "Ben": "Mon-AM"})  # size 2

    def test_three_staff_example(self):
        g = {"Asha": ["Mon-AM", "Mon-PM"], "Ben": ["Mon-AM"],
             "Chen": ["Mon-PM", "Tue-AM"]}
        self.assertEqual(len(greedy_matching(g)[0]), 2)
        self.assertEqual(len(augmenting_path_matching(g)[0]), 3)
        self.assertEqual(brute_force_max_size(g), 3)

    def test_perfect_matching_easy(self):
        g = {"A": ["S1"], "B": ["S2"], "C": ["S3"]}
        self.assertEqual(augmenting_path_matching(g)[0],
                         {"A": "S1", "B": "S2", "C": "S3"})


class ScenarioChecks(unittest.TestCase):
    """The checks the case study explicitly asks for."""

    def test_no_eligible_pairs(self):
        g = {"A": [], "B": [], "C": []}
        for algo in (greedy_matching, augmenting_path_matching,
                     greedy_then_augment):
            result, _ = algo(g)
            self.assertEqual(result, {})

    def test_empty_input(self):
        for algo in (greedy_matching, augmenting_path_matching):
            self.assertEqual(algo({})[0], {})

    def test_one_highly_constrained_staff(self):
        # Dana can only do S1, and Dana comes LAST. Everyone else is flexible
        # but S1 is listed first for them.
        g = {"A": ["S1", "S2"], "B": ["S1", "S3"], "C": ["S1", "S4"],
             "Dana": ["S1"]}
        greedy, _ = greedy_matching(g)
        best, _ = augmenting_path_matching(g)
        self.assertNotIn("Dana", greedy)          # greedy leaves Dana out
        self.assertEqual(best["Dana"], "S1")      # augmenting path fits Dana in
        self.assertEqual(len(best), 4)
        self.assertEqual(len(greedy_then_augment(g)[0]), 4)

    def test_more_staff_than_shifts(self):
        g = {"A": ["S1"], "B": ["S1"], "C": ["S1"]}
        self.assertEqual(len(augmenting_path_matching(g)[0]), 1)

    def test_more_shifts_than_staff(self):
        g = {"A": ["S1", "S2", "S3", "S4"]}
        self.assertEqual(len(augmenting_path_matching(g)[0]), 1)

    def test_greedy_trap_family(self):
        # First half of staff each grab the shift the second half needs.
        n = 10
        g = {}
        for i in range(n):
            g[f"F{i}"] = [f"T{i}", f"S{i}"]   # flexible: T listed first
        for i in range(n):
            g[f"R{i}"] = [f"T{i}"]            # rigid: can only do T
        self.assertEqual(len(greedy_matching(g)[0]), n)
        self.assertEqual(len(augmenting_path_matching(g)[0]), 2 * n)
        self.assertEqual(len(greedy_then_augment(g)[0]), 2 * n)


class ValidationRules(unittest.TestCase):
    """The validator must catch bad outputs (tests the tester)."""

    def test_validator_catches_ineligible(self):
        g = {"A": ["S1"]}
        self.assertTrue(validate_matching(g, {"A": "S2"}))

    def test_validator_catches_duplicate_shift(self):
        g = {"A": ["S1"], "B": ["S1"]}
        self.assertTrue(validate_matching(g, {"A": "S1", "B": "S1"}))

    def test_validator_catches_unknown_staff(self):
        self.assertTrue(validate_matching({"A": ["S1"]}, {"Z": "S1"}))

    def test_is_maximum_detects_non_maximum(self):
        g = {"Asha": ["Mon-AM", "Mon-PM"], "Ben": ["Mon-AM"]}
        self.assertFalse(is_maximum(g, {"Asha": "Mon-AM"}))
        self.assertTrue(is_maximum(g, {"Asha": "Mon-PM", "Ben": "Mon-AM"}))


class RandomAgainstOracle(unittest.TestCase):
    """500 random small graphs: compare with the brute-force oracle."""

    def test_random_small_graphs(self):
        rng = random.Random(21)
        for _ in range(500):
            n_staff = rng.randint(0, 7)
            n_shift = rng.randint(0, 7)
            p = rng.random()
            g = {f"P{i}": [f"S{j}" for j in range(n_shift) if rng.random() < p]
                 for i in range(n_staff)}
            for staff in g:
                rng.shuffle(g[staff])
            oracle = brute_force_max_size(g)
            best, _ = augmenting_path_matching(g)
            greedy, _ = greedy_matching(g)
            self.assertEqual(validate_matching(g, best), [])
            self.assertEqual(validate_matching(g, greedy), [])
            self.assertEqual(len(best), oracle)            # always optimal
            self.assertLessEqual(len(greedy), oracle)      # never better
            self.assertGreaterEqual(2 * len(greedy), oracle)  # at least half
            self.assertTrue(is_maximum(g, best))
            hybrid, _ = greedy_then_augment(g)
            self.assertEqual(validate_matching(g, hybrid), [])
            self.assertEqual(len(hybrid), oracle)


if __name__ == "__main__":
    unittest.main(verbosity=2)
