"""Checks for the binary and mixed Ackley objectives."""

import unittest

import numpy as np

from synthetic_experiment.ackley import (Ackley50Task, Ackley53Task, ackley_binary,
                                         ackley_mixed, sample_ackley50_tasks)
from synthetic_experiment.prompts import messages, parse_point, point_text


class AckleyBinaryTests(unittest.TestCase):
    def test_zero_is_optimal_and_scores_are_maximized(self) -> None:
        zero = np.zeros(50)
        one = np.ones(50)
        self.assertEqual(ackley_binary(zero), 0.0)
        self.assertGreater(ackley_binary(one), 0.0)
        self.assertEqual(Ackley50Task()(one), -ackley_binary(one))

    def test_batch_and_binary_validation(self) -> None:
        points = np.eye(50)
        self.assertEqual(ackley_binary(points).shape, (50,))
        self.assertTrue(np.allclose(ackley_binary(points), ackley_binary(points[0])))
        for invalid in (np.zeros(53), np.full(50, 0.5), np.full(50, np.nan)):
            with self.assertRaises(ValueError):
                ackley_binary(invalid)

    def test_additive_task_term_changes_the_optimum(self) -> None:
        task = Ackley50Task(task_t=0.37)
        self.assertTrue(np.array_equal(task.optimal_bits, Ackley50Task(task_t=0.37).optimal_bits))
        self.assertFalse(np.array_equal(task.optimal_bits, Ackley50Task(task_t=0.62).optimal_bits))
        self.assertAlmostEqual(task.raw(task.optimal_bits), task.optimum_value)
        self.assertGreater(task.raw(1 - task.optimal_bits), task.optimum_value)
        self.assertEqual(
            [task.task_id for task in sample_ackley50_tasks(3, seed=7)],
            [task.task_id for task in sample_ackley50_tasks(3, seed=7)],
        )

    def test_prompt_round_trip(self) -> None:
        point = Ackley50Task(0.37).optimal_bits.tolist()
        self.assertEqual(parse_point(point_text(point, "ackley50"), "ackley50"), point)
        self.assertEqual(len(messages(0.37, point, "ackley50")), 3)
        self.assertIsNone(parse_point("[0, 1]", "ackley50"))

    def test_mixed_53_objective_and_prompt(self) -> None:
        zero = np.zeros(53)
        self.assertEqual(ackley_mixed(zero), 0.0)
        self.assertGreater(ackley_mixed(np.r_[np.ones(50), [0.2, -0.3, 0.4]]), 0.0)
        task = Ackley53Task(0.37)
        optimum = np.r_[task.optimal_bits, np.zeros(3)]
        self.assertAlmostEqual(task.raw(optimum), task.optimum_value)
        self.assertEqual(len(task.bounds), 53)
        self.assertEqual(len(ackley_mixed(np.stack((zero, optimum)))), 2)
        self.assertEqual(parse_point(point_text(optimum, "ackley53"), "ackley53")[:50],
                         task.optimal_bits.tolist())
        for invalid in (np.zeros(50), np.r_[np.full(50, 0.5), np.zeros(3)],
                        np.r_[np.zeros(50), [1.1, 0, 0]]):
            with self.assertRaises(ValueError):
                ackley_mixed(invalid)



if __name__ == "__main__":
    unittest.main()
