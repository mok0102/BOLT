"""Checks for the parametrized quadratic task family."""

import unittest

import numpy as np

from synthetic_experiment.prompts import messages, parse_point, point_text
from synthetic_experiment.quadratic import QuadraticTask


class QuadraticTests(unittest.TestCase):
    def test_context_and_optimum(self):
        first, second = QuadraticTask(0.1), QuadraticTask(0.2)
        self.assertNotEqual(first.coefficients, second.coefficients)
        self.assertEqual(first.coefficients, QuadraticTask(0.1).coefficients)
        self.assertAlmostEqual(first.coefficients[0], 1.1)
        self.assertAlmostEqual(second.coefficients[0], 1.2)
        self.assertLess(first.optimal_point[0], 0)
        self.assertLess(second.optimal_point[0], first.optimal_point[0])
        self.assertTrue(all(0.1 <= value <= 10.0 for value in first.coefficients))
        a2, a1, a0 = first.coefficients
        optimum = np.clip(-a1 / a2, -10.0, 10.0)
        np.testing.assert_allclose(first.optimal_point, [optimum] * 3)
        self.assertAlmostEqual(first.optimum_value, first.raw(first.optimal_point))
        self.assertAlmostEqual(first.raw(np.zeros(3)), a0)

    def test_prompt_and_coordinate_roundtrip(self):
        task = QuadraticTask(0.3)
        prompt = messages(task.task_t, objective="quadratic")[1]["content"]
        self.assertIn("task_t=0.30000000", prompt)
        self.assertNotIn("a2=", prompt)
        point = parse_point(point_text([-1, 2, 3], "quadratic"), "quadratic")
        self.assertEqual(point, [-1.0, 2.0, 3.0])
        self.assertIsNone(parse_point("[11, 0, 0]", "quadratic"))


if __name__ == "__main__":
    unittest.main()
