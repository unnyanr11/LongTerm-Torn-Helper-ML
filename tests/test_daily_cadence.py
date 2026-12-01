import math
import unittest
from datetime import date, timedelta

from long_term.ml_forecaster import build_supervised, daily_close_series


class DailyCadenceTests(unittest.TestCase):
    def test_target_is_exactly_fifteen_calendar_days_ahead(self):
        first = date(2024, 1, 1)
        rows = [(first + timedelta(days=i), 100 + i) for i in range(80) if i != 45]
        values = daily_close_series(rows)
        _, labels, origins, targets = build_supervised(values, 15, daily=True)
        self.assertTrue(len(origins))
        self.assertTrue(all(target - origin == 15 for origin, target in zip(origins, targets)))
        self.assertNotIn(45, targets)
        self.assertNotIn(45, origins)
        self.assertTrue(math.isclose(labels[0], math.log(values[targets[0]] / values[origins[0]])))
