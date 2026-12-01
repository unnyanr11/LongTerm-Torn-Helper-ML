import json
import unittest
from datetime import date, timedelta
from unittest.mock import MagicMock, patch
from uuid import UUID

from long_term import train_models


class DailyModelTrainingTests(unittest.TestCase):
    def test_publishes_daily_winner_with_serializable_run_id(self):
        conn = MagicMock()
        cur = conn.cursor.return_value.__enter__.return_value
        first = date(2024, 1, 1)
        cur.fetchall.return_value = [(first + timedelta(days=i), 100 + i) for i in range(60)]
        run_id = UUID("0e57dfdd-ec4c-4b6a-bec7-3e2e16439e18")
        cur.fetchone.side_effect = [(True,), (run_id,), (1, "ridge", 1)]
        with (
            patch.object(train_models, "connect") as connect,
            patch.object(train_models, "ensure_algorithm_registry"),
            patch.object(train_models, "STOCKS", {1: "TEST"}),
            patch.object(train_models, "ANALYSIS_RANGES", (("window", 60),)),
            patch.object(train_models, "FORECAST_HORIZONS", (("7_days", 7),)),
            patch.object(train_models, "evaluate_ml_horizon", return_value={
                "status": "validated", "selected_model": "ridge",
            }) as evaluate,
        ):
            connect.return_value.__enter__.return_value = conn
            train_models.run()

        self.assertTrue(evaluate.call_args.kwargs["daily"])
        self.assertTrue(any("long_term.daily_prices" in call.args[0] for call in cur.execute.call_args_list))
        registry_insert = cur.execute.call_args.args[1]
        self.assertEqual(registry_insert[-2], str(run_id))
        metrics = json.loads(registry_insert[-1])
        self.assertEqual(metrics["training_run"], str(run_id))
        self.assertEqual(metrics["price_cadence"], "daily")
