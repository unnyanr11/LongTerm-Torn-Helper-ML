"""Daily long-term model competition and winner publication."""
import json
from datetime import timedelta

from .db import connect
from .ml_forecaster import daily_close_series, evaluate_ml_horizon, MIN_FEATURE_HISTORY
from .predict_daily import ANALYSIS_RANGES, FORECAST_HORIZONS
from .stock_universe import STOCKS
from .algorithm_registry import ensure_algorithm_registry, publish_algorithm

MODEL_NAME = "long_term_daily_model_training"
MODEL_VERSION = "2.0.0"


def run():
    processed = skipped = published_count = 0
    with connect() as conn:
        ensure_algorithm_registry(conn)
        for stock_id, symbol in STOCKS.items():
            with conn.cursor() as cur:
                cur.execute("select pg_try_advisory_xact_lock(%s)", (910000 + stock_id,))
                if not cur.fetchone()[0]:
                    skipped += 1
                    continue
                cur.execute(
                    """select trade_date, close_price from long_term.daily_prices
                       where stock_id=%s and is_complete=true
                         and close_price is not null and close_price>0
                       order by trade_date""",
                    (stock_id,),
                )
                rows = cur.fetchall()
                if len(rows) < MIN_FEATURE_HISTORY + 25:
                    print(f"{symbol}: insufficient daily history ({len(rows)})")
                    skipped += 1
                    continue

                origin = rows[-1][0]
                range_results = {}
                for range_name, range_days in ANALYSIS_RANGES:
                    range_start = origin - timedelta(days=range_days)
                    selected = [(day, price) for day, price in rows if range_start <= day <= origin]
                    prices = daily_close_series(selected)
                    horizons = {}
                    for horizon_name, horizon_days in FORECAST_HORIZONS:
                        horizons[horizon_name] = evaluate_ml_horizon(prices, horizon_days, daily=True)
                    range_results[range_name] = {
                        "analysis_range_days": range_days,
                        "observations": len(selected),
                        "horizons": horizons,
                    }

                metrics = {
                    "kind": "daily_model_training",
                    "price_cadence": "daily",
                    "data_through": origin.isoformat(),
                    "method": "chronological candidate competition and non-overlapping walk-forward holdout",
                    "candidate_models": ["ridge", "elastic_net", "random_forest",
                                         "extra_trees", "hist_gradient_boosting", "ensemble"],
                    "analysis_ranges": range_results,
                }
                cur.execute(
                    """insert into long_term.model_runs
                       (stock_id,model_name,model_version,data_through,training_start,
                        validation_start,test_start,metrics,status)
                       values (%s,%s,%s,%s,%s,%s,null,%s::jsonb,'research')
                       returning run_id""",
                    (stock_id, MODEL_NAME, MODEL_VERSION, origin, rows[0][0],
                     rows[min(26, len(rows)-1)][0], json.dumps(metrics)),
                )
                run_id = cur.fetchone()[0]

                for range_name, range_result in range_results.items():
                    range_days = int(range_result["analysis_range_days"])
                    for horizon_name, evaluation in range_result["horizons"].items():
                        family = evaluation.get("selected_model")
                        if evaluation.get("status") != "validated" or not family:
                            continue
                        horizon_days = dict(FORECAST_HORIZONS)[horizon_name]
                        result = publish_algorithm(
                            cur, stock_id=stock_id,
                            analysis_range_days=range_days,
                            horizon_days=horizon_days,
                            model_family=family,
                            data_through=origin,
                            source_model_run_id=run_id,
                            metrics={
                                "holdout": evaluation.get("holdout", {}),
                                "holdout_folds": evaluation.get("holdout_folds", 0),
                                "validation_rows": evaluation.get("validation_rows", 0),
                                "selection": evaluation.get("initial_selection", {}),
                                "training_run": str(run_id),
                                "price_cadence": "daily",
                            },
                        )
                        published_count += 1
                        print(f"{symbol} {range_name}/{horizon_name}: "
                              f"published algorithm {result['algorithm_id']} "
                              f"({family}) v{result['version']}")
                processed += 1
                print(f"{symbol}: training competition complete")
        conn.commit()
    print(f"Training complete: processed={processed}, skipped={skipped}, "
          f"algorithm_entries_published={published_count}")


if __name__ == "__main__":
    run()
