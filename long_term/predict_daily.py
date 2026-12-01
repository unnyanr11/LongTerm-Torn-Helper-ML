"""Daily multi-window, multi-horizon long-term stock forecasts.

Uses completed UTC daily closes. Every
lookback/horizon combination is evaluated independently. Sparse windows are
recorded as insufficient rather than padded or fabricated.
"""
import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from datetime import datetime, timedelta, timezone

import numpy as np
from threadpoolctl import threadpool_limits

from .db import connect
from .calibration import (apply_calibration, calibrate_matured_forecasts,
                          get_active_calibration)
from .ml_forecaster import (cache_origin_features, evaluate_ml_horizon, daily_close_series, ROUND_TRIP_COST, MIN_EXPECTED_NET_RETURN)
from .portfolio import build_portfolio_research
from .stock_universe import STOCKS
from .algorithm_registry import ensure_algorithm_registry

MODEL_NAME = "multi_model_daily_ml_forecast"
MODEL_VERSION = "6.0.0"
DUE_HOURS = 24
MIN_TRAIN_POINTS = 26
MIN_VALIDATION_POINTS = 3

# Approximate calendar-month lengths in days.
ANALYSIS_RANGES = (
    ("1_month", 30),
    ("2_months", 60),
    ("3_months", 90),
    ("6_months", 180),
    ("9_months", 270),
    ("1_year", 365),
    ("1_year_6_months", 548),
    ("2_years", 730),
    ("2_years_6_months", 913),
    ("3_years", 1095),
    ("3_years_6_months", 1278),
    ("4_years", 1461),
    ("5_years", 1826),
)

FORECAST_HORIZONS = (
    ("1_week", 7),
    ("15_days", 15),
    ("1_month", 30),
    ("2_months", 60),
    ("3_months", 90),
    ("6_months", 180),
    ("1_year", 365),
)


def _fit_predict(prices, horizon_days):
    values = np.asarray(prices, dtype=float)
    if len(values) < MIN_TRAIN_POINTS or np.any(values <= 0):
        raise ValueError("Insufficient or invalid prices for trend fit")
    x = np.arange(len(values), dtype=float)
    slope, intercept = np.polyfit(x, np.log(values), 1)
    prediction = math.exp(intercept + slope * (len(values) - 1 + horizon_days))
    return max(prediction, 0.000001)


def _range_rows(rows, cutoff, days):
    start = cutoff - timedelta(days=days)
    return [(week, price) for week, price in rows if week >= start and week <= cutoff]



def _forecast_signal(predicted_price, origin_price, validation):
    """Apply live signal costs separately from accuracy-only holdout validation.

    Backtesting establishes whether the forecast model is accurate. Live signal
    eligibility still applies the configured round-trip cost and net-return gate.
    """
    if not isinstance(validation, dict) or validation.get("status") != "validated":
        return "wait"
    try:
        predicted = float(predicted_price)
        origin = float(origin_price)
    except (TypeError, ValueError):
        return "wait"
    if not math.isfinite(predicted) or not math.isfinite(origin) or predicted <= 0 or origin <= 0:
        return "wait"
    expected_return = predicted / origin - 1.0
    required_gross = ROUND_TRIP_COST + MIN_EXPECTED_NET_RETURN
    if expected_return >= required_gross:
        return "buy"
    if expected_return <= -required_gross:
        return "sell"
    return "wait"



def _write_portfolio_allocations(conn, now):
    """Persist research-only, cost-aware allocations for each forecast horizon.

    A missing additive migration is non-fatal to ordinary stock predictions;
    the savepoint keeps the surrounding prediction transaction usable.
    """

    with conn.cursor() as cur:
        cur.execute("SAVEPOINT portfolio_research")
        try:
            for _horizon_name, horizon_days in FORECAST_HORIZONS:
                cur.execute(
                    """select distinct on (f.stock_id)
                              f.stock_id, f.origin_price, f.predicted_price,
                              f.validation, f.origin_week
                       from long_term.forecasts f
                       where f.analysis_range_days = 365
                         and f.validation->>'price_cadence' = 'daily'
                         and f.horizon_days = %s
                         and f.issued_at >= now() - interval '2 days'
                       order by f.stock_id, f.issued_at desc, f.forecast_id desc""",
                    (horizon_days,),
                )
                forecasts = cur.fetchall()
                if not forecasts:
                    print(f"Portfolio {horizon_days}d: no recent one-year-range forecasts")
                    continue

                stock_ids = [int(row[0]) for row in forecasts]
                snapshot_date = max(row[4] for row in forecasts)
                cur.execute(
                    """select stock_id, trade_date, close_price
                       from long_term.daily_prices
                       where stock_id = any(%s)
                         and trade_date >= %s - interval '730 days'
                         and trade_date <= %s
                         and is_complete = true
                         and close_price is not null and close_price > 0
                       order by stock_id, trade_date""",
                    (stock_ids, snapshot_date, snapshot_date),
                )
                daily_rows = cur.fetchall()
                forecast_inputs = [
                    {
                        "stock_id": row[0],
                        "origin_price": row[1],
                        "predicted_price": row[2],
                        "validation": row[3],
                    }
                    for row in forecasts
                ]
                result = build_portfolio_research(
                    forecast_inputs,
                    daily_rows,
                    horizon_days,
                    daily=True,
                    round_trip_cost=ROUND_TRIP_COST,
                    minimum_net_return=MIN_EXPECTED_NET_RETURN,
                )
                allocations = result.get("allocations", {})
                metrics = {
                    key: value for key, value in result.items()
                    if key not in ("allocations", "weights", "expected_net_returns_by_stock")
                }
                cur.execute(
                    """insert into long_term.portfolio_allocations
                       (snapshot_week, analysis_range_days, horizon_days, status,
                        eligible_assets, allocations, metrics)
                       values (%s,365,%s,%s,%s,%s::jsonb,%s::jsonb)
                       on conflict (snapshot_week, analysis_range_days, horizon_days)
                       do update set status=excluded.status,
                         eligible_assets=excluded.eligible_assets,
                         allocations=excluded.allocations,
                         metrics=excluded.metrics,
                         created_at=now()""",
                    (
                        snapshot_date, horizon_days, result["status"],
                        int(result.get("eligible_assets", 0)),
                        json.dumps(allocations), json.dumps(metrics),
                    ),
                )
                print(
                    f"Portfolio {horizon_days}d: {result['status']}; "
                    f"{result.get('eligible_assets', 0)} eligible assets; "
                    f"{len(allocations)} allocated positions"
                )
            cur.execute("RELEASE SAVEPOINT portfolio_research")
        except Exception as exc:
            cur.execute("ROLLBACK TO SAVEPOINT portfolio_research")
            cur.execute("RELEASE SAVEPOINT portfolio_research")
            print(
                "Portfolio research skipped without interrupting forecasts: "
                f"{type(exc).__name__}: {exc}"
            )

_database_slots = None


def _initialize_worker(database_slots):
    global _database_slots
    _database_slots = database_slots


def _forecast_is_due(cur, stock_id, now):
    cur.execute(
        """select max(created_at) from long_term.model_runs
           where stock_id = %s and model_name = %s""",
        (stock_id, MODEL_NAME),
    )
    last_run = cur.fetchone()[0]
    return not last_run or last_run <= now - timedelta(hours=DUE_HOURS)


def _load_forecast_inputs(cur, now):
    cur.execute(
        """with recent as (
               select distinct stock_id from long_term.model_runs
               where model_name = %s and created_at > %s
           )
           select p.stock_id, p.trade_date, p.close_price
           from long_term.daily_prices p
           left join recent r on r.stock_id = p.stock_id
           where p.stock_id = any(%s) and r.stock_id is null and p.is_complete
             and p.close_price > 0
           order by p.stock_id, p.trade_date""",
        (MODEL_NAME, now - timedelta(hours=DUE_HOURS), list(STOCKS)),
    )
    histories = {}
    for stock_id, day, price in cur.fetchall():
        histories.setdefault(stock_id, []).append((day, price))

    cur.execute(
        """select stock_id, analysis_range_days, horizon_days, model_family, version
           from long_term.stock_algorithm_registry
           where stock_id = any(%s) and metrics->>'price_cadence' = 'daily'""",
        (list(histories),),
    )
    algorithms = {}
    for stock_id, range_days, horizon_days, family, version in cur.fetchall():
        algorithms.setdefault(stock_id, {})[(range_days, horizon_days)] = {
            "model_family": family, "version": version,
        }
    return histories, algorithms


def _predict_stock(stock_id, symbol, now, rows, active_algorithms):
    with threadpool_limits(limits=1):
        return _fit_and_save_stock(stock_id, symbol, now, rows, active_algorithms)


def _fit_and_save_stock(stock_id, symbol, now, rows, active_algorithms):
    forecasts_written = 0
    if len(rows) < MIN_TRAIN_POINTS:
        print(f"{symbol}: skipped; only {len(rows)} complete daily observations", flush=True)
        return None

    print(f"{symbol}: evaluating {len(rows)} complete daily observations", flush=True)
    origin_week = rows[-1][0]
    origin_price = float(rows[-1][1])
    range_results = {}
    features_at = cache_origin_features(daily_close_series(rows))

    for range_name, range_days in ANALYSIS_RANGES:
        selected = _range_rows(rows, origin_week, range_days)
        prices = daily_close_series(selected)
        result = {
            "analysis_range": range_name,
            "analysis_range_days": range_days,
            "observations": len(selected),
            "first_observation": selected[0][0].isoformat() if selected else None,
            "status": "insufficient_data",
        }

        if len(prices) >= MIN_TRAIN_POINTS:
            result["status"] = "research"
            offset = (selected[0][0] - rows[0][0]).days

            for horizon_name, horizon_days in FORECAST_HORIZONS:
                registry_entry = active_algorithms.get((range_days, horizon_days))
                horizon_validation = evaluate_ml_horizon(
                    prices, horizon_days, daily=True,
                    features_at=lambda origin: features_at(offset + origin),
                    preferred_model=(registry_entry["model_family"] if registry_entry else None),
                )
                predicted = horizon_validation.get("latest_predicted_price")
                if predicted is None:
                    continue

                forecast_validation = {
                    "analysis_range": range_name,
                    "analysis_range_days": range_days,
                    "forecast_horizon": horizon_name,
                    "requested_horizon_days": horizon_days,
                    "effective_horizon_days": horizon_days,
                    "price_cadence": "daily",
                    "horizon_validation": horizon_validation,
                    "selected_model": horizon_validation.get("selected_model"),
                    "selected_algorithm_id": horizon_validation.get("selected_algorithm_id"),
                    "algorithm_selection_source": horizon_validation.get("algorithm_selection_source"),
                    "algorithm_registry_version": (registry_entry.get("version") if registry_entry else None),
                    "holdout_metrics": horizon_validation.get("holdout"),
                    "observations": len(prices),
                    "data_through": origin_week.isoformat(),
                    "note": "Projection from completed UTC daily closes.",
                }
                result.setdefault("forecasts", []).append(horizon_name)
                pending_forecasts = result.setdefault("_pending", [])
                pending_forecasts.append((
                    range_days, horizon_days, float(predicted), forecast_validation,
                ))
        range_results[range_name] = result

    overall_status = "research"
    all_metrics = {
        "analysis_ranges": {
            name: {k: v for k, v in result.items() if k != "_pending"}
            for name, result in range_results.items()
        },
        "forecast_horizons_days": {
            name: days for name, days in FORECAST_HORIZONS
        },
        "minimum_training_observations": MIN_TRAIN_POINTS,
        "model_candidates": ["ridge", "random_forest", "extra_trees", "hist_gradient_boosting"],
        "model_selection": "chronological validation followed by non-overlapping holdout evaluation",
        "validation_rule": "horizon-specific non-overlapping walk-forward MAE must beat last-close baseline by at least 5%, with at least 3 folds",
        "daily_horizon_mapping": "requested calendar days from the origin close",
    }


    with _database_slots, connect() as conn, conn.transaction(), conn.cursor() as cur:
        cur.execute("select pg_try_advisory_xact_lock(%s)", (910000 + stock_id,))
        if not cur.fetchone()[0] or not _forecast_is_due(cur, stock_id, now):
            return None

        cur.execute(
            """insert into long_term.model_runs
               (stock_id, model_name, model_version, data_through,
                training_start, validation_start, test_start, metrics, status)
               values (%s,%s,%s,%s,%s,%s,null,%s::jsonb,%s)
               returning run_id""",
            (
                stock_id, MODEL_NAME, MODEL_VERSION, origin_week,
                rows[0][0], rows[max(1, int(len(rows) * 0.70))][0],
                json.dumps(all_metrics), overall_status,
            ),
        )
        run_id = cur.fetchone()[0]

        for result in range_results.values():
            for item in result.get("_pending", []):
                range_days, horizon_days, raw_predicted, validation = item
                horizon_validation = validation["horizon_validation"]
                # Matured forecast outcomes are recalibrated automatically.
                # A candidate is promoted only after a chronological holdout win.
                calibration_candidate = calibrate_matured_forecasts(
                    cur, stock_id, range_days, horizon_days
                )
                active_calibration = get_active_calibration(
                    cur, stock_id, range_days, horizon_days
                )
                predicted = apply_calibration(
                    raw_predicted, origin_price, active_calibration
                )
                predicted_return = (predicted / origin_price - 1.0) * 100.0
                effective_days = horizon_days
                target_date = origin_week + timedelta(days=effective_days)
                signal = _forecast_signal(predicted, origin_price, horizon_validation)
                validation["calibration"] = {
                    "active": active_calibration,
                    "candidate": calibration_candidate,
                    "raw_predicted_price": raw_predicted,
                }
                validation_json = json.dumps(validation)
                cur.execute(
                    """insert into long_term.forecasts
                       (stock_id, model_run_id, origin_week, target_week,
                        origin_price, predicted_price, predicted_return_pct,
                        signal, validation, analysis_range_days, horizon_days)
                       values (%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s,%s)
                       on conflict (stock_id, model_run_id, analysis_range_days, horizon_days)
                       do nothing""",
                    (
                        stock_id, run_id, origin_week, target_date,
                        origin_price, predicted, predicted_return,
                        signal, validation_json, range_days, horizon_days,
                    ),
                )
                forecasts_written += cur.rowcount

        supported = sum(
            len(result.get("_pending", []))
            for result in range_results.values()
        )
        print(
            f"{symbol}: {overall_status}; {len(rows)} complete days; "
            f"{supported}/91 combinations generated"
        )
    return forecasts_written


def run():
    now = datetime.now(timezone.utc)
    with connect() as conn:
        ensure_algorithm_registry(conn)
        with conn.cursor() as cur:
            histories, algorithms = _load_forecast_inputs(cur, now)

    worker_count = len(STOCKS)
    print(f"Loaded daily history for {len(histories)} stocks due for prediction", flush=True)
    context = get_context("spawn")
    database_slots = context.BoundedSemaphore(6)
    with ProcessPoolExecutor(
        max_workers=worker_count, mp_context=context,
        initializer=_initialize_worker, initargs=(database_slots,),
    ) as workers:
        futures = [
            workers.submit(_predict_stock, stock_id, STOCKS[stock_id], now, rows,
                           algorithms.get(stock_id, {}))
            for stock_id, rows in histories.items()
        ]
        results = [future.result() for future in as_completed(futures)]

    with connect() as conn:
        _write_portfolio_allocations(conn, now)

    completed = [count for count in results if count is not None]
    print(
        f"Daily cycle complete: processed={len(completed)}, "
        f"skipped={worker_count - len(completed)}, forecasts_written={sum(completed)}",
        flush=True,
    )


if __name__ == "__main__":
    run()
