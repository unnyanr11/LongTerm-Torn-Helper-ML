"""Daily matured-outcome calibration for all stock/range/horizon combinations."""
from collections import Counter

from .db import connect
from .calibration import calibrate_matured_forecasts
from .predict_daily import ANALYSIS_RANGES, FORECAST_HORIZONS
from .stock_universe import STOCKS


def run():
    checked = activated = skipped = 0
    reasons = Counter()
    with connect() as conn:
        for stock_id, symbol in STOCKS.items():
            with conn.cursor() as cur:
                cur.execute("select pg_try_advisory_xact_lock(%s)", (910000 + stock_id,))
                if not cur.fetchone()[0]:
                    skipped += 1
                    continue
                for _range_name, range_days in ANALYSIS_RANGES:
                    for _horizon_name, horizon_days in FORECAST_HORIZONS:
                        result = calibrate_matured_forecasts(
                            cur, stock_id, range_days, horizon_days
                        )
                        checked += 1
                        status = result["status"]
                        reasons[status] += 1
                        if status == "activated":
                            activated += 1
                            print(f"{symbol} {range_days}d/{horizon_days}d: "
                                  f"activated calibration v{result.get('version')}")
            print(f"{symbol}: calibration scan complete")
        conn.commit()
    print("Calibration outcomes: " + ", ".join(
        f"{reason}={count}" for reason, count in sorted(reasons.items())
    ))
    print(f"Calibration complete: checked={checked}, activated={activated}, "
          f"stocks_skipped_due_to_lock={skipped}")


if __name__ == "__main__":
    run()
