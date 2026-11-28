"""Resumable daily OHLC backfill into long_term.daily_prices."""
from datetime import datetime, timedelta, timezone
import argparse
import time
import requests
from .db import connect
from .stock_universe import STOCKS

BASE = "https://tornsy.com/api"
LIMIT = 2000
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "LongTerm-Torn-Helper-ML/1.0 (daily historical research)"})


def parse_candle(row):
    if not isinstance(row, list) or len(row) < 5:
        raise ValueError("Malformed daily candle")
    ts = int(row[0])
    o, h, low, close = (float(row[i]) for i in range(1, 5))
    if min(o, h, low, close) <= 0 or h < max(o, close, low) or low > min(o, close, h):
        raise ValueError(f"Invalid OHLC candle at {ts}")
    shares = int(row[5]) if len(row) > 5 and row[5] is not None else None
    if shares is not None and shares < 0:
        raise ValueError(f"Negative total shares at {ts}")
    stamp = datetime.fromtimestamp(ts, timezone.utc)
    return {"timestamp": ts, "date": stamp.date(), "candle_at": stamp,
            "open": o, "high": h, "low": low, "close": close, "shares": shares}


def _fetch_window(symbol, start, end, depth=0):
    params = {"interval": "d1", "from": int(start.timestamp()),
              "to": int(end.timestamp()), "limit": LIMIT}
    response = SESSION.get(f"{BASE}/{symbol.lower()}", params=params, timeout=60)
    response.raise_for_status()
    rows = response.json().get("data")
    if not isinstance(rows, list):
        raise ValueError(f"Unexpected Tornsy daily response for {symbol}")
    if len(rows) >= LIMIT:
        if depth >= 8 or (end - start).total_seconds() <= 2 * 86400:
            raise RuntimeError(f"{symbol}: daily endpoint remains capped after splitting")
        midpoint = start + (end - start) / 2
        return _fetch_window(symbol, start, midpoint, depth + 1) + _fetch_window(symbol, midpoint, end, depth + 1)
    return rows


def fetch_daily(symbol, start, end):
    rows, cursor = [], start
    window = timedelta(days=365 * 5)
    while cursor < end:
        boundary = min(cursor + window, end)
        rows.extend(_fetch_window(symbol, cursor, boundary))
        cursor = boundary
        time.sleep(0.15)
    candles = sorted((parse_candle(row) for row in rows), key=lambda x: x["timestamp"])
    if len({x["timestamp"] for x in candles}) != len(candles):
        raise ValueError(f"{symbol}: duplicate daily candle timestamps")
    if len({x["date"] for x in candles}) != len(candles):
        raise ValueError(f"{symbol}: multiple daily candles map to the same UTC date")
    return candles


def ingest_stock(stock_id, symbol, start, end):
    candles = fetch_daily(symbol, start, end)
    today = datetime.now(timezone.utc).date()
    records, previous = [], None
    for item in candles:
        daily_return = None
        if previous and item["date"] - previous["date"] == timedelta(days=1):
            daily_return = (item["close"] / previous["close"] - 1.0) * 100.0
        records.append((stock_id, item["date"], item["candle_at"], item["open"],
                        item["high"], item["low"], item["close"], item["shares"],
                        daily_return, "tornsy_d1", item["date"] < today))
        previous = item

    with connect() as conn:
        with conn.cursor() as cur:
            if records:
                cur.executemany("""
                    insert into long_term.daily_prices
                    (stock_id,trade_date,candle_at,open_price,high_price,low_price,
                     close_price,total_shares,return_pct,source,is_complete)
                    values (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                    on conflict (stock_id,trade_date) do update set
                     candle_at=excluded.candle_at, open_price=excluded.open_price,
                     high_price=excluded.high_price, low_price=excluded.low_price,
                     close_price=excluded.close_price, total_shares=excluded.total_shares,
                     return_pct=excluded.return_pct, source=excluded.source,
                     is_complete=excluded.is_complete, ingested_at=now()
                """, records)
            earliest = min((r[1] for r in records), default=None)
            latest = max((r[1] for r in records), default=None)
            requested_from = start.date()
            coverage_start = bool(earliest and earliest <= requested_from + timedelta(days=3))
            coverage_end = bool(latest and latest >= today - timedelta(days=3))
            status = "complete" if coverage_start and coverage_end else "partial"
            cur.execute("""
                insert into long_term.daily_backfill_state
                (stock_id,source,requested_from,earliest_available,latest_available,
                 rows_written,status,last_error_code,updated_at)
                values (%s,'tornsy_d1',%s,%s,%s,%s,%s,null,now())
                on conflict (stock_id) do update set
                 source=excluded.source, requested_from=excluded.requested_from,
                 earliest_available=excluded.earliest_available,
                 latest_available=excluded.latest_available, rows_written=excluded.rows_written,
                 status=excluded.status, last_error_code=null, updated_at=now()
            """, (stock_id, requested_from, earliest, latest, len(records), status))
        conn.commit()
    return {"stock_id": stock_id, "symbol": symbol, "rows": len(records),
            "earliest": earliest.isoformat() if earliest else None,
            "latest": latest.isoformat() if latest else None, "status": status}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", type=int, default=10)
    parser.add_argument("--stock-id", type=int)
    args = parser.parse_args()
    if not 1 <= args.years <= 10:
        raise SystemExit("--years must be between 1 and 10")
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=365.2425 * args.years)
    selected = {args.stock_id: STOCKS[args.stock_id]} if args.stock_id else STOCKS
    results, failures = [], []
    for stock_id, symbol in selected.items():
        try:
            result = ingest_stock(stock_id, symbol, start, end)
            results.append(result)
            print(result, flush=True)
        except Exception as exc:
            failures.append({"stock_id": stock_id, "symbol": symbol, "error": str(exc)})
            with connect() as conn:
                with conn.cursor() as cur:
                    cur.execute("""
                        insert into long_term.daily_backfill_state
                        (stock_id,source,requested_from,status,last_error_code,updated_at)
                        values (%s,'tornsy_d1',%s,'failed',%s,now())
                        on conflict (stock_id) do update set requested_from=excluded.requested_from,
                         status='failed', last_error_code=excluded.last_error_code, updated_at=now()
                    """, (stock_id, start.date(), type(exc).__name__[:120]))
                conn.commit()
            print({"stock_id": stock_id, "symbol": symbol, "error": str(exc)}, flush=True)
    print({"summary": True, "stocks_succeeded": len(results),
           "stocks_failed": len(failures),
           "stocks_with_partial_source_coverage": sum(x["status"] == "partial" for x in results),
           "rows_upserted": sum(x["rows"] for x in results), "failures": failures}, flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
