"""Cache public daily closes across GitHub runners."""
import json
import os
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path

RETENTION = timedelta(days=3660)


def daily_closes(cur, stock_id):
    directory = os.getenv("LONG_TERM_PRICE_CACHE")
    if not directory:
        cur.execute(
            """select trade_date, close_price from long_term.daily_prices
               where stock_id=%s and is_complete and close_price>0 order by trade_date""",
            (stock_id,),
        )
        return cur.fetchall()

    path = Path(directory) / f"{stock_id}.json"
    now = datetime.now(timezone.utc)
    try:
        snapshot = json.loads(path.read_text())
        watermark = datetime.fromisoformat(snapshot["watermark"])
        if not now - timedelta(days=30) <= watermark <= now:
            raise ValueError("Cache watermark is out of range")
        prices = {date.fromisoformat(day): Decimal(price) for day, price in snapshot["prices"]}
        if any(not price.is_finite() or price <= 0 for price in prices.values()):
            raise ValueError("Invalid cached price")
    except (OSError, ValueError, TypeError, KeyError, InvalidOperation):
        watermark, prices = None, {}

    cur.execute("select clock_timestamp()")
    synced_at = cur.fetchone()[0]
    cur.execute(
        """select trade_date, close_price, is_complete from long_term.daily_prices
           where stock_id=%s and (%s::timestamptz is null or ingested_at >= %s)
           order by trade_date""",
        (stock_id, watermark, watermark - timedelta(days=1) if watermark else None),
    )
    updates = cur.fetchall()
    for day, price, complete in updates:
        if complete and price is not None and price > 0:
            prices[day] = price
        else:
            prices.pop(day, None)
    cutoff = max(prices, default=now.date()) - RETENTION
    rows = sorted((day, price) for day, price in prices.items() if day >= cutoff)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({
        "watermark": synced_at.isoformat(),
        "prices": [[day.isoformat(), str(price)] for day, price in rows],
    }, separators=(",", ":")))
    temporary.replace(path)
    print(f"stock={stock_id} daily_price_cache={'cold' if watermark is None else 'warm'} "
          f"rows_downloaded={len(updates)} retained={len(rows)}", flush=True)
    return rows
