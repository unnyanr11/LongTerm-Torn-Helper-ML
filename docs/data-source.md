# Historical data source verification

## Tornsy API contract

The public documentation at https://tornsy.com/api documents:
- Historical endpoint: `GET https://tornsy.com/api/:stock`
- `interval=d1` for daily OHLC candles and `interval=w1` for weekly OHLC candles
- `from` inclusive and `to` exclusive Unix timestamps
- `limit` from 1 to 2,000 rows
- Candle arrays: timestamp, open, high, low, close, total shares
- No API key required

The daily importer requests ten years for all 35 stocks in five-year windows and recursively splits any response that reaches the 2,000-row cap. The provider may not retain the full requested ten years for every stock. Actual earliest/latest coverage is recorded per stock; incomplete source coverage is marked partial. Missing dates are never filled, interpolated or fabricated.

## Weekly source limitation

Tornsy weekly OHLC candles do not contain the minute observations used to calculate true intraweek realized volatility or an arithmetic average of every minute price. The weekly importer stores the candle close as weekly close and computes the average of available candle closes in that week (normally one). It deliberately leaves volatility unknown when there are insufficient weekly return observations.

## Daily storage

Daily candles are stored separately in `long_term.daily_prices`, keyed by `(stock_id, trade_date)`. The existing `long_term.weekly_prices` table and weekly ML pipeline remain unchanged. Coverage and errors are tracked in `long_term.daily_backfill_state`.

The daily importer uses the dedicated long-term database secret `LONG_TERM_DATABASE_URL`. It does not write to short-term stock shards or the main application database.
