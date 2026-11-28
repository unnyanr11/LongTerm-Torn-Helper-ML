-- Ten-year daily OHLC history for the dedicated long-term stock database.
begin;
create table if not exists long_term.daily_prices (
  stock_id integer not null check (stock_id between 1 and 35),
  trade_date date not null,
  candle_at timestamptz not null,
  open_price numeric(20,6) not null check (open_price > 0),
  high_price numeric(20,6) not null check (high_price > 0),
  low_price numeric(20,6) not null check (low_price > 0),
  close_price numeric(20,6) not null check (close_price > 0),
  total_shares bigint,
  return_pct double precision,
  source text not null default 'tornsy_d1',
  is_complete boolean not null default false,
  ingested_at timestamptz not null default now(),
  primary key (stock_id, trade_date),
  check (high_price >= greatest(open_price, close_price, low_price)),
  check (low_price <= least(open_price, close_price, high_price))
);
create index if not exists daily_prices_stock_date_desc
  on long_term.daily_prices (stock_id, trade_date desc);
create table if not exists long_term.daily_backfill_state (
  stock_id integer primary key check (stock_id between 1 and 35),
  source text not null default 'tornsy_d1',
  requested_from date not null,
  earliest_available date,
  latest_available date,
  rows_written bigint not null default 0,
  status text not null default 'pending'
    check (status in ('pending','running','complete','partial','failed')),
  last_error_code text,
  updated_at timestamptz not null default now()
);
alter table long_term.daily_prices enable row level security;
alter table long_term.daily_backfill_state enable row level security;
revoke all on long_term.daily_prices from public, anon, authenticated;
revoke all on long_term.daily_backfill_state from public, anon, authenticated;
commit;
