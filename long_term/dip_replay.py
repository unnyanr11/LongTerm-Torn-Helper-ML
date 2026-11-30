"""Walk-forward evaluation of daily dip windows on completed Torn closes."""
from datetime import timedelta
from statistics import median, pstdev

DAY = timedelta(days=1)
COST = (1 - .001 - .0005) / (1 + .0005)


def replay_daily_dips(rows, adaptive=False, trend=False):
    dates = [day for day, _ in rows]
    prices = [float(price) for _, price in rows]
    n = len(rows)
    if n < 90:
        return {"status": "insufficient_history", "observations": n}

    def complete(i, j):
        return dates[j] - dates[i] == (j-i)*DAY

    crossings = []
    for i in range(21, n):
        if not complete(i-21, i):
            continue
        volatility = pstdev(prices[j]/prices[j-1]-1 for j in range(i-20, i))
        floor = max(.015, 1.5*volatility*5**.5) if adaptive else .015
        rally = prices[i]/prices[i-5]-1
        if rally >= floor > prices[i-1]/prices[i-6]-1:
            crossings.append((i, rally, max(.01, 1.5*volatility) if adaptive else .01))

    split = int(n*.7)
    setups = hits = trades = wins = 0
    equity = peak = 1.0
    drawdown = 0.0
    busy_until = -1
    for anchor, rally, _ in crossings:
        if anchor < split or anchor+23 >= n or not complete(anchor, anchor+23):
            continue
        if trend and prices[anchor] < median(prices[anchor-20:anchor]):
            continue
        seen, skip_until, analogs = 0, -1, []
        for i, earlier, threshold in crossings:
            if i+14 >= anchor:
                break
            if i <= skip_until or abs(earlier-rally) > .01 or not complete(i, i+14):
                continue
            seen += 1
            skip_until = i+14
            low = min(range(i+1,i+15), key=prices.__getitem__)
            loss = 1-prices[low]/prices[i]
            if loss >= threshold:
                analogs.append((low-i, loss))
        if seen < 5 or len(analogs) < 3 or len(analogs)/seen < .5:
            continue
        center = int(median(days for days, _ in analogs)+.5)
        start, end = anchor+max(1,center-2), anchor+min(14,center+2)
        target = prices[anchor]*(1-median(loss for _, loss in analogs))
        setups += 1
        hits += any(prices[i] <= target for i in range(start,end+1))
        rebound = next((i+1 for i in range(start,end+1)
                        if prices[i] <= target and prices[i+1] > prices[i]), None)
        if rebound is None or rebound+1 <= busy_until:
            continue
        entry = rebound+1
        exit_at = entry+7
        for price in prices[entry:exit_at+1]:
            marked = equity*price/prices[entry]*COST
            peak = max(peak,marked)
            drawdown = max(drawdown,1-marked/peak)
        factor = prices[exit_at]/prices[entry]*COST
        equity *= factor
        trades += 1
        wins += factor > 1
        busy_until = exit_at
    return {"status": "evaluated", "first_test_day": dates[split].isoformat(),
            "setups": setups, "target_hits": hits, "trades": trades, "wins": wins,
            "net_return": equity-1, "max_drawdown": drawdown, "cash_return": 0.0,
            "buy_hold_return": prices[-1]/prices[split]*COST-1, "hold_days": 7}
