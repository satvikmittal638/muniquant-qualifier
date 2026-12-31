"""Independent 170-day qualifier replays with actual bot logic and whole-lot accounting."""
from __future__ import annotations

import argparse
import csv
import math
import statistics
from dataclasses import dataclass
from my_bot import history, seed, ROOT, MAX_LOTS

SESSION = 170 * 12
CAPITAL = 1_000_000
FEE = 0.00025
LOT = 25


@dataclass
class Result:
    start: str
    end: str
    returns: list
    trades: list
    actions: int
    drawdown: float
    fees: float
    weight: float
    positions: list

    @property
    def growth(self):
        return math.prod(1+r for r in self.returns) - 1


def sharpe(rs):
    sd = statistics.stdev(rs)
    return statistics.mean(rs)/sd if sd else 0.0


def validate(rows, news):
    with (ROOT / "prices_daily.csv").open(newline="") as f:
        days = list(csv.DictReader(f))
    assert len(rows) == 12*len(days) == 21924
    for i, day in enumerate(days):
        chunk = rows[12*i:12*(i+1)]
        assert [r["timestamp"] for r in chunk] == [f"{day['date']} {j:02d}:00" for j in range(8,20)]
        assert float(day['open']) == float(chunk[0]['open'])
        assert float(day['close']) == float(chunk[-1]['close'])
    assert all(float(a["close"]) == float(b["open"]) for a,b in zip(rows, rows[1:]))
    assert all(item["timestamp"] <= bar for bar in news for item in news[bar])


def replay(rows, news, start, size=SESSION, delay=0, fee=FEE, mode="blend"):
    bot = seed(rows[:start], news)
    if mode == "adaptive":
        bot.model = "friday"
    if mode in ("conditional", "early", "recent"):
        bot.model = "conditional"
    if mode in ("incumbent", "initial"):
        bot.model = "incumbent"
    if mode == "initial":
        bot.reversal_weight = 0
    sample = rows[start:start+size]
    assert len(sample) == size and sample[0]["timestamp"] == bot.next
    equity = peak = CAPITAL
    dd = fees = trade_pnl = 0.0
    pos = actions = 0
    returns, trades, positions, weights = [], [], [], []
    pending = []
    for j, row in enumerate(sample):
        bar = row["timestamp"]
        op, cl = float(row["open"]), float(row["close"])
        assert bar == bot.next and op == bot.prices[-1]
        for item in news.get(bar, ()):
            bot.on_headline(item)
        bot.prepare(bar)
        if mode == "recent":
            bot.alpha = 0
        if mode == "early":
            bot.alpha = 1
        # No legal tick before the session's first open.
        want = bot.on_bar({"next_bar":bar}, pos) if j else 0
        if mode == "energy":
            want = int(j > 0 and bot.event_price is not None)
        pending.append(want)
        target = pending.pop(0) if len(pending) > delay else 0
        assert abs(target) <= MAX_LOTS and abs(target-pos) <= 5
        assert abs(target)*op*(1+fee)*LOT <= equity
        positions.append(target)
        weights.append(0 if bot.model=="blend" else bot.alpha)
        before = equity
        if pos != target:
            actions += 1
            cost = abs(target-pos)*op*LOT*fee
            equity -= cost
            fees += cost
            if pos and target*pos <= 0:
                trades.append(trade_pnl-abs(pos)*op*LOT*fee)
                trade_pnl = -abs(target)*op*LOT*fee
            else:
                trade_pnl -= cost
            pos = target
        change = pos*(cl-op)*LOT
        equity += change
        trade_pnl += change
        bot.close(bar, cl)
        if j == len(sample)-1 and pos:
            cost = abs(pos)*cl*LOT*fee
            equity -= cost
            fees += cost
            trades.append(trade_pnl-cost)
        peak = max(peak,equity)
        dd = max(dd,1-equity/peak)
        returns.append(equity/before-1)
    assert math.isclose(sum(trades),equity-CAPITAL,abs_tol=1e-6)
    return Result(sample[0]["timestamp"][:10],sample[-1]["timestamp"][:10],returns,trades,
                  actions,dd,fees,statistics.mean(weights),positions)


def describe(s):
    hit = sum(t>0 for t in s.trades)/max(1,len(s.trades))
    sh = sharpe(s.returns)
    print(f"{s.start}  {s.end}  {s.growth:+7.2%}  {len(s.trades):4}  {hit:5.1%}  "
          f"{sh:7.4f}  {sh*math.sqrt(SESSION):5.2f}  {s.drawdown:5.2%}  "
          f"{s.fees:6.0f}  {s.actions:4}  {s.weight:5.2f}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--development",action="store_true",help="exclude the last 170 days")
    p.add_argument("--mode",choices=["blend","adaptive","conditional","incumbent","initial","early","recent","energy"],default="blend")
    p.add_argument("--delay",type=int,choices=[0,1],default=0)
    p.add_argument("--bps",type=float,default=2.5,help="one-way transaction cost")
    args = p.parse_args()
    rows,news = history()
    validate(rows, news)
    end = len(rows)-SESSION*args.development
    runs = [replay(rows,news,j,delay=args.delay,fee=args.bps/1e4,mode=args.mode)
            for j in range(len(rows)%SESSION,end,SESSION)]
    print('Start       End          Net     Trades Hit   Hourly  S2040   MaxDD   Fees  Acts  Blend')
    for s in runs:
        describe(s)
    trades = [t for s in runs for t in s.trades]
    rs = [r for s in runs for r in s.returns]
    print(f"Mean net {statistics.mean(s.growth for s in runs):+.2%}, "
          f"{len(trades)} trades, {sum(t>0 for t in trades)/max(len(trades),1):.2%} hit, "
          f"pooled hourly {sharpe(rs):.5f}, scaled {sharpe(rs)*math.sqrt(SESSION):.2f}")


if __name__ == "__main__":
    main()
