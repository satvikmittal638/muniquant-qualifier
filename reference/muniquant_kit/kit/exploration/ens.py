import numpy as np, pandas as pd
X = pd.read_pickle("X.pkl"); y = X.y.values; N = len(y); ar = np.arange(N); day = ar // 12
edges = [0, 206] + [206 + 170 * k for k in range(1, 9)]; blk = np.searchsorted(edges, day, side="right") - 1; ANN = np.sqrt(252 * 12)
def srb(pos, cost=2.5):
    tr = np.abs(np.diff(pos, prepend=0)); pnl = pos * y - tr * cost
    o = [pnl[blk == b].mean() / pnl[blk == b].std() * ANN for b in range(2, 9)]
    return " ".join(f"{v:5.2f}" for v in o) + f" | mean {np.mean(o):.2f} last3 {np.mean(o[-3:]):.2f} min {np.min(o):.2f} | lots/session {tr.sum() * 10 / (N / 2040):.0f}"
a = (X.d_mom60 / 1548).values; b = (X.d_sma200 / 1479).values; c = (X.d_mom120 / 1757).values; d = (X.d_sma50 / 824).values
for nm, z in (("mom60", a), ("sma200", b), ("mom60+sma200", (a + b) / 2), ("mom60+sma200+mom120", (a + b + c) / 3), ("all4", (a + b + c + d) / 4)):
    for s in (0.6, 1.0):
        ok = np.isfinite(z); pos = np.where(ok, np.round(-np.clip(z / s, -1, 1) * 10) / 10, 0)
        print(f"{nm:22s} sat@{s}: {srb(pos)}")
