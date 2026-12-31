"""Generic detector: gradient boosting, walk-forward by block. Validates that the pipeline finds planted effects
without being told their form, and checks whether anything non-linear is left in the recent regime."""
import numpy as np, pandas as pd, warnings, time
warnings.filterwarnings("ignore")
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
X = pd.read_pickle("X.pkl"); y = X.y.values; N = len(y); day = np.arange(N) // 12
edges = [0, 206] + [206 + 170 * k for k in range(1, 9)]; blk = np.searchsorted(edges, day, side="right") - 1; ANN = np.sqrt(252 * 12)
feats = [c for c in X.columns if c != "y"]
A = X[feats].values.astype(float)
def sr(pos, m, cost=2.5):
    tr = np.abs(np.diff(pos, prepend=0)); pnl = (pos * y - tr * cost)[m]; return pnl.mean() / pnl.std() * ANN
def run(train, test, label):
    t0 = time.time()
    mdl = HGB(max_depth=4, max_iter=150, learning_rate=0.03, min_samples_leaf=60, l2_regularization=5.0, random_state=0)
    yt = np.clip(y[train], -150, 150); mdl.fit(A[train], yt)
    p = np.zeros(N); p[test] = mdl.predict(A[test])
    c = np.corrcoef(p[test], y[test])[0, 1]
    # smooth daily-ish position: scale by prediction, quantize
    pos = np.clip(p / 6.0, -1, 1); pos = np.round(pos * 10) / 10
    print(f"{label:38s} corr {c:+.3f} (t {c * np.sqrt(test.sum()):5.1f})  SR after costs {sr(pos, test):5.2f}  [{time.time() - t0:.0f}s]")
    return mdl
run(blk <= 3, blk == 4, "train b0-3 -> test b4 (old regime)")
run(blk <= 4, blk == 5, "train b0-4 -> test b5 (old regime)")
run(blk <= 5, blk == 6, "train b0-5 -> test b6 (regime break)")
run(blk == 6, blk == 7, "train b6   -> test b7 (new regime)")
m = run((blk == 6) | (blk == 7), blk == 8, "train b6-7 -> test b8 (new regime)")
run(blk <= 7, blk == 8, "train b0-7 -> test b8 (all history)")
