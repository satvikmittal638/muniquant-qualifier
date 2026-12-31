"""Precision, nearest historical blocks and change points."""

import json

import numpy as np
import pandas as pd

from .data import OUT, ROOT, SESSIONS, returns


def precision(label, prior):
    log = (ROOT / SESSIONS[label] / "events.jsonl").read_text().splitlines()
    messages = [r["message"] for r in map(json.loads, log) if r["kind"] == "tick"]
    m = np.array([x["mid"] for x in messages])
    pct = np.array([x["qualifier"]["underlying_return_pct"] for x in messages])
    low = (m - 0.005) / (1 + (pct + 0.005) / 100)
    high = (m + 0.005) / (1 + (pct - 0.005) / 100)
    # Estimate using the first day only. Validate that interval on later ticks.
    return dict(
        market=label,
        history_last=prior,
        lower=low.max(),
        upper=high.min(),
        first_day_low=low[:12].max(),
        first_day_high=high[:12].min(),
        prior_matches=int(np.sum((low <= prior) & (prior <= high))),
        pct_on_history_grid=np.mean(np.isclose(m * 2, np.round(m * 2), rtol=0, atol=1e-6)) * 100,
        feasible=(low.max() <= high.min()),
        same_export_tick=round((low.max() + high.min())) / 2 == prior,
    )


def normalized(y, n):
    v = np.lib.stride_tricks.sliding_window_view(y.ravel(), n)
    x = v - v.mean(axis=1, keepdims=True)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def nearest(data):
    blocks = []
    for k in ["C3", "C4"]:
        h = returns(data[k][0][0])
        live_returns = returns(data[k][1][0])
        for n in [12, 36, 60]:
            search = normalized(h, n)
            # The live window starts at any hour; the historical match may start at any hour.
            query = normalized(live_returns, n)
            peaks = []
            for start in range(0, len(query), 96):
                corr = query[start : start + 96] @ search.T
                peaks.append(np.abs(corr).max(axis=1))
            peaks = np.concatenate(peaks)
            # Compare with earlier contiguous 170-day segments, before the search end.
            past = normalized(h[:-510], n)
            placebo = []
            for segment in np.split(h[-510:], 3):
                test = normalized(segment, n)[::12]
                placebo.append(np.abs(test @ past.T).max())
            blocks.append(
                dict(
                    market=k,
                    hours=n,
                    max_abs_corr=peaks.max(),
                    median_best=np.median(peaks),
                    same_open_live=peaks[::12].max(),
                    historical_control_max=max(placebo),
                    above_95=(peaks >= 0.95).sum(),
                )
            )
    return pd.DataFrame(blocks)


def change(data):
    effects = []
    for key in ["Practice", "C4"]:
        for i, (b, _, f) in enumerate(data[key]):
            # Calendar system from the earlier research, independent of fitted volatility.
            sign = np.select(
                [f.index.dayofweek == 3, f.index.dayofweek == 4],
                [1 - 2 * f["SUPP_aft+"].gt(0), 2 * f["ENER_pre+"].gt(0) - 1],
                default=0,
            )
            raw = returns(b).sum(1) * sign
            signed = pd.Series(raw[sign != 0], index=f.index[sign != 0])
            if i == 0:
                x = signed.to_numpy()
                j = np.arange(60, len(x) - 60)
                stat = np.abs(np.cumsum(x - x.mean())[j - 1]) / np.sqrt(j * (len(x) - j))
                cut = j[np.argmax(stat)]
                for period, frame in [("before", signed.iloc[:cut]), ("after", signed.iloc[cut:])]:
                    effects.append(
                        dict(
                            market=key,
                            period=period,
                            first=frame.index[0],
                            last=frame.index[-1],
                            n=len(frame),
                            mean_bps=frame.mean(),
                            se=frame.sem(),
                        )
                    )
            else:
                effects.append(
                    dict(
                        market=key,
                        period="live",
                        first=signed.index[0],
                        last=signed.index[-1],
                        n=len(signed),
                        mean_bps=signed.mean(),
                        se=signed.sem(),
                    )
                )
    return pd.DataFrame(effects)


def tests(data):
    levels = pd.DataFrame([precision(k, data[k][0][0].close.iat[-1]) for k in SESSIONS])
    for name, df in [("precision", levels), ("nearest", nearest(data)), ("breaks", change(data))]:
        print(df.to_string(index=False))
        df.to_csv(OUT / (name + ".csv"), index=False)
