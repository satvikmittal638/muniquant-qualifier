"""Independent technical checks. Model specifications in the attachments were incomplete."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from verify import d, h, n


def technical(frame):
    close = frame.close
    ret = close.pct_change()
    data = {'lag': ret, 'range': (frame.high-frame.low)/close,
            'volume': np.log(frame.volume_lots),
            'upper': (frame.high-frame[['open', 'close']].max(axis=1))/close,
            'lower': (frame[['open', 'close']].min(axis=1)-frame.low)/close}
    if 'avg_spread_usd' in frame:
        data['spread'] = frame.avg_spread_usd
    for k in [2, 5, 10, 14, 20, 50]:
        avg = close.rolling(k).mean()
        data[f'sma{k}'] = close / avg - 1
        data[f'ema{k}'] = close / close.ewm(span=k, adjust=False).mean() - 1
        data[f'ret{k}'] = close.pct_change(k)
        data[f'vol{k}'] = ret.rolling(k).std()
        data[f'bb{k}'] = (close - avg) / close.rolling(k).std(ddof=0)
        up = close.diff().clip(lower=0).ewm(alpha=1/k, adjust=False, min_periods=k).mean()
        mag = close.diff().abs().ewm(alpha=1/k, adjust=False, min_periods=k).mean()
        data[f'rsi{k}'] = 100*up/mag
    line = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    data['macd'] = (line - line.ewm(span=9, adjust=False).mean()) / close
    features = pd.DataFrame(data).shift(1)
    features['weekday'] = frame.index.weekday
    features['month'] = frame.index.month
    features['hour'] = frame.index.hour
    return features.replace([np.inf, -np.inf], np.nan)


def regress(name, features, frame, mask):
    y = (frame.close/frame.open - 1)*10000
    train = (frame.index.year >= 2020) & (frame.index.year < 2024) & mask
    test = (frame.index.year >= 2024) & mask
    model = HistGradientBoostingRegressor(max_iter=80, learning_rate=.05, max_leaf_nodes=7,
                                          min_samples_leaf=40, l2_regularization=10,
                                          early_stopping=False, random_state=12)
    model.fit(features[train], y[train])
    pred = pd.Series(model.predict(features[test]), index=y[test].index)
    obs = y[test]
    # Cluster the covariance score by day instead of treating every hour as independent.
    cross = ((pred - pred.mean()) * (obs - obs.mean())).groupby(pred.index.normalize()).sum()
    print(name, 'columns', features.shape[1], 'test rows', len(obs), 'corr', round(pred.corr(obs), 4),
          'daily cluster t', round(cross.mean()/cross.std()*np.sqrt(len(cross)), 2))


def check():
    fh, fd = technical(h), technical(d)
    hr = (h.close/h.open - 1)*10000
    dr = (d.close/d.open - 1)*10000
    for returns, limit in [(hr, 36), (dr, 20)]:
        ac = [returns.autocorr(i) for i in range(1, limit+1)]
        print('peak lag, correlation', max(enumerate(ac, 1), key=lambda pair: abs(pair[1])))
    up = (fh.macd > 0) & (fh.macd.shift() <= 0)
    print('MACD up: gross next bar bps, correlation', hr[up].mean(), up.corr(hr))
    five = (d.close.shift(-4)/d.open - 1)*10000
    print('RSI14 < 30: gross next five days, overlapping windows')
    print(five[fd.rsi14 < 30].groupby(lambda stamp: stamp.year).agg(['count', 'mean']))
    print('2026 daily close range', d.loc['2026'].close.agg(['min', 'max']).to_dict())
    tags = n.category+'_'+n.sentiment+'_'+n.window
    hourly = n.pivot_table(index='tradable_from_bar', columns=tags, values='strength',
                           aggfunc='sum', fill_value=0).reindex(h.index, fill_value=0)
    # Only news eligible by the given open. No intraday data in the same day's morning features.
    pre = hourly[hourly.index.hour == 8].copy()
    pre.index = pre.index.normalize()
    pre = pre.drop(columns=['SUPPLY_DISRUPTION_positive_pre_open', 'PRODUCTION_negative_pre_open'])
    pre = pre.loc[:, pre.any()]
    carried = hourly.groupby(hourly.index.normalize()).cumsum().add_prefix('cum_')
    with threadpool_limits(limits=1):
        regress('Hourly technical + calendar', fh, h, True)
        regress('Daily open news excluding main pre-open signals + technical', fd.join(pre), d, True)
        regress('Mon/Thu/Fri hourly news + technical', fh.join(hourly).join(carried), h,
                h.index.weekday.isin([0, 3, 4]))


if __name__ == '__main__':
    check()
