"""Canonical hourly data and an immutable, visible copy of the source package."""

import io
import stat
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

from .common import CLIENT, ROUNDS, digest, safe_id, write

SCHEMA = {
    "prices_hourly.csv": "timestamp bar_end weekday open high low close volume_lots avg_spread_usd",
    "prices_daily.csv": "date weekday open high low close volume_lots",
    "news.csv": "news_id timestamp weekday window category sentiment strength headline tradable_from_bar",
}
ALLOWED = set(SCHEMA) | {
    "README.md",
    "AI_BOT_GUIDE.md",
    "muniquant_client.py",
    "qualifier_bot_template.py",
}


@dataclass
class History:
    bars: pd.DataFrame
    news: pd.DataFrame
    audit: dict
    root: Path | None = None

    def prefix(self, end):
        bars = self.bars.iloc[:end]
        events = self.news[self.news.tradable_from_bar <= bars.index[-1]]
        return History(bars, events, self.audit, self.root)


def contents(source):
    source = Path(source)
    files = {}
    roots = set()

    def add(p, data):
        if p.name in files:
            raise ValueError(f"Ambiguous file {p.name}")
        files[p.name] = data
        roots.add(p.parent)

    if source.is_dir():
        for p in source.rglob("*"):
            if p.is_symlink():
                raise ValueError("Linked input")
            if p.is_file() and p.name in ALLOWED:
                add(p, p.read_bytes())
    else:
        with zipfile.ZipFile(source) as z:
            for entry in z.infolist():
                p = PurePosixPath(entry.filename.replace("\\", "/"))
                if p.is_absolute() or ".." in p.parts or stat.S_ISLNK(entry.external_attr >> 16):
                    raise ValueError("Unsafe archive entry")
                if not entry.is_dir() and p.name in ALLOWED:
                    add(p, z.read(entry))
    if len(roots) != 1 or not {"prices_hourly.csv", "news.csv"} <= files.keys():
        raise ValueError("Require a single package with hourly prices and news")
    return files


def frame(files, name):
    df = pd.read_csv(io.BytesIO(files[name]))
    required = SCHEMA[name].split()
    if set(required) - set(df) or df[required].isna().any().any():
        raise ValueError(f"Missing column or value in {name}")
    for field in ("timestamp", "bar_end", "date", "tradable_from_bar"):
        if field in df:
            fmt = "%Y-%m-%d" if field == "date" else "%Y-%m-%d %H:%M"
            df[field] = pd.to_datetime(df[field], format=fmt)
    dates = df["date" if "date" in df else "timestamp"]
    if not dates.dt.strftime("%a").eq(df.weekday).all():
        raise ValueError(f"Weekday mismatch in {name}")
    return df


def parse(files):
    h = frame(files, "prices_hourly.csv").set_index("timestamp")
    n = frame(files, "news.csv")
    if not len(h) or not h.index.is_unique or not h.index.is_monotonic_increasing:
        raise ValueError("Non-unique or unordered price clock")
    days = pd.bdate_range(h.index[0].normalize(), h.index[-1].normalize())
    expected = days.repeat(12) + pd.to_timedelta(np.tile(np.arange(8, 20), len(days)), unit="h")
    if not h.index.equals(expected) or not h.bar_end.eq(h.index + pd.Timedelta(hours=1)).all():
        raise ValueError("Gaps or unexpected bar times")
    cols = ["open", "high", "low", "close", "volume_lots", "avg_spread_usd"]
    if (
        not np.isfinite(h[cols]).all().all()
        or (h[cols] < 0).any().any()
        or (h.low <= 0).any()
        or (h.high < h[["open", "close"]].max(axis=1)).any()
        or (h.low > h[["open", "close"]].min(axis=1)).any()
        or not np.array_equal(h.open.values[1:], h.close.values[:-1])
    ):
        raise ValueError("Broken OHLC or market continuity")
    daily = h.groupby(h.index.normalize()).agg(
        dict(open="first", high="max", low="min", close="last", volume_lots="sum")
    )
    if "prices_daily.csv" in files:
        d = frame(files, "prices_daily.csv").set_index("date")
        pd.testing.assert_frame_equal(
            d[daily.columns], daily, check_names=False, check_dtype=False, check_exact=True
        )
    if (
        not n.news_id.is_unique
        or not n.sentiment.isin(["positive", "negative"]).all()
        or not n.strength.between(0, 1).all()
        or not (n.timestamp < n.tradable_from_bar).all()
        or not n.window.isin(["pre_open", "intraday", "after_close"]).all()
    ):
        raise ValueError("Invalid headline")
    window = np.select(
        [n.timestamp.dt.hour < 8, n.timestamp.dt.hour >= 20],
        ["pre_open", "after_close"],
        default="intraday",
    )
    if not np.array_equal(window, n.window):
        raise ValueError("News window does not match publication time")
    pending = n.tradable_from_bar > h.index[-1]
    if not n.loc[~pending, "tradable_from_bar"].isin(h.index).all():
        raise ValueError("Unmatched in-sample headline")
    groups = n.groupby("tradable_from_bar")
    counts = groups.size().reindex(h.index, fill_value=0)
    canonical = digest([digest(t.to_csv().encode()) for t in (h, n, daily)])
    audit = dict(
        days=len(days),
        bars=len(h),
        news=len(n),
        pending=int(pending.sum()),
        zero=int((counts == 0).sum()),
        single=int((counts == 1).sum()),
        multiple=int((counts > 1).sum()),
        mixed=int((groups.sentiment.nunique().reindex(h.index) == 2).sum()),
        start=str(h.index[0]),
        end=str(h.index[-1]),
        canonical=canonical,
        daily_derived="prices_daily.csv" not in files,
        topics=sorted(n.category.unique()),
        columns={
            k: list(pd.read_csv(io.BytesIO(v), nrows=0)) for k, v in files.items() if k in SCHEMA
        },
        client_matches=files.get("muniquant_client.py") == CLIENT.read_bytes(),
        hashes={k: digest(v) for k, v in files.items()},
    )
    return History(h, n, audit)


def load(source, challenge=None):
    files = contents(source)
    history = parse(files)
    if challenge is not None:
        root = ROUNDS / safe_id(challenge) / digest(history.audit["hashes"])[:16]
        folder = root / "input"
        if not folder.resolve().is_relative_to(ROUNDS.resolve()) or ROUNDS.is_symlink():
            raise ValueError("Unsafe destination")
        for name, raw in files.items():
            path = folder / name
            if path.is_symlink() or (path.exists() and path.read_bytes() != raw):
                raise ValueError(f"Conflicting input {name}")
            if not path.exists():
                write(path, raw)
        history.root = root
    return history
