"""Generic strategy driven by the config that research.py writes (one config per challenge).
Expected day edge (bps) = mean reversion + sum over day rules of P(alive) x rule mean; lots = edge x lots_per_bp.
Every rule sits behind a Bayesian gate that is updated after each live day, so dead rules fade and dormant ones
can come back."""
from __future__ import annotations
import json, math, os
from pathlib import Path
import numpy as np

CONFIG_PATH = os.environ.get("MQ_CONFIG", str(Path(__file__).resolve().parent / "config.json"))
NAME = "cfg"
P_MIN, P_MAX, LLR_CLIP = 0.02, 0.98, 2.5
MIN_TRADES, REFRESH_BARS = 12, 120


def cell_present(row, cell: str) -> bool:
    if cell == "ALWAYS":
        return True
    cat, sent, win = cell.split("_")
    sents = ("pos", "neg") if sent == "any" else (sent,)
    wins = ("pre", "aft") if win == "ovn" else (win,)
    return any(float(row.get(f"n0_{cat}_{s}_{w}", 0)) + float(row.get(f"nd_{cat}_{s}_{w}", 0)) > 0 for s in sents for w in wins)


class Strategy:
    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or json.loads(Path(CONFIG_PATH).read_text())
        self.rules = self.cfg.get("day_rules", [])
        self.bar_rules = self.cfg.get("bar_rules", []); self.intr_rules = self.cfg.get("intraday_rules", []); self.lin_rules = self.cfg.get("linear_rules", [])
        self.p = {r["name"]: float(r.get("p0", 0.5)) for r in self.rules + self.bar_rules}
        self.sigma_bar = float(self.cfg.get("sigma_day", 150.0)) / math.sqrt(12)
        self.sigma = float(self.cfg.get("sigma_day", 150.0)); self.k = float(self.cfg["lots_per_bp"]); self.cap = int(self.cfg.get("cap", 18))
        self.mr = self.cfg.get("mr", {"on": False})
        self.completed = 0; self.sign = 0; self.held = 0; self.last_close_step = 0; self.flat_until = -1
        self.k0 = float(os.environ.get("MQ_K0", self.cfg.get("k0", 0)))        # prior weight in days; 0 = magnitudes fixed
        self.obs = {r["name"]: [0, 0.0, 0, 0.0] for r in self.rules}           # n_present, sum, n_absent, sum (live days)
        self.fast_ok = not self.lin_rules                        # bar-level technicals need the full feature frame

    def warm(self, book):
        pass

    def _rule_mean(self, r, row, prior=False):
        if r["wd"] not in (-1, int(row["wd"])):
            return 0.0
        pres = cell_present(row, r["cell"]); m0 = float(r["m_present"] if pres else r["m_absent"])
        if prior or self.k0 <= 0 or abs(m0) < 1.0:
            return m0
        o = self.obs[r["name"]]; n, sm = (o[0], o[1]) if pres else (o[2], o[3])
        return (self.k0 * m0 + sm) / (self.k0 + n)

    def decide(self, X, step, total, pos, server_completed=None):
        if isinstance(X, tuple):                                 # fast path: (next-bar row, closed-bar row, today's return)
            row, cur, day_ret = X; nrows = 99
        else:
            row, cur = X.iloc[-1], X.iloc[-2]; nrows = len(X); day_ret = float(X["y"].iloc[-13:-1].sum())
        info = {}
        s = int(np.sign(pos))
        if s != self.sign:
            if self.sign != 0 and self.held >= 1:
                self.completed += 1; self.last_close_step = step
            self.sign, self.held = s, 0
        if s != 0:
            self.held += 1
        done = max(self.completed, server_completed or 0)
        # gates: after the day's last bar, compare the day's return with what each applicable rule predicted
        if int(cur["hour"]) == 19 and nrows > 14:
            for r in self.rules:
                m = self._rule_mean(r, cur, prior=True)
                if abs(m) < 1.0:
                    continue
                o = self.obs[r["name"]]; i = 0 if cell_present(cur, r["cell"]) else 2
                o[i] += 1; o[i + 1] += day_ret
                llr = float(np.clip((day_ret * m - m * m / 2) / (self.sigma ** 2), -LLR_CLIP, LLR_CLIP))
                p = self.p[r["name"]]; lo = math.log(p / (1 - p)) + llr
                self.p[r["name"]] = min(P_MAX, max(P_MIN, 1 / (1 + math.exp(-lo))))
            info["gates"] = {k: round(v, 2) for k, v in self.p.items()}
        for r in self.bar_rules:                                 # bar rules: judged on the bar that just closed
            if int(cur["hour"]) == r["hour"] and r["wd"] in (-1, int(cur["wd"])) and nrows > 2:
                m = float(r["m"]); llr = float(np.clip((float(cur["y"]) * m - m * m / 2) / (self.sigma_bar ** 2), -LLR_CLIP, LLR_CLIP))
                p = self.p[r["name"]]; lo = math.log(p / (1 - p)) + llr
                self.p[r["name"]] = min(P_MAX, max(P_MIN, 1 / (1 + math.exp(-lo))))
        edge = 0.0; why = ""
        if self.mr.get("on"):
            z = np.nanmean([float(row.get("d_mom60", np.nan)) / self.mr["mom60"], float(row.get("d_sma200", np.nan)) / self.mr["sma200"]])
            if np.isfinite(z):
                e = self.mr["dir"] * self.mr["edge_bar"] * 12 * float(np.clip(z, -1, 1)); edge += e; why += f"mr {e:+.0f}"
        for r in self.rules:
            m = self._rule_mean(r, row)
            if abs(m) >= 1.0:
                e = self.p[r["name"]] * m; edge += e; why += f" {r['name']} {e:+.0f}"
        hr, wdn = int(row["hour"]), int(row["wd"])
        for r in self.bar_rules:                                 # expected bps for one specific bar -> x12 to day units
            if hr == r["hour"] and r["wd"] in (-1, wdn):
                e = self.p[r["name"]] * float(r["m"]) * 12; edge += e; why += f" {r['name']} {e:+.0f}"
        for r in self.intr_rules:                                # intraday headline seen today: drift until the close
            if r["wd"] in (-1, wdn) and float(row.get("n0_" + r["cell"], 0)) + float(row.get("nd_" + r["cell"], 0)) > 0:
                e = float(r.get("p0", 0.5)) * float(r["m_bar"]) * 12; edge += e; why += f" {r['name']} {e:+.0f}"
        for r in self.lin_rules:                                 # bar-level technical signal
            v = float(row.get(r["feat"], np.nan))
            if np.isfinite(v) and (hr > 8 or not r.get("intraday_only")):
                e = float(r.get("p0", 0.5)) * float(r["beta"]) * float(np.clip((v - r["center"]) / r["scale"], -1, 1)) * 12; edge += e; why += f" {r['name']} {e:+.0f}"
        lots = int(round(float(np.clip(edge * self.k, -self.cap, self.cap))))
        if abs(lots - pos) <= 1 and lots * pos > 0:              # hysteresis: a 1-lot wiggle is not worth the cost
            lots = int(pos)
        if step <= self.flat_until:
            lots = 0; why += " refresh"
        elif (done < MIN_TRADES and lots != 0 and s == int(np.sign(lots)) and int(row["hour"]) == 12
              and step - self.last_close_step >= REFRESH_BARS and self.held >= 1):
            self.flat_until = step; lots = 0; why += " refresh"
        if step >= total - 3:
            lots = 0; why += " end"
        info.update({"why": why.strip(), "edge": round(edge, 1), "done": done})
        return lots, info
