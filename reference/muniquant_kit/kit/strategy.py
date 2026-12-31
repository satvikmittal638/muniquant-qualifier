"""Strategy v2 (practice S01):
  1. slow mean reversion (60-day momentum + deviation from the 200-day average), alive in every regime of the history
  2. inventories rule: negative pre-open INVENTORIES headline today -> long, none -> short (positive in all 9 blocks)
  3. the two strong 2021-24 weekday rules (dead since 2025-01) behind a Bayesian regime gate: tiny size until live
     evidence says they are back, then large size
  4. trade guard for the 8-completed-trades rule; flat before the end.
Sizes are in lots; Sharpe does not depend on scale, so the scale is chosen to keep a full flip within 4 orders."""
from __future__ import annotations
import math
import numpy as np

NAME = "v2.1-mr+inventories+gated-rules"
MR_LOTS = 5                              # lots at a saturated mean-reversion signal
MR_MOM60, MR_SMA200 = 1548.0, 1479.0     # bps scales (90th pct of |x| in the history)
MR_EDGE = 1.1                            # bps per bar at saturation (history fit); converts edges to lots
INV_PRESENT, INV_NO_NEG, INV_NONE = 3, -5, -7
CAP_LOTS = 18
SIGMA = 150.0                            # day return sd (bps)
P_MIN, P_MAX = 0.02, 0.98
MIN_TRADES, REFRESH_BARS = 12, 120

LEGACY = {  # name: (weekday or -1 = any, cell, mean day return bps when present, when absent, prior that it is alive)
    "fri_energy_pos_preopen": (4, "ENER_pos_pre", 92.0, -214.0, 0.05),       # 2021-2024 regime, dead since 2025-01
    "thu_supply_pos_afterclose": (3, "SUPP_pos_aft", -84.0, 248.0, 0.05),    # same
    "production_pos_afterclose": (-1, "PROD_pos_aft", 90.0, 0.0, 0.5),       # last two blocks only, 16 events: half weight
}


def present(row, cell) -> bool:
    return (float(row.get("n0_" + cell, 0)) + float(row.get("nd_" + cell, 0))) > 0


class Strategy:
    def __init__(self):
        self.p = {k: v[4] for k, v in LEGACY.items()}
        self.completed = 0; self.sign = 0; self.held = 0; self.last_close_step = 0; self.flat_until = -1

    def warm(self, book):
        pass

    def decide(self, X, step, total, pos, server_completed=None):
        row = X.iloc[-1]; cur = X.iloc[-2]              # next bar (decision row) / bar that just closed
        info = {}
        # --- completed-trade bookkeeping (bar granularity)
        s = int(np.sign(pos))
        if s != self.sign:
            if self.sign != 0 and self.held >= 1:
                self.completed += 1; self.last_close_step = step
            self.sign, self.held = s, 0
        if s != 0:
            self.held += 1
        done = max(self.completed, server_completed or 0)
        # --- regime gates: update at the day's last bar with that day's return
        if int(cur["hour"]) == 19 and len(X) > 14:
            day_ret = float(X["y"].iloc[-13:-1].sum())
            for k, (wd, cell, m_p, m_a, _) in LEGACY.items():
                if wd in (-1, int(cur["wd"])):
                    m = m_p if present(cur, cell) else m_a
                    if m == 0:
                        continue
                    lo = math.log(self.p[k] / (1 - self.p[k])) + (day_ret * m - m * m / 2) / (SIGMA * SIGMA)
                    self.p[k] = min(P_MAX, max(P_MIN, 1 / (1 + math.exp(-lo))))
                    info["gate_" + k] = round(self.p[k], 3)
        # --- 1. mean reversion
        z = np.nanmean([float(row.get("d_mom60", np.nan)) / MR_MOM60, float(row.get("d_sma200", np.nan)) / MR_SMA200])
        lots = 0.0 if not np.isfinite(z) else -MR_LOTS * float(np.clip(z, -1, 1))
        why = f"mr {lots:+.1f}"
        # --- 2. inventories rule
        inv = INV_PRESENT if present(row, "INVE_neg_pre") else (INV_NO_NEG if present(row, "INVE_pos_pre") else INV_NONE)
        lots += inv; why += f" inv {inv:+d}"
        # --- 3. gated legacy weekday rules
        for k, (wd, cell, m_p, m_a, _) in LEGACY.items():
            if wd in (-1, int(row["wd"])):
                m = m_p if present(row, cell) else m_a
                if m == 0:
                    continue
                add = self.p[k] * float(np.clip(m / 12.0 / MR_EDGE * MR_LOTS, -CAP_LOTS, CAP_LOTS))
                lots += add; why += f" {k[:3]} {add:+.1f}(p={self.p[k]:.2f})"
        lots = int(round(float(np.clip(lots, -CAP_LOTS, CAP_LOTS))))
        # --- 4. trade guard: one flat midday bar if nothing completed for a long time
        if step <= self.flat_until:
            lots = 0; why += " refresh"
        elif (done < MIN_TRADES and lots != 0 and s == int(np.sign(lots)) and int(row["hour"]) == 12
              and step - self.last_close_step >= REFRESH_BARS and self.held >= 1):
            self.flat_until = step; lots = 0; why += " refresh"
        if step >= total - 3:
            lots = 0; why += " end"
        info.update({"why": why, "done": done})
        return lots, info
