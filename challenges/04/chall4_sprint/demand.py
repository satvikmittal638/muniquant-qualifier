"""Independent reconstruction and intraday timing tests of the Antigravity hypotheses."""

import numpy as np

from .study import RULE, links, run


def signals(args):
    _, _, f, _ = args

    def sign(k, windows=("pre", "aft")):
        return np.sign(sum((f[k + "_" + w + "+"] - f[k + "_" + w + "-"]).values for w in windows))

    m, p = [(f[k] > 0).astype(int).values for k in ("INVE_pre-", "INVE_pre+")]
    pair = m + p - 1
    pm = sign("GEOP") * sign("TRAD") + np.sign(
        sign("ENER") * (sign("TRAD", ["pre"]) + sign("GEOP", ["aft"]))
    )
    base = pair + 2 * (f["INVE_aft+"] > 0).values - f["INVE_int+"].shift().gt(0).values + pm
    conflict = ((pair == 1) & (pm < 0)).astype(int)
    return base, conflict, sign("PHYS"), sign("PHYS", ["pre"]), sign("PHYS", ["aft"])


def demand(args):
    raw, conflict, dm, pre, aft = signals(args)
    data = {}

    def add(key, x):
        data[key] = np.clip(x, -2, 2).astype("int8").ravel()

    h = np.arange(8, 20)
    base = np.repeat(raw[:, None], 12, axis=1)
    add("armed", base)
    np.testing.assert_array_equal(data["armed"], links(*args)[RULE])
    for tag, q in [("plain", base), ("conflict", base - conflict[:, None])]:
        if tag == "conflict":
            add(tag, q)
        for scope, vote in [("pre", pre), ("aft", aft), ("all", dm)]:
            for start, end in [
                (8, 20),
                (9, 20),
                (8, 12),
                (8, 14),
                (8, 16),
                (9, 12),
                (9, 14),
                (9, 16),
                (10, 16),
            ]:
                active = (h >= start) & (h < end)
                v = vote[:, None] * active
                add(f"{tag}_{scope}_{start}_{end}", q - v)
            # Avoid forcing an additional order when a signal opposes another.
            add(f"{tag}_{scope}_confirm", q - vote[:, None] * (q * vote[:, None] < 0))
            add(f"{tag}_{scope}_veto", q - vote[:, None] * (q * vote[:, None] > 0))
            add(f"{tag}_{scope}_neutral", q - vote[:, None] * (q == 0))
    return data


if __name__ == "__main__":
    run(demand, "demand")
