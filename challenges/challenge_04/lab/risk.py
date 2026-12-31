"""Vary the timing of new exposure, leverage and conviction."""

import numpy as np

from challenges.challenge_04.bot.research import features

from .links import links, tabulate


def risk(b, n, f, r):
    s = links(b, n, f, r)
    t = features(b, n)
    out = {}
    for name in ["strong.all3.1", "veto.all3.1", "v1", "strong.all5.1"]:
        a = s[name][::12]
        prev = np.r_[0, a[:-1]]
        for i in range(1, 5):
            for k, opening in {
                "long": np.maximum(0, np.minimum(a, prev)) + a.clip(max=0),
                "short": np.minimum(0, np.maximum(a, prev)) + a.clip(min=0),
                "flat": 0 * a,
                "carry": prev,
                "longflat": np.minimum(0, a),
                "reversal": np.where(a * prev < 0, 0, a),
            }.items():
                plan = s[name].reshape(-1, 12).copy()
                plan[:, :i] = opening[:, None]
                if k != "flat" and k != "longflat":
                    plan[36::170, :i] = np.where(
                        k == "short",
                        a[36::170].clip(min=0),
                        a[36::170].clip(max=0) if k == "long" else 0,
                    )[:, None]
                out[f"{name}.{k}{i}"] = plan.ravel()
        for size, q in dict(
            one=np.sign(a),
            full=a * (abs(a) > 1),
            calendar=np.where(t.calendar != 0, t.calendar * 2, a),
            throttle=np.where(r.shift().rolling(20).std() > 150, np.sign(a), a),
        ).items():
            out[f"{name}.{size}"] = q.repeat(12)
        out[name] = s[name]
    return out


if __name__ == "__main__":
    tabulate(risk)
