"""Second, stricter check. Re-discover pairs from all 576 using earlier returns alone."""

import numpy as np
import pandas as pd

from .links import links
from .pairs import design
from .search import paths, sr
from .tapes import OUT, books


def main():
    data = books()
    mats = {name: design(f) for name, (_, _, f, _) in data.items()}
    results = []
    choices = []
    for name, args in data.items():
        b, _, f, _r = args
        ps = links(*args)
        for mode in ["single", "joint"]:
            q = ps["strong"].astype(int).copy()
            for i in range(6, 9):
                start = 36 + 170 * i
                # Align the training dates across tapes. Use the prior 340 complete weekdays.
                day = f.index[start]
                ics = []
                for tape, mat in mats.items():
                    if mode == "single" and name != tape:
                        continue
                    prev = mat.loc[mat.index < day].tail(340)
                    ret = data[tape][-1].loc[prev.index]
                    ics.append(prev.corrwith(ret))
                avg = pd.concat(ics, axis=1).mean(axis=1, skipna=False)
                keys = []
                used = set()
                for label in avg.abs().dropna().sort_values(ascending=False).index:
                    pair = tuple(el.split(".")[0] for el in label.split("*"))
                    if pair in used:
                        continue
                    used.add(pair)
                    keys.append(label)
                    if len(keys) == 3:
                        break
                choices.append(
                    dict(
                        tape=name,
                        mode=mode,
                        start=day,
                        terms=",".join(("+" if avg[k] > 0 else "-") + k for k in keys),
                    )
                )
                signal = mats[name].iloc[start : start + 170][keys] @ np.sign(avg[keys])
                q[start * 12 : (start + 170) * 12] += signal.values.astype(int).repeat(12)
            for label, fee, lag in [("base", 2.5, 0), ("stress", 5, 1)]:
                y = paths(b, np.clip(q, -2, 2), fee, lag)[0, 6:]
                results.append(
                    dict(tape=name, mode=mode, case=label, recent=sr(y.ravel()), last=sr(y[-1]))
                )
    print(pd.DataFrame(results).round(2))
    pd.DataFrame(results).to_csv(OUT / "selection.csv", index=False)
    pd.DataFrame(choices).to_csv(OUT / "selected_pairs.csv", index=False)


if __name__ == "__main__":
    main()
