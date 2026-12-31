from .data import SRC, load, np, pd


def markets():
    for k in range(1, 6):
        if k == 5:
            b, n, y, a = load()
        else:
            from chall4_lab.tapes import view

            b, n, a, _ = view(
                SRC.parent / ("muniquant_qualifier_history" + (" " + str(k) if k > 1 else ""))
            )
            y = 1e4 * np.log(b.close / b.open).values.reshape(-1, 12)
        i = len(y) - 522 if k < 5 else 1044
        yield k, b, n, y, a, i


if __name__ == "__main__":
    for k, b, _n, y, a, i in markets():
        x = pd.Series(y.sum(1), index=a.index)
        z = x.iloc[i:]
        p = b.open.values[::12][i:]
        w = y[i:]
        print(k, len(z), a.index[i], p.min(), p.max(), "hourly sd", np.round(w.std(0), 1))
        print(
            "correlations price",
            round(np.corrcoef(z, np.log(p))[0, 1], 2),
            "prev returns",
            np.round(
                [
                    z.corr(x.shift().rolling(j).sum())
                    for j in [1, 2, 3, 5, 10, 20, 40, 80, 160, 260, 520]
                ],
                2,
            ),
        )
        r = pd.Series(w.ravel())
        print("hourly", np.round([r.autocorr(lag) for lag in range(1, 15)], 3))
        print(
            "intra mo",
            np.round(
                [
                    np.corrcoef(w[:, :j].sum(1), w[:, j:].sum(1))[0, 1]
                    for j in [1, 2, 3, 4, 6, 8, 10]
                ],
                2,
            ),
        )
        print("monthly levels", np.round(p[::25]).astype(int))
