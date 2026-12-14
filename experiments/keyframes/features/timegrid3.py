"""Sensitivity to historical annotation timing conventions. Match by maximum cardinality then minimum offset."""

from base3 import *
from episode_score import annotations, boundary_score
from scipy.optimize import linear_sum_assignment

MODES = ("native", "five", "ten", "same_five")
DIR = ROOT / "tables/interface"


def compute():
    rows = []
    deltas = []
    counts = []
    stencil = []
    for v in VERS:
        y, b = annotations(v)
        assert np.array_equal(b, [r["start"] for r in refs(v)[1:]])
        aligned = b % 5 == 0
        orig = np.array([r["start"] for r in read(ROOT / f"interface/native/{v}.json")[1:]])
        diff = np.abs(b[:, None] - orig[None, :])
        i0, j0 = linear_sum_assignment(np.where(diff <= 15, diff, 1.0e7))
        ok = diff[i0, j0] <= 15
        i0 = i0[ok]
        j0 = j0[ok]
        for m in MODES:
            parts = read(ROOT / f"interface/{m}/{v}.json")
            c = np.array([r["start"] for r in parts[1:]])
            assert len(c) == len(orig)
            D = np.abs(b[:, None] - c[None, :])
            nearest = D.min(1)
            counts.append(
                dict(
                    v=v,
                    mode=m,
                    n=len(b),
                    on_grid=int(aligned.sum()),
                    pred=len(c),
                    mae=float(D[i0, j0].mean()),
                    precision_distance_20=float(D.min(0).clip(max=20).mean()),
                    recall_distance_20=float(nearest.clip(max=20).mean()),
                )
            )
            for t in range(0, 21):
                dx = np.where(D <= t, D, 1.0e7)
                ii, jj = linear_sum_assignment(dx)
                h0 = ii[D[ii, jj] <= t]
                e = boundary_score(b, c, y, t)
                assert e["tp"] == len(h0)
                rows.append(
                    dict(
                        v=v,
                        mode=m,
                        tol=t,
                        f1=e["f1"],
                        same=e["same_tp"],
                        hits=e["tp"],
                        on_grid=int(aligned[h0].sum()),
                        other=int((~aligned[h0]).sum()),
                    )
                )
            for i, j in zip(i0, j0):
                d0 = int(diff[i, j])
                d1 = int(D[i, j])
                deltas.append(
                    dict(
                        v=v,
                        mode=m,
                        t=int(b[i]),
                        offset=int(c[j] - b[i]),
                        original=int(orig[j]),
                        prediction=int(c[j]),
                        on_grid=int(aligned[i]),
                        same=int(y[b[i]] == y[b[i] - 1]),
                        dbefore=d0,
                        dafter=d1,
                    )
                )
    overall = []
    changes = []
    for m in MODES:
        ss = [r for r in counts if r["mode"] == m]
        t0 = sum(a["n"] for a in ss)
        t1 = sum(a["on_grid"] for a in ss)
        for t in range(0, 21):
            table = [r for r in rows if r["mode"] == m and r["tol"] == t]
            overall.append(
                dict(
                    mode=m,
                    tol=t,
                    f1=float(np.mean([r["f1"] for r in table])),
                    total=t0,
                    grid=t1,
                    offgrid=t0 - t1,
                    **{k: sum(r[k] for r in table) for k in ("hits", "same", "on_grid", "other")},
                )
            )
        d = [r for r in deltas if r["mode"] == m]
        changes.append(
            dict(
                mode=m,
                n=len(d),
                closer=sum(r["dafter"] < r["dbefore"] for r in d),
                farther=sum(r["dafter"] > r["dbefore"] for r in d),
                mae=float(np.mean([r["dafter"] for r in d])),
                auc_0_20=float(np.mean([r["f1"] for r in overall if r["mode"] == m])),
                mean_precision_distance=float(np.mean([r["precision_distance_20"] for r in ss])),
                mean_recall_distance=float(np.mean([r["recall_distance_20"] for r in ss])),
            )
        )
        print(
            m,
            [
                (r["tol"], round(r["f1"], 3), r["other"])
                for r in overall
                if r["mode"] == m and r["tol"] in [0, 1, 3, 4, 5, 6, 9, 10, 11, 15]
            ],
            changes[-1],
        )
    for k, z in [
        ("tolerance", rows),
        ("pooled", overall),
        ("reference_match", deltas),
        ("twin", counts),
        ("fixed_pairs", changes),
    ]:
        write_csv(DIR / (k + ".csv"), z)
    dump(DIR / "sensitivity.json", dict(tolerance=overall, fixed=changes), True)


if __name__ == "__main__":
    compute()
