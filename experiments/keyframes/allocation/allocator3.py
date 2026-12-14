"""A small binary linear program over chapter prefixes. No human references are consulted here."""

from base3 import *
from metrics3 import h, ham
from brief3 import allocate, inputs
from information3 import screen_words
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits
from collections import Counter
import warnings

PLAN = read(ROOT / "allocator_plan.json")
M = PLAN["compare"]


def stage_scores(v):
    with np.load(ROOT / f"rerank/second/{v}/auto.npz") as z:
        assert tuple(z["train"]) == split(v)[0] and str(z["v"]) == v
        return z["t"], np.where(z["index"] < 6, z["mix_6"], z["mix_99"])


def cost_rows(v, q, three, prob, typed, imp):
    costs = []
    for (r, sl), top in zip(slices(q), three, strict=True):
        assert len(top) == 3 and len(set(top)) == 3
        D = ham(h(v)[top])
        p = dict(zip(r["t"], prob[sl]))
        for num in (1, 2, 3):
            items = top[:num]
            a, b = np.triu_indices(num, 1)
            d = D[a, b]
            duplicate = int((d < 12).sum())
            near = int((d < 7).sum())
            # Count new, nontrivial word/class pairs beyond the first image. Class predictions, not external evidence.
            first = top[0]

            def active(t):
                return {
                    (s, c)
                    for s, c in typed[t]
                    if s in imp[t]
                    and len(s) > 1
                    and imp[t][s] >= 0.35
                    and CLASSES[c] not in ("版本名", "无信息")
                }

            unique = set().union(*(active(i) for i in items)) - active(first)
            extra = {w for w, c in unique}
            mass = sum(max(imp[j].get(w, 0.0) for j in items) for w in sorted(extra))
            val = sum(float(p[t]) for t in items[1:])
            gate = float(np.clip(r["screen_score"], 0.03, 0.97))
            costs.append(
                dict(
                    count=num,
                    n3=int(num == 3),
                    near=near,
                    duplicates=duplicate,
                    fraction=int(duplicate * (3 if num == 2 else 1)),
                    warnings=int(not r["keep"]) * (num - 1),
                    terms=len(unique),
                    confidence=round(1000.0 * np.log1p(mass)),
                    cards=int(len(unique) > 0),
                    utility=val,
                    gated=val * gate,
                    emphasis=val * (1.0 + mass / (1.0 + mass)),
                )
            )
    return costs


def solve(q, three, base, fields, kind):
    n = len(q)
    assert len(fields) == n * 3
    A = {k: np.asarray([row[k] for row in fields], dtype="f8") for k in fields[0]}
    B = np.eye(3, dtype=int)[np.array(list(map(len, base))) - 1].ravel()
    s = {k: float(a @ B) for k, a in A.items()}
    rows = list(np.eye(n).repeat(3, axis=1))
    lower = [1.0] * n
    upper = [1.0] * n

    def add(k, direction):
        rows.append(A[k])
        lower.append(s[k] if direction in ("min", "eq") else -np.inf)
        upper.append(s[k] if direction in ("max", "eq") else np.inf)

    add("count", "eq")
    if kind != "relaxed":
        add("n3", "eq")
    if kind != "count":
        for k in ("duplicates", "near", "fraction", "warnings"):
            add(k, "max")
    if kind not in ("count", "duplicate"):
        for k in ("terms", "confidence", "cards"):
            add(k, "min")
    target = {"quality_gate": "gated", "quality_text": "emphasis"}.get(kind, "utility")
    objective = A[target].copy()
    # Fixed tiny tie-break based only on preserving the prior recommendation.
    obj = objective + 1.0e-10 * B
    matrix = csr_matrix(np.array(rows))
    assert np.all(matrix @ B >= lower) and np.all(matrix @ B <= upper)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options.*")
        result = milp(
            -obj,
            integrality=np.ones(len(B)),
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(matrix, lower, upper),
            options=dict(presolve=True, mip_rel_gap=0.0, threads=1, random_seed=20261212),
        )
    assert result.success, (kind, result.message)
    win = np.rint(result.x).astype(int)
    assert (
        (matrix @ win >= lower).all()
        and (matrix @ win <= upper).all()
        and objective @ win + 1.0e-5 >= objective @ B
    )
    out = [t[: j + 1] for t, j in zip(three, win.reshape(n, 3).argmax(1))]
    assert all(t[0] == a[0] for t, a in zip(out, three)) and sum(map(len, out)) == sum(
        map(len, base)
    )
    if kind != "relaxed":
        assert Counter(map(len, base)) == Counter(map(len, out))
    info = dict(
        method=kind,
        objective=target,
        baseline=s,
        solution={k: float(a @ win) for k, a in A.items()},
        changed=sum(x != z for x, z in zip(base, out)),
        gap=float(result.mip_gap),
        status=str(result.message),
    )
    return out, info


def propose(v, q, y, three, typed, imp, prob, methods=M):
    base = allocate(v, q, y, three, "priority_text", imp=imp)
    costs = cost_rows(v, q, three, prob, typed, imp)
    out = {"base": base}
    meta = {}
    for kind in methods:
        out[kind], meta[kind] = solve(q, three, base, costs, kind)
    return out, meta


def go():
    for v in VERS:
        tr, val = split(v)
        t, p = stage_scores(v)
        q, y, z = inputs(v, ROOT / "consensus")
        assert np.array_equal(t, flat(q))
        raw, typed, imp = screen_words(v, tr)
        out, meta = propose(v, q, y, z, typed, imp, p)
        dump(
            ROOT / f"allocation/{v}.json",
            dict(
                episode=v,
                train=tr,
                valid=val,
                proposal=out,
                solver=meta,
                plan=sha(ROOT / "allocator_plan.json"),
            ),
            True,
        )
        print(v, {k: d["changed"] for k, d in meta.items()}, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        go()
