"""Integer allocation on chronological scores. Protect short candidate lists from impossible alternatives."""

from chron_proxy3 import *
from chron_automatic3 import guard
from allocator3 import cost_rows, solve
from deploy_allocation3 import compute
from information3 import screen_words


def prepare(te):
    tr, val = windows(te)
    sys.addaudithook(guard)
    out = OUT(te)
    q = read(out / "candidates.json")
    original = read(out / "decisions.json")
    _, typed, imp = screen_words(te, tr, profile_path=rolepath(tr, te))
    keep = [i for i, r in enumerate(q) if len(r["t"]) >= 3]
    assert len(keep) == len(q) - (te == "3.6")
    q0 = [q[i] for i in keep]
    mask = np.repeat(np.isin(np.arange(len(q)), keep), [len(r["t"]) for r in q])
    path = WORK / te / "optimized"
    path.mkdir(exist_ok=True)
    decisions = {}
    counts = {}
    with threadpool_limits(limits=1):
        for tag in POLICY["groups"]:
            bank = stage(tag) / "second" / te
            spec = read(bank / "spec.json")
            assert (tuple(spec["train"]), spec["validation"], spec["episode"]) == (tr, val, te)
            assert all(sha(bank / n) == a for n, a in spec["files"].items())
            p = compute(te, q, bank, spec)
            save(path / (tag + ".npz"), t=flat(q), p=p)
            for rtag in [*POLICY["groups"], "ensemble"]:
                baseline = original[f"{rtag}_both_brief"]
                triple = original[f"{rtag}_both_top"]
                three = [triple[i] for i in keep]
                prior = [baseline[i] for i in keep]
                fields = cost_rows(te, q0, three, p[mask], typed, imp)
                for method in POLICY["arms"]:
                    short, res = solve(q0, three, prior, fields, method)
                    choices = list(baseline)
                    for i, f in zip(keep, short, strict=True):
                        choices[i] = f
                    assert Counter(map(len, choices)) == Counter(map(len, baseline))
                    assert all(g == t[: len(g)] for g, t in zip(choices, triple, strict=True))
                    name = f"{rtag}.{tag}.{method}"
                    decisions[name] = choices
                    counts[name] = res
    dump(path / "solutions.json", decisions)
    dump(
        path / "audit.json",
        dict(
            episode=te,
            train=tr,
            validation=val,
            objectives=counts,
            plan=sha(ROOT / "chrono_second_plan.json"),
        ),
    )
    print(te, len(decisions), len(keep), flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(prepare, PLAN["targets"]))
