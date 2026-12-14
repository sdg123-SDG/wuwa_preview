"""Create independent blank review materials. Stratify only on episode and topic; never select by model outcome."""

from combine3 import *
from diversity3 import decode
from scipy.optimize import linprog
from html import escape
import itertools

BASE = ROOT / "review"
CODES = ("合适", "不合适", "不确定")


def sample():
    rng = np.random.default_rng(SEED)
    pool = defaultdict(list)
    for v in VERS:
        for r in test_labs(v, True):
            pool[(v, r["topic"])].append(r)
    keys = sorted(pool)
    topics = sorted(set(a[1] for a in keys))
    A = np.array(
        [[v == k[0] for k in keys] for v in VERS] + [[c == k[1] for k in keys] for c in topics],
        float,
    )
    b = np.array([4] * len(VERS) + [3] * len(topics))
    z = linprog(
        rng.uniform(size=len(keys)), A_eq=A, b_eq=b, bounds=(0, 1), method="highs", integrality=1
    )
    assert z.success
    rows = [pool[keys[i]][rng.integers(len(pool[keys[i]]))] for i in np.flatnonzero(z.x > 0.5)]
    assert (
        len(rows) == 36
        and set(Counter(r["v"] for r in rows).values()) == {4}
        and set(Counter(r["topic"] for r in rows).values()) == {3}
    )
    rng.shuffle(rows)
    return rows


def model_orders(v):
    a = loadscore(v, "fixed")
    b = loadscore(v, "bag/binary_gist")
    q = layout(v)
    pair = ((pergroup(q, a) + pergroup(q, b)) * 0.5).astype("f4")
    return dict(legacy=historder(v), mix=order(q, pair), mmr=decode(v, q, pair, ("mmr", 0.5)))


def make():
    BASE.mkdir(exist_ok=True)
    lookup = {v: model_orders(v) for v in VERS}
    rng = np.random.default_rng(SEED + 13)
    blank = []
    public = []
    secret = []
    for i, r in enumerate(sample(), 1):
        v = r["v"]
        chapter = f"Q{i:02d}"
        ix = {m: ids[r["j"]] for m, ids in lookup[v].items()}
        all_ix = sorted(set(itertools.chain.from_iterable(ix.values())))
        rare = sorted(set(range(len(r["t"]))) - set(all_ix))
        if rare:
            all_ix.append(int(rng.choice(rare)))
        rng.shuffle(all_ix)
        candidates = []
        for j, k in enumerate(all_ix):
            t = r["t"][k]
            id = chapter + "-" + chr(65 + j)
            item = dict(
                id=id,
                second=t,
                when=showtime(t),
                frame=f"/frame/{v}/{t}.jpg",
                relative=f"../../../data/frames/{v}/t_{t:06d}.jpg",
            )
            candidates.append(item)
            blank.append(dict(id=id, judgment="", note=""))
            secret.append(
                dict(
                    id=id,
                    q=chapter,
                    v=v,
                    start=r["start"],
                    t=t,
                    annotated=int(r["g"][k] > 0),
                    **{m: (a.index(k) + 1 if k in a else 0) for m, a in ix.items()},
                )
            )
        public.append(
            dict(
                chapter=chapter,
                v=v,
                start=r["start"],
                end=r["end"],
                topic=r["topic"],
                images=candidates,
            )
        )
    f = BASE / "blank.csv"
    if f.is_file() and readcsv(f) != blank:
        raise RuntimeError("Do not overwrite edited review CSV")
    write_csv(f, blank)
    dump(BASE / "prompts.json", public, True)
    write_csv(BASE / "audit_only" / "mapping.csv", secret)
    assert len(set(a["id"] for a in blank)) == len(blank)
    dump(
        BASE / "stats.json",
        dict(
            chapters=len(public),
            frames=len(blank),
            seed=SEED,
            completed=0,
            judgments="not collected",
            per_episode=Counter(x["v"] for x in public),
            per_topic=Counter(x["topic"] for x in public),
        ),
        True,
    )
    print(len(public), "blind chapters", len(blank), "unrated samples")


def score(file):
    # Do not assign an automatic label to any unanswered item or overwrite reviewer input.
    inp = Path(file).resolve()
    rows = readcsv(inp)
    index = {r["id"]: r for r in rows}
    truth = readcsv(BASE / "audit_only" / "mapping.csv")
    assert len(rows) == len(index) and set(index) == {q["id"] for q in truth}
    for r in rows:
        assert r["judgment"] in CODES + ("",), r["id"]
    complete = Counter(r["judgment"] for r in rows)
    block = defaultdict(list)
    for x in truth:
        block[x["q"]].append(x)
    planned = []
    for j, images in block.items():
        used = [x for x in images if any(int(x[k]) > 0 for k in ("legacy", "mix", "mmr"))]
        if any(index[x["id"]]["judgment"] not in CODES[:2] for x in used):
            continue
        y = {
            m: float(np.mean([index[x["id"]]["judgment"] == "合适" for x in used if int(x[m]) > 0]))
            for m in ("legacy", "mix", "mmr")
        }
        planned.append(dict(v=used[0]["v"], q=j, **y))
    result = dict(counts=dict(complete), fully_comparable=len(planned))
    if planned:
        per_v = []
        for v in VERS:
            take = [{m: r[m] for m in ("legacy", "mix", "mmr")} for r in planned if r["v"] == v]
            if take:
                per_v.append(summary(take))
        result.update(videos=len(per_v), suitability=summary(per_v))
        if len(per_v) == 9:
            result["mix_delta_per_video"] = paired([r["mix"] - r["legacy"] for r in per_v])
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--assess")
    a = p.parse_args()
    if a.assess:
        score(a.assess)
    else:
        make()
