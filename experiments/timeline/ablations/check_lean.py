"""Re-score the portable CPU outputs after the label-free inference process has exited."""

from common import *
from episode_score import *
from compact import TRIALS


def run():
    dest = ROOT / "slim/portable"
    fixed = ROOT / "slim/fixed"
    baseline = read(fixed / "comparisons.json")
    records = read(dest / "independent.json")
    assert len(records) == 54
    out = []
    for job in records:
        v, name = job["episode"], job["name"]
        p = dest / name / v / "independent"
        d = fixed / name / v
        z = dict(np.load(p / "seconds.npz"))
        pos = np.load(d / "results.npz")
        chapters = read(p / "chapters.json")
        data = read(ROOT / "slim" / name / v / "out.json")
        sec = sum(int(m["end_exclusive"] - m["start"]) for m in chapters)
        assert sec == len(z["topic"]) == read(PREP / f"v{v}.json")["seconds"]
        assert np.array_equal(z["cuts"], [c["start"] for c in chapters[1:]])
        assert np.array_equal(
            z["topic"],
            np.repeat(
                [TOPICS.index(c["topic"]) for c in chapters], np.diff(np.r_[0, z["cuts"], sec])
            ),
        )
        c = cutscore(v, z["cuts"])
        t = topic_score(v, z["topic"])
        assert np.array_equal(z["cuts"], pos["natural"]), (v, name)
        assert np.array_equal(z["topic"], pos["validation"]), (v, name)
        assert c == baseline[name]["validation"]["folds"][v]["natural"]
        assert t == baseline[name]["validation"]["folds"][v]["topic"]
        out.append(
            dict(
                name=name,
                v=v,
                seconds=sec,
                chapters=len(chapters),
                params=data["parameters"],
                topics=t,
                cuts=c,
            )
        )
    r = {}
    for family in ("direct", "distill"):
        rows = [baseline[family + "_" + str(i)]["validation"] for i in range(3)]
        scores = [t["metrics"]["topic"]["F"] for t in rows]
        r[family] = dict(
            topic=float(np.mean(scores)),
            scores=scores,
            strict=[t["strict"]["both"] for t in rows],
            automatic=rows[0]["metrics"]["natural"],
            equal=rows[0]["metrics"]["equal"],
        )
        print(family, scores, r[family]["topic"], r[family]["strict"])
    counts = [x["params"] for x in out]
    costs = {
        q: sum(
            read(ROOT / "deep/isolated_counts" / tag / q / "out.json")["parameters"]
            for tag in read(ROOT / f"joint/isolated_counts/three/valid/{q}/out.json")["nets"]
        )
        for q in VERS
    }
    result = dict(
        inference_without_teacher=True,
        min_params=min(counts),
        max_params=max(counts),
        main=costs,
        runs=len(out),
        same_labels=True,
        same_boundaries=True,
        results=r,
        details=out,
    )
    dump(ROOT / "verification/slim_cpu.json", result, True)
    print(len(out), min(counts), max(counts), sum(x["seconds"] for x in out))


if __name__ == "__main__":
    run()
