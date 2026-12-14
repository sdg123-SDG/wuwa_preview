from deployed3 import *
from scipy.special import softmax


def validate_fuse(pool):
    nm = "valmix"
    fam = "second"
    for v in VERS:
        tr, val = split(v)
        score = [metrics_for(m, v, "val", clean=True)["n3"] for m in pool]
        w = 0.5 * softmax(np.array(score) / 0.03) + 0.5 / len(pool)
        out = {}
        for part in ("val", "test", "auto"):
            out[part] = blend(v, pool, part, w, "z").astype("f4")
            out[part + "_t"] = flat(query(v, part))
        save(dest(fam, nm, v), train=tr, valid=val, held=v, **out)
        dump(
            dest(fam, nm, v).with_suffix(".json"),
            dict(
                members=pool,
                train=tr,
                validation=val,
                valid_values=score,
                weights=w.tolist(),
                kind="z",
            ),
        )


def run():
    spec = read(ROOT / "round2_choices.json")
    names = spec["pool"]
    for k, v in spec["groups"].items():
        write_blend("second", k, v)
    validate_fuse(names)
    allm = (
        names
        + ["kernel/" + i for i in ("absolute", "rank", "rich", "image", "content")]
        + ["second/" + k for k in list(spec["groups"]) + ["valmix"]]
    )
    results(["old:orig"] + allm, "round_two")
    auto_multi(allm, "round_two_auto")


if __name__ == "__main__":
    run()
