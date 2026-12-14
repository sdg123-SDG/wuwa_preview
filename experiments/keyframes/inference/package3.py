"""Package only the compact deployment weights and normalizers, independent of any test labels or stored test scores."""

from base3 import *
import shutil


def publish_bytes(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        assert sha(src) == sha(dest), f"Existing artifact differs: {dest}"
        return
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as f:
        with open(src, "rb") as g:
            shutil.copyfileobj(g, f)
    os.replace(f.name, dest)


def export(v):
    p = ROOT / "models"
    out = ROOT / "release" / "weights" / v
    ens = read(ROOT / f"scores/bag/binary_gist/{v}.json")
    tr, val = split(v)
    assert tuple(ens["train"]) == tr and ens["validation"] == val
    for i, name in enumerate(ens["members"]):
        source = p / name / v
        m = read(ROOT / f"scores/{name}/{v}.json")
        assert tuple(m["train"]) == tr and m["validation"] == val
        publish_bytes(source / "tree.txt", out / f"binary_{i}.txt")
    tree_dir = p / f"jitter/plain/{v}"
    data = read(tree_dir / "fit.json")
    assert tuple(data["train"]) == tr
    for i, head in enumerate(data["grid"]):
        publish_bytes(
            tree_dir / (head["model"] + "_" + str(head["seed"]) + ".txt"), out / f"shift_{i}.txt"
        )
    nd = p / f"shift_net/plain_pgl_top/{v}"
    conf = read(nd / "spec.json")
    assert tuple(conf["train"]) == tr and conf["val"] == val
    for i, sd in enumerate(conf["seeds"]):
        publish_bytes(nd / f"{sd}.pt", out / f"attention_{i}.pt")
    with np.load(nd / "scores.npz") as z:
        save(out / "normalizer.npz", mu=z["mu"], sd=z["sd"], names=z["names"])
    gate = read(ROOT / f"need/{v}/thresholds.json")
    assert tuple(gate["train"]) == tr
    publish_bytes(ROOT / f"need/{v}/models.joblib", out / "advisory.joblib")
    assets = sorted(p for p in out.iterdir() if p.name != "model.json")
    size = sum(p.stat().st_size for p in assets if p.name != "advisory.joblib")
    spec = dict(
        episode=v,
        train=tr,
        validation=val,
        component="compact",
        attention=conf["config"],
        nn_params=conf["dimension"],
        bag=len(ens["members"]),
        shift=len(data["grid"]),
        networks=len(conf["seeds"]),
        schedules=read(ROOT / "jitter_plan.json")["views"],
        weights=[0.5, 0.25, 0.25],
        mmr=0.5,
        min_gap=3,
        unseen_penalty=0.5,
        abstain_gate=gate["thresholds"]["mix"]["safe"],
        count=gate["counts"],
        rank_bytes=size,
        advisory_bytes=(out / "advisory.joblib").stat().st_size,
        files={p.name: sha(p) for p in assets},
    )
    dump(out / "model.json", spec, True)
    return spec


if __name__ == "__main__":
    stats = [export(v) for v in VERS]
    dump(ROOT / "release/weights/summary.json", stats, True)
    print(
        len(stats),
        int(np.mean([m["rank_bytes"] for m in stats])),
        int(np.mean([m["advisory_bytes"] for m in stats])),
    )
