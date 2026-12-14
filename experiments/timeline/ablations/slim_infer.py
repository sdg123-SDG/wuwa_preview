"""CPU-only deployment check on test-fold caches, without category arrays or kernel predictions."""

import strict_replay
from common import *
from threadpoolctl import threadpool_limits
from argparse import ArgumentParser
import time

OUT = ROOT / "slim" / "portable"


def forbid(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)):
        p = str(args[0])
        if any(
            k in p
            for k in (
                "/branch/",
                "/data/annotations/topics/",
                "level2_ocr_block.npz",
                "/predictions.npz",
                "/asrf/evaluation.json",
            )
        ):
            raise RuntimeError("Blocked inference input " + p)


def protect():
    sys.addaudithook(forbid)
    from numpy.lib.npyio import NpzFile

    load = NpzFile.__getitem__

    def get(self, key):
        if key in ("category", "boundary", "human_label", "text_fixed"):
            raise RuntimeError(key)
        return load(self, key)

    NpzFile.__getitem__ = get


def bundle():
    for meth in ("direct", "distill"):
        for i in range(3):
            p = read(ROOT / f"compact/{meth}_lean/{i}/report.json")
            assert p["streams"] == ["motion_lean"]
            for v in VERS:
                tr, val = split(v)
                m = read(ROOT / f"order/isolated_counts/three/valid/{v}/decoder.json")
                t = p["trace"][v]
                assert tuple(t["train"]) == tr == tuple(m["train"]) and t["val"] == val
                rule = dict(
                    order=t["selected"],
                    policy=t["policy"],
                    threshold=t["threshold"],
                    prior=m["parameters"],
                    train=tr,
                    val=val,
                )
                assert rule["order"] == max(t["order_valid"], key=t["order_valid"].get)
                assert rule["policy"] == max(t["boundary_valid"], key=lambda z: z[1])[0]
                dump(OUT / f"{meth}_{i}" / v / "policy.json", rule)


def heads(v):
    from cut_advanced import arrays
    import lightgbm as lgb
    from scipy.ndimage import gaussian_filter1d

    tr, val = split(v)
    root = ROOT / f"cuts/isolated_counts/motion_lean/{v}"
    x = arrays("isolated", "counts", v, tr, "lean")
    streams = {}
    for k in ("all", "same", "switch"):
        net = lgb.Booster(model_file=str(root / (k + ".txt")))
        streams[k] = gaussian_filter1d(net.predict(x, num_threads=1), 1.8).astype("f4")
    return streams


def predict(v, name, f, independent=False):
    from slim import scores
    from joint import joint_decode
    from order import infer

    dest = OUT / name / v
    if independent:
        settings = read(ROOT / "slim" / "fixed" / name / v / "settings.json")
        dest = dest / "independent"
    else:
        settings = read(dest / "policy.json")
    assert tuple(settings["train"]) == split(v)[0]
    prior = {k: np.asarray(z) for k, z in settings["prior"].items()}
    p, _ = scores(name, v, False, "cpu")
    if independent:
        from episode_score import natural_cuts

        score = 0.5 * (f["all"] + f["same"] + f["switch"])
        cut = natural_cuts(score, tuple(settings["threshold"]))
    else:
        score, cut, _ = joint_decode(p, f, settings["policy"], rule=tuple(settings["threshold"]))
    topic = infer(p, cut, prior, settings["order"])
    edges = np.r_[0, cut, len(p)]
    chapters = []
    for j, (s, e) in enumerate(zip(edges[:-1], edges[1:])):
        assert (topic[s:e] == topic[s]).all()
        chapters.append(
            dict(index=j + 1, start=int(s), end_exclusive=int(e), topic=TOPICS[topic[s]])
        )
    save(dest / "seconds.npz", p=p, score=score, cuts=cut, topic=topic)
    dump(dest / "chapters.json", chapters, True)
    return len(chapters)


def run(episodes, names, independent=False):
    os.environ["WUWA_INFER_ONLY"] = "1"
    protect()
    import torch, slim, joint, cut_advanced, order

    torch.set_num_threads(2)
    threadpool_limits(1, user_api="blas")
    done = []
    for v in episodes:
        start = time.perf_counter()
        f = heads(v)
        read_tree = time.perf_counter() - start
        for name in names:
            start = time.perf_counter()
            chapters = predict(v, name, f, independent)
            done.append(
                dict(
                    episode=v,
                    name=name,
                    chapters=chapters,
                    from_cache_cpu_s=time.perf_counter() - start,
                    tree_cpu_s=read_tree,
                )
            )
        print(v, "saved", len(names), flush=True)
    if len(episodes) == 9 and len(names) == 6:
        dump(OUT / ("independent.json" if independent else "checks.json"), done, True)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--independent", action="store_true")
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--episode", choices=VERS, nargs="+", default=list(VERS))
    p.add_argument(
        "--model",
        nargs="+",
        choices=[f"{k}_{r}" for k in ("direct", "distill") for r in range(3)],
        default=["direct_0"],
    )
    a = p.parse_args()
    if a.prepare:
        bundle()
    else:
        run(a.episode, a.model, a.independent)
