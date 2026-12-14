"""Pure-input regression tests. Cached optional image vectors are prohibited in this process."""

import os, sys

os.environ["WUWA_PURE"] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from common import *
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits
import joblib


def prohibit(event, args):
    if event != "open" or not isinstance(args[0], (str, bytes)):
        return
    p = str(args[0]).lower()
    if any(
        k in p
        for k in (
            "img_clip.npy",
            "txt_clip.npy",
            "/data/asr/",
            "/data/claude_label/",
            "/data/vlm_pilot/",
            "visual_reference.json",
            "visual_transcripts.json",
            "/models/chinese-clip",
            "/models/large-v3",
            "/data/assist/",
        )
    ):
        raise RuntimeError("Access to excluded material in the pure path: " + p)


sys.addaudithook(prohibit)
MODE = "isolated"


def verify_source(v):
    threadpool_limits(1)
    import motion, timebase, branch
    from lexicon import norm

    d, words = timebase.encode((MODE, v), inspect_only=True)
    was = dict(np.load(ROOT / "timeline" / MODE / (v + ".npz")))
    recorded = read(ROOT / "timeline" / MODE / (v + ".json"))
    assert list(words) == recorded
    for k in ("layout", "cues", "tnov", "clock"):
        assert np.array_equal(d[k], was[k]), k
    assert np.array_equal(d["vnov"][:, 60:], was["vnov"][:, 60:])
    ix = [i for i in range(d["basic"].shape[1]) if i not in (15, 16)]
    assert np.array_equal(d["basic"][:, ix], was["basic"][:, ix])
    n = len(d["clock"])
    assert np.array_equal(
        d["stats"].reshape(n, 9, -1)[:, :, ix], was["stats"].reshape(n, 9, -1)[:, :, ix]
    )
    f = motion.task((MODE, v), recheck=d)
    z = dict(np.load(ROOT / "motion" / MODE / (v + ".npz")))
    for k in ("recurrence", "markers", "changes", "extreme"):
        assert np.allclose(f[k], z[k], atol=2e-6), k
    assert set(branch.FAMILIES["plain"]) == set(["av", "cues", "sub", "scr", "pos"])
    gram = branch.episode(MODE, v)
    start, end = read(branch.folder(MODE) / "index.json")[v]
    ids = np.linspace(0, end - start - 1, 27).astype(int)
    worst = 0.0
    for view in branch.FAMILIES["plain"]:
        a = gram[view]
        if view == "pos":
            d2 = sum((a[ids, k, None] - a[None, :, k]) ** 2 for k in [0, 2, 4, 5, 6, 7])
            expect = 0.65 * np.exp(-8 * d2) + 0.35 * np.exp(-60 * d2)
        else:
            expect = a[ids] @ a.T
            if hasattr(expect, "toarray"):
                expect = expect.toarray()
        K = np.load(branch.folder(MODE) / (view + ".npy"), mmap_mode="r")
        worst = max(worst, float(np.max(abs(K[ids + start, start:end] - expect))))
    assert worst < 1.0e-4, worst
    vals = np.load(ROOT / "features" / MODE / f"{v}.npz")
    b = read(ROOT / "reads" / MODE / f"{v}.json")
    g = read(ROOT / "reads/isoguarded" / f"{v}.json")
    assert len(b) == len(g) == n
    pre = read(ROOT / "features" / MODE / f"{v}.json")
    assert [z["text"].strip() for r in b for z in r["blocks"]] == pre
    assert np.array_equal(np.repeat(np.arange(n), [len(f["blocks"]) for f in b]), vals["t"])
    assert all(
        x["quad_px"] == y["quad_px"]
        for f, h in zip(b, g, strict=True)
        for x, y in zip(f["blocks"], h["blocks"], strict=True)
    )
    return dict(episode=v, seconds=n, blocks=len(pre), gram_max_error=worst)


def roles_check(task):
    from transfer import load_video, model_dir, compute_profiles, raw_preds
    from graph_cross import infer_graph
    import torch
    from timebase import nov

    threadpool_limits(1)
    torch.set_num_threads(1)
    tr, tg = task
    name = fitname(tr)
    info = {}
    for family in ("counts", "ctx", "graph"):
        root = model_dir(MODE, family)
        model = joblib.load(root / (name + ".joblib"))
        assert tuple(model["train" if family == "graph" else "allowed"]) == tr
        for v in tg:
            with np.load(root / v / (name + ".npz")) as z:
                assert str(z["episode"]) == v and tuple(z["train"]) == tr and v not in tr
                n = read(PREP / f"v{v}.json")["seconds"]
                assert z["x"].shape == (n, 68) and np.isfinite(z["x"]).all()
                assert np.allclose(nov(z["x"]), z["change"], atol=1.0e-6)
    for v in tg:
        d = load_video(MODE, v)
        saved = {}
        for family in ("counts", "ctx", "graph"):
            root = model_dir(MODE, family)
            model = joblib.load(root / (name + ".joblib"))
            if family == "graph":
                with np.load(root / "edges" / (v + ".npz")) as z:
                    p = infer_graph(model, d, dict(z))
                q = 0.5 * (p + saved["ctx"])
            else:
                _, q = raw_preds(model, d)
            saved[family] = q
            prof = compute_profiles(q, d)
            with np.load(root / v / (name + ".npz")) as z:
                err = float(np.max(abs(z["x"] - prof)))
                assert err < 1.0e-4, (v, family, err)
                if "links" in z:
                    assert np.allclose(z["links"], q, atol=0.0005)
                info[family + "_" + v] = err
    return dict(train=tr, targets=tg, errors=info)


def tree_check(job):
    import cut_advanced
    import lightgbm as lgb
    from scipy.ndimage import gaussian_filter1d

    threadpool_limits(1)
    family, setting, test = job
    path = cut_advanced.root_dir(MODE, family, setting) / test
    z = read(path / "out.json")
    tr, val = split(test)
    assert tuple(z["train"]) == tr and z["val"] == val
    errs = []
    for v in (test, val):
        x = cut_advanced.arrays(MODE, family, v, tr, setting)
        for k, item in z["trace"].items():
            assert item["best"] == min(item["checks"])[1]
            booster = lgb.Booster(model_file=str(path / (k + ".txt")))
            pred = gaussian_filter1d(
                booster.predict(x, num_iteration=item["best"], num_threads=1), 1.8
            )
            with np.load(path / "scores.npz") as p:
                err = float(np.max(abs(p[("" if v == test else "valid_") + k] - pred)))
                assert err < 1.0e-5, (job, v, k, err)
            errs.append(err)
    return dict(family=family, setting=setting, test=test, heads=len(errs), max_error=max(errs))


def neural_check(family):
    import torch
    from deep import replay, configure

    configure()
    report = []
    for root in sorted((ROOT / "deep" / (MODE + "_" + family)).glob("*")):
        if not (root / "report.json").exists():
            continue
        for v in VERS:
            a = read(root / v / "out.json")
            tr, val = split(v)
            assert tuple(a["train"]) == tr and a["val"] == val and a["test"] == v
            assert max(a["trace"], key=lambda q: q["val"])["step"] == a["best"]
            err = replay(root / v, "cuda")
            assert max(err) < 3e-5, (root, v, err)
            report.append(
                dict(name=root.name, episode=v, topic_error=err[0], boundary_error=err[1])
            )
    print(
        "verified",
        family,
        len(report),
        max(max(x["topic_error"], x["boundary_error"]) for x in report),
    )
    return report


if __name__ == "__main__":
    task = sys.argv[1]
    if task == "raw":
        with ProcessPoolExecutor(max_workers=7) as pool:
            out = list(pool.map(verify_source, VERS))
    elif task == "roles":
        with ProcessPoolExecutor(max_workers=10) as pool:
            out = list(pool.map(roles_check, groups().items()))
        assert len(out) == 63 and sum(len(t["targets"]) for t in out) == 81
    elif task == "trees":
        with ProcessPoolExecutor(max_workers=7) as pool:
            out = list(
                pool.map(
                    tree_check,
                    [
                        (f, s, v)
                        for f in ("counts", "graph", "off")
                        for s in ("clean", "special", "focused")
                        for v in VERS
                    ],
                )
            )
    elif task == "trees_mentions":
        with ProcessPoolExecutor(max_workers=7) as pool:
            out = list(
                pool.map(
                    tree_check,
                    [("mentions", s, v) for s in ("clean", "special", "focused") for v in VERS],
                )
            )
    elif task in ("counts", "graph", "mentions"):
        out = neural_check(task)
    else:
        raise ValueError(task)
    dump(ROOT / "verification" / (task + ".json"), out, True)
    print(task, len(out), flush=True)
