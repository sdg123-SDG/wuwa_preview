"""File integrity and scope checks for the three saved offline deliverables.
Source/experiment tables are separate from the machine-only export and unanswered human review sheets.
"""

from base3 import *
import platform, importlib.metadata as md
from collections import Counter
import ast, io


def inventory():
    from run3 import STAGES

    hashes = read(ROOT / "audit/survey.json")["sha256"]
    for k, v in hashes.items():
        assert sha(PROJECT / k) == v, k
    programs = sorted(
        list(ROOT.glob("*.py"))
        + list(ROOT.glob("*.json"))
        + [ROOT / "protocol.md", ROOT / "viewer.shell"]
    )
    for f in programs:
        if f.suffix == ".py":
            ast.parse(f.read_text(), filename=str(f))
        if f.suffix == ".json":
            read(f)
    files = {p.name: sha(p) for p in programs}
    libs = {
        p: md.version(p)
        for p in (
            "scikit-learn",
            "scipy",
            "numpy",
            "Pillow",
            "lightgbm",
            "torch",
            "threadpoolctl",
            "joblib",
            "imagehash",
        )
    }
    import cv2

    libs["opencv"] = cv2.__version__
    env = dict(
        python=platform.python_version(),
        platform=platform.system(),
        cpu=platform.machine(),
        packages=libs,
        compare_only="historical rank orders from snapshot",
        learned_image_prior="only optional contrastive pretraining on seven training episodes",
        scoring="frozen human decisions; no generated reviewer feedback",
        cuda_used=False,
    )
    dump(ROOT / "verification/environment.json", env, True)
    ledger = {}
    for stage, deps, slots, cmds in STAGES:
        ledger[stage] = dict(after=deps.split(), threads_estimate=slots, commands=cmds)
        for cmd in cmds:
            assert cmd.split()[0] in files
    dump(ROOT / "verification/reproduction_graph.json", ledger, True)
    rows = []
    summaries = {}
    for target in ("release", "consensus", "enhanced"):
        d = ROOT / target
        top = read(d / "manifest.json")
        assert top["total"] == dict(
            seconds=34315, chapters=507, images=1521, selected=1014, review=67
        )
        assert len(readcsv(d / "brief.csv")) == 1014 and len(readcsv(d / "all_frames.csv")) == 1521
        pages = read(ROOT / f"verification/viewer_{target}.json")
        assert pages["sha256"] == sha(d / "index.html") and pages["javascript_smoke"]
        secs = []
        sizes = []
        for v in VERS:
            tr, val = split(v)
            info = read(d / f"v{v}/manifest.json")
            base = d / f"v{v}"
            assert tuple(info["train"]) == tr and info.get("valid", info.get("validation")) == val
            assert (
                sha(base / "chapters.json") == info["json_hash"]
                and sha(base / "images.csv") == info["csv_hash"]
            )
            weights = d / f"weights/{v}"
            meta = read(weights / ("spec.json" if target == "enhanced" else "model.json"))
            assert tuple(meta["train"]) == tr and meta["validation"] == val and meta["episode"] == v
            byte = 0
            for name, signature in meta["files"].items():
                p = weights / name
                assert p.is_file() and sha(p) == signature
                if target == "release" and p.suffix in (".pt", ".npz"):
                    continue
                byte += p.stat().st_size
            sizes.append(byte)
            if target == "enhanced":
                logs = info
                time = info["elapsed"]
            else:
                logs = read(d / f"inferred_trees/v{v}/log.json")
                time = logs["seconds"]
                assert (
                    logs["test"] == v and tuple(logs["train"]) == tr and logs["validation"] == val
                )
                assert set(logs["inputs"]) >= {
                    str((UP / f"deliver/v{v}/chapters.json").relative_to(PROJECT)),
                    str(
                        (UP / f"transfer/isolated_counts/{v}/{fitname(tr)}.npz").relative_to(
                            PROJECT
                        )
                    ),
                }
            unsafe = (
                "/annotations/keyframes/",
                "/history/",
                "/datasets/",
                "/pilot_cv/",
                "/rerank/",
                "/verification/",
                "/pred/",
                "/data/asr/",
                "/annotations/topics/",
                "/scores/",
                "/reference/",
                "/rerank_repeats/",
                "/tables/",
                "/transfer/isolated_mentions/",
                "/data/experiments/",
                "/evaluation.json",
            )
            assert not any(s in path for path in logs["inputs"] for s in unsafe), (target, v)
            secs.append(time)
            rows.append(
                dict(
                    version=target,
                    v=v,
                    weight_bytes=byte,
                    cpu_seconds_observed=round(time, 3),
                    chapters=info["chapters"],
                    images=info["images"],
                    selected=info["selected"],
                    advisory=info["review"],
                    variables_checked=len(logs["inputs"]),
                )
            )
        summaries[target] = dict(
            weight_mb=float(np.mean(sizes) / 1.0e6),
            min_mb=min(sizes) / 1.0e6,
            max_mb=max(sizes) / 1.0e6,
            median_seconds=float(np.median(secs)),
            median_note="initial replay under shared CPU load, feature caches already exist",
        )
    write_csv(ROOT / "verification/serving.csv", rows)
    outdir = ROOT / "verification"
    targets = ("release", "consensus", "enhanced", "review", "review_pairs", "reports")
    for other in ("ordered", "dashboard", "review_first"):
        if (ROOT / other).is_dir():
            targets += (other,)
    integrity = {}
    for folder in targets:
        for p in sorted((ROOT / folder).rglob("*")):
            if p.is_file() and not p.name.endswith(".tmp"):
                integrity[str(p.relative_to(ROOT))] = sha(p)
    dump(outdir / "code.json", files, True)
    dump(outdir / "serving.json", summaries, True)
    dump(
        outdir / "published_integrity.json",
        dict(sha256=integrity, scope=list(targets), unchanged_sources=len(hashes)),
        True,
    )
    print(
        len(files),
        "sources",
        len(integrity),
        "outputs",
        len(hashes),
        "source digests stable",
        summaries,
    )


if __name__ == "__main__":
    inventory()
