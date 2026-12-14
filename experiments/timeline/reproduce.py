"""Fresh run of the two primary steps, with no access to pre-trained vectors. No package or model download."""

from common import *
import argparse, subprocess, shlex, shutil, runpy, re, gzip, datetime, time
from concurrent.futures import ThreadPoolExecutor

KEY = Path("isolated_counts/three/valid")
MODELS = ["clean_plain:asrf", "clean_plain:mix", "clean_plain:tcn", "clean:tcn"]


def stages(new_ocr=False):
    tags = [s.replace(":", "_") + "_" + str(i) for i in range(3) for s in MODELS]
    first = [["scales.py native --jobs 16"]] if new_ocr else []
    return first + [
        ["reading.py lnativerimtrack"],
        ["isolated.py lnativerimtrack isolated"],
        ["blocks.py isolated --jobs 9"],
        [
            "repair.py isolated isoguarded",
            "timebase.py isolated",
            "transfer.py isolated counts --jobs 9",
            "transfer.py isolated ctx --jobs 9",
        ],
        [
            "motion.py isolated",
            "char_pca.py isolated",
            "branch.py isolated plain --jobs 7",
            "graph_cross.py isolated --jobs 12",
        ],
        ["cut_advanced.py isolated counts clean special focused --jobs 9"]
        + ["deep.py isolated counts " + " ".join(MODELS) + " --repeat " + str(i) for i in range(3)],
        [
            "joint.py isolated_counts three --nets "
            + " ".join(tags)
            + " --streams motion_special motion_focused motion_clean"
        ],
        ["order.py joint/" + str(KEY)],
        ["export_results.py", "strict_replay.py raw", "strict_replay.py counts"],
        ["verify_final.py " + str(KEY)],
    ]


def check_path(tag):
    assert re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]{0,45}", tag)
    dest = ROOT / "replications" / tag
    assert dest.resolve().parent == ROOT / "replications" and not dest.is_symlink()
    return dest


def run_at(tag, words):
    import common

    dest = check_path(tag)
    path = dest / "scripts" / words[0]
    assert (
        path.parent == dest / "scripts"
        and path.is_file()
        and not path.is_symlink()
        and words[0].endswith(".py")
    )
    sys.path.insert(0, str(path.parent))
    common.ROOT = dest
    import strict_replay

    assert strict_replay.ROOT == dest and os.environ["WUWA_PURE"] == "1"
    sys.argv = [str(path)] + words[1:]
    runpy.run_path(str(path), run_name="__main__")


def file_digest(f):
    with gzip.open(f, "rb") as g:
        return hashlib.file_digest(g, "sha256").hexdigest()


def validate(dest):
    a, b = [read(s / "deliver/manifest.json") for s in (ROOT, dest)]
    assert a == b
    rows = []
    for fam in ("counts", "ctx", "graph"):
        p = "transfer/isolated_" + fam + "/audit.json"
        assert read(ROOT / p) == read(dest / p), fam
    for v in VERS:
        p = Path("deliver") / ("v" + v)
        qa, qb = [q / p for q in (ROOT, dest)]
        same_text = file_digest(qa / "blocks.jsonl.gz") == file_digest(qb / "blocks.jsonl.gz")
        same_chapter = read(qa / "chapters.json") == read(qb / "chapters.json")
        errs = {}
        with np.load(qa / "seconds.npz") as u, np.load(qb / "seconds.npz") as w:
            assert sorted(u.files) == sorted(w.files)
            for k in u.files:
                if u[k].dtype.kind in "if":
                    errs[k] = float(np.max(abs(u[k] - w[k])))
                else:
                    assert np.array_equal(u[k], w[k])
        rows.append(
            dict(
                v=v,
                block_output_identical=same_text,
                chapter_output_identical=same_chapter,
                maximum_errors=errs,
            )
        )
    exact = all(
        q["block_output_identical"]
        and q["chapter_output_identical"]
        and not any(q["maximum_errors"].values())
        for q in rows
    )
    orig, new = [read(d / "order" / KEY / "scores.json")["validation"] for d in (ROOT, dest)]
    z = dict(
        identical=exact,
        same_metrics=orig == new,
        episodes=rows,
        counts=a["counts"],
        pure=True,
        tag=dest.name,
    )
    dump(dest / "comparison.json", z, True)
    print("Reproduction", exact, orig == new, a["counts"], flush=True)
    assert exact and orig == new
    dump(ROOT / "verification" / ("replication_" + dest.name + ".json"), z, True)


def start(tag, new_ocr=False, resume=False, workers=4):
    dest = check_path(tag)
    if not resume:
        dest.mkdir(exist_ok=False, parents=True)
        (dest / "scripts").mkdir()
        for p in ROOT.glob("*.py"):
            shutil.copy2(p, dest / "scripts" / p.name)
        if not new_ocr:
            shutil.copytree(ROOT / "native", dest / "native")
        dump(
            dest / "plan.json",
            dict(
                stages=stages(new_ocr),
                fresh_long_edge=new_ocr,
                cache960=str(RAW),
                time_start=time.time(),
                pure=True,
                source={p.name: sha(p) for p in (dest / "scripts").glob("*.py")},
            ),
            True,
        )
    plan = read(dest / "plan.json")
    for p, h in plan["source"].items():
        assert sha(dest / "scripts" / p) == h
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "WUWA_PURE": "1",
    }

    def call(job):
        i, j, s = job
        path = dest / "logs" / f"{i:02d}_{j:02d}"
        path.parent.mkdir(exist_ok=True, parents=True)
        if path.with_suffix(".ok").exists():
            return
        begin = time.time()
        print("start", i, j, s, flush=True)
        with path.with_suffix(".txt").open("a") as f:
            proc = subprocess.run(
                [sys.executable, "-u", __file__, "_one", tag, *shlex.split(s)],
                stdout=f,
                stderr=subprocess.STDOUT,
                cwd=PROJECT,
                env=env,
            )
        if proc.returncode:
            raise RuntimeError(s + "\n" + path.with_suffix(".txt").read_text()[-1600:])
        dump(path.with_suffix(".ok"), {"start": begin, "finish": time.time(), "command": s})
        print("finish", i, j, round(time.time() - begin, 2), flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, group in enumerate(plan["stages"]):
            list(pool.map(call, [(i, j, s) for j, s in enumerate(group)]))
    validate(dest)


def verify():
    tasks = ["strict_replay.py " + t for t in ("raw", "roles", "trees", "counts", "graph")]
    tasks += [
        "verify_final.py isolated_counts/three/valid isolated_off/three/valid isolated_graph/compare/valid",
        "microcut.py --check",
    ]
    for task in tasks:
        subprocess.run(
            [sys.executable, "-u", *shlex.split(task)],
            cwd=ROOT,
            check=True,
            env={
                **os.environ,
                "WUWA_PURE": "1",
                "OMP_NUM_THREADS": "2",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
            },
        )


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "_one":
        run_at(sys.argv[2], sys.argv[3:])
    else:
        ap = argparse.ArgumentParser()
        ap.add_argument(
            "task",
            choices=["plan", "train", "resume", "compare", "verify"],
            nargs="?",
            default="plan",
        )
        ap.add_argument("tag", nargs="?", default=None)
        ap.add_argument("--new-ocr", action="store_true", help="also rerun the native OpenOCR pass")
        ap.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=4)
        a = ap.parse_args()
        if a.task == "plan":
            for i, g in enumerate(stages(a.new_ocr)):
                for c in g:
                    assert (ROOT / c.split()[0]).is_file()
                    print(i, c)
        elif a.task == "verify":
            verify()
        elif a.task == "compare":
            validate(check_path(a.tag))
        elif a.task in ("train", "resume"):
            if not a.tag:
                ap.error(
                    "Supply an unused tag for training or the exact previous tag for resuming."
                )
            start(a.tag, a.new_ocr, a.task == "resume", a.workers)
