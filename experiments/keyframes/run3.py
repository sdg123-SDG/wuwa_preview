"""Reproduce the nine folds in a new project-local run directory, or finish interrupted passes.
Execution is separate from the publication of read-only docs. No package or weight downloads.
"""

from base3 import *
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import subprocess, shlex, argparse, time, traceback

# (key, dependencies, CPU slot estimate, commands)
STAGES = [
    ("index", "", 1, ["audit3.py", "metrics3.py"]),
    ("raw", "index", 14, ["pixels3.py", "verify_raw3.py", "seconds3.py"]),
    ("inputs", "raw", 10, ["features3.py", "extra3.py"]),
    ("tree", "inputs", 16, ["trees3.py"]),
    ("net", "inputs", 10, ["nets3.py"]),
    ("forest", "inputs", 15, ["forest3.py"]),
    ("layouts", "inputs", 10, ["stage3.py warmup", "phases3.py", "jitter_data3.py"]),
    (
        "first",
        "tree net layouts",
        1,
        ["combine3.py --first", "inference3.py", "union3.py", "deployed3.py"],
    ),
    ("repeat", "layouts", 15, ["replicate3.py B C D E --workers 12"]),
    ("check", "inputs", 11, ["reference_repeat3.py --fit-only"]),
    (
        "extra_tree",
        "inputs",
        15,
        [
            "trees3.py lambda_rich binary_rich weighted_rich xend_rich lambda_gist binary_gist weighted_gist logit_gist pairs_gist lambda_baseplus binary_baseplus lambda_addon lambda_track lambda_visionplus --family extra"
        ],
    ),
    (
        "extra_net",
        "inputs",
        9,
        [
            "nets3.py set_gist_mix deep_gist_mix bigru_gist_mix mlp_gist_mix tcn_gist_mix bilstm_gist_near --family extra"
        ],
    ),
    (
        "pgl",
        "inputs",
        9,
        [
            "nets3.py pgl_brief_mix pgl_gist_mix pgl_lean_mix pgl_gist_top pgl_brief_near pgl_gist_pu deep_gist_top set_brief_top --family pgl"
        ],
    ),
    ("conv", "inputs", 18, ["conv3.py"]),
    ("shift_tree", "layouts", 17, ["jitter3.py --fit-only"]),
    ("shift_net", "layouts", 9, ["jitter_net3.py --fit-only"]),
    ("gate", "inputs", 9, ["need3.py"]),
    ("kernel", "inputs", 12, ["kernels3.py"]),
    ("round2", "first forest extra_tree extra_net pgl kernel conv", 3, ["round2_eval.py"]),
    (
        "infer",
        "round2 layouts",
        9,
        [
            "inference3.py second/pair second/trees second/plus --tag second",
            "devdata3.py",
            "devpolicy3.py",
        ],
    ),
    (
        "control",
        "infer",
        9,
        [
            "diversity3.py fixed second/pair second/trees second/plus bag/binary_gist",
            "union3.py second/trees",
            "union3.py second/pair",
            "union3.py second/plus",
            "supported3.py",
        ],
    ),
    ("short_aux", "round2 gate", 9, ["budget3.py"]),
    (
        "projection",
        "shift_tree shift_net infer",
        10,
        ["jitter3.py --eval", "jitter_net3.py --eval", "convergence3.py"],
    ),
    ("seed", "projection repeat check", 9, ["seed_report3.py", "reference_repeat3.py --eval"]),
    ("release", "gate projection", 9, ["package3.py", "deploy_only3.py --jobs 9"]),
    (
        "release_both",
        "release",
        9,
        [
            "deliver3.py --jobs 9",
            "stage3.py first",
            "deploy_only3.py --trees-only --jobs 9",
            "deliver3.py --jobs 9",
        ],
    ),
    ("evidence", "release_both seed", 9, ["evidence3.py", "brief_eval3.py", "stability3.py"]),
    ("verify", "release_both", 10, ["verify_inputs3.py"]),
    (
        "sweep",
        "inputs",
        9,
        [
            "nets3.py mlp_brief_mix tcn_brief_mix deep_brief_mix bigru_brief_mix set_brief_near set_brief_lamb set_brief_list set_lean_mix bilstm_tiny_mix set_full_mix mlp_brief_pair mlp_brief_smooth --family sweep"
        ],
    ),
    ("nested", "inputs", 15, ["nested3.py"]),
    ("controlled", "forest extra_net", 9, ["controlled3.py"]),
    ("exposure", "layouts", 9, ["exposure3.py", "propensity3.py"]),
    ("exposure_eval", "seed exposure", 9, ["propensity_eval3.py"]),
    ("blind", "first forest", 2, ["blind3.py"]),
    ("viewer", "blind release_both", 1, ["viewer3.py"]),
    ("contrast", "raw", 18, ["contrast3.py --threads 2 --jobs 9"]),
    ("contrast_rank", "contrast round2", 9, ["contrast_rank3.py"]),
    (
        "consensus",
        "exposure_eval release_both",
        10,
        ["consensus3.py", "deploy_consensus3.py --jobs 9 --package --verify"],
    ),
    ("interface", "consensus", 10, ["interface3.py", "timegrid3.py"]),
    ("ref_replay", "seed", 9, ["ref_replay3.py"]),
    ("diagnosis", "consensus evidence sweep", 9, ["analysis3.py", "scorecards3.py", "miss3.py"]),
    ("meta", "exposure", 16, ["stack_base3.py --jobs 16", "stack_meta3.py"]),
    ("meta_stress", "exposure", 26, ["stack_repeat3.py"]),
    ("allocation", "meta consensus", 9, ["stack_eval3.py", "allocator3.py", "allocator_eval3.py"]),
    (
        "cross_allocation",
        "meta_stress allocation",
        9,
        ["cross_allocator3.py", "deploy_allocation3.py --package --verify"],
    ),
]
LOG = ROOT / "logs"


def launch(rec):
    name, deps, slots, cmds = rec
    LOG.mkdir(exist_ok=True)
    env = dict(
        os.environ,
        PYTHONHASHSEED="2026",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )
    st = time.monotonic()
    with (LOG / f"{name}.log").open("a", encoding="utf-8") as f:
        for arg in cmds:
            a = shlex.split(arg)
            cmd = [sys.executable, "-u", str(ROOT / a[0])] + a[1:]
            print("$", arg, file=f, flush=True)
            r = subprocess.run(cmd, env=env, cwd=PROJECT, stdout=f, stderr=subprocess.STDOUT)
            if r.returncode:
                return r.returncode
    dump(
        LOG / f"{name}.ok",
        dict(
            commands=cmds,
            elapsed=round(time.monotonic() - st, 3),
            scripts={a.split()[0]: sha(ROOT / a.split()[0]) for a in cmds},
        ),
        True,
    )
    return 0


def main(args):
    if args.list:
        for k, d, _, c in STAGES:
            print(k, "after", d, " ".join(c))
        return
    if args.slots < max(s[2] for s in STAGES):
        raise ValueError("This task graph currently needs at least 26 slots.")
    allowed = set(k for k, *_ in STAGES)
    done = set(args.complete) | {k for k in allowed if (LOG / (k + ".ok")).is_file()}
    assert done <= allowed
    # External warmup is valid only if its feature extraction was audited.
    if args.complete:
        assert read(ROOT / "verification/numeric.json")["all_exact"]
        for k in args.complete:
            if k in ("tree", "forest", "net", "layouts"):
                if k == "tree":
                    assert all(
                        dest0.is_file()
                        for dest0 in [ROOT / f"scores/first/binary_brief/{v}.npz" for v in VERS]
                    )
                if k == "net":
                    assert all(
                        (ROOT / f"scores/first/set_brief_mix/{v}.npz").is_file() for v in VERS
                    )
                if k == "forest":
                    assert all((ROOT / f"scores/bag/lambda_full/{v}.npz").is_file() for v in VERS)
                if k == "layouts":
                    assert read(ROOT / "verification/jitter_layouts.json")["plan"] == sha(
                        ROOT / "jitter_plan.json"
                    )
            dump(
                LOG / f"{k}.ok",
                dict(
                    completed_by_same_commands_in_warmup=True,
                    commands=next(r[3] for r in STAGES if r[0] == k),
                ),
                True,
            )
    pending = [s for s in STAGES if s[0] not in done]
    running = {}
    failure = set()
    cap = args.slots
    ts = time.monotonic()
    with ThreadPoolExecutor(7) as pool:
        while pending or running:
            for rec in pending.copy():
                k, d, w, c = rec
                if w > cap or not set(d.split()) <= done:
                    continue
                running[pool.submit(launch, rec)] = rec
                cap -= w
                pending.remove(rec)
                print("start", k, round(time.monotonic() - ts), flush=True)
            if not running:
                break
            completed = wait(running, return_when=FIRST_COMPLETED).done
            for task in completed:
                k, _, w, _ = running.pop(task)
                cap += w
                rc = task.result()
                if rc:
                    failure.add(k)
                    print("failed", k, rc, flush=True)
                else:
                    done.add(k)
                    print("done", k, round(time.monotonic() - ts), flush=True)
    if failure or pending:
        raise RuntimeError((failure, [r[0] for r in pending]))
    print("all complete", len(done), round(time.monotonic() - ts), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--complete", nargs="*", default=[])
    p.add_argument("--slots", type=int, default=50)
    p.add_argument("--list", action="store_true")
    main(p.parse_args())
