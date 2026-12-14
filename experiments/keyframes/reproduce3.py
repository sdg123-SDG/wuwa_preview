"""Stage a completely fresh, server-only reproduction. Copy source and frozen settings, never fitted models or predictions."""

from base3 import *
import argparse, subprocess, shutil, re


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--slots", type=int, default=48)
    p.add_argument("--stage-only", action="store_true")
    a = p.parse_args()
    assert re.fullmatch(r"keyframes_recheck_[0-9a-z_]+", a.name)
    other = ROOT.parent / a.name
    other.mkdir(exist_ok=False)
    sources = sorted(
        set(ROOT.glob("*.py"))
        | set(ROOT.glob("*.json"))
        | {ROOT / "viewer.shell", ROOT / "protocol.md"}
    )
    for f in sources:
        shutil.copyfile(f, other / f.name)
    digest = {f.name: sha(f) for f in sources}
    assert all(sha(other / k) == v for k, v in digest.items())
    dump(other / "logs/staged.json", dict(path=other.name, source=ROOT.name, hashes=digest), True)
    print("staged", other, "using", len(digest), "source files", flush=True)
    if not a.stage_only:
        subprocess.run(
            [sys.executable, "-u", str(other / "run3.py"), "--slots", str(a.slots)],
            cwd=PROJECT,
            check=True,
        )


if __name__ == "__main__":
    main()
