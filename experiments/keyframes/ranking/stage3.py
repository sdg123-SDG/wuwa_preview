"""Small pipeline entry points for warmup and checks."""

from base3 import *


def run():
    mode = sys.argv[1]
    if mode == "warmup":
        from devdata3 import layouts

        out = [layouts(v) for v in VERS]
        print("Validation views", sum(r["groups"] for r in out))
    if mode == "first":
        d = read(ROOT / "release/manifest.json")
        dump(ROOT / "verification/before_light.json", d, True)
        dump(
            ROOT / "verification/pre_guard.json",
            {
                v: dict(
                    rank=sha(ROOT / f"release/inferred/v{v}/selections.json"),
                    scores=sha(ROOT / f"release/inferred/v{v}/scores.npz"),
                )
                for v in VERS
            },
            True,
        )


if __name__ == "__main__":
    run()
