"""Byte-level comparison for two completed independent runs. Do not compare elapsed times and installation paths."""

from base3 import *
from run3 import STAGES
import re


def check(other, extended=False):
    assert re.fullmatch(r"keyframes_recheck_[0-9a-z_]+", other)
    R = ROOT.parent / other
    keys = {k for k, *_ in STAGES}
    assert R != ROOT and all((R / "logs" / (k + ".ok")).is_file() for k in keys)
    staged = read(R / "logs/staged.json")["hashes"]
    diffs = {}
    for name, v in staged.items():
        if sha(R / name) != v:
            diffs[name] = [v, sha(R / name)]
    tags = ("release", "consensus", "enhanced")
    counts = {}
    changes = {}
    digests = {}

    def compare(key, files):
        counts[key] = 0
        for f in sorted(files):
            if not f.is_file():
                continue
            rel = str(f.relative_to(R))
            expected = ROOT / rel
            assert expected.is_file(), rel
            digest = sha(f)
            counts[key] += 1
            digests[rel] = digest
            if sha(expected) != digest:
                changes[rel] = sha(expected)
        assert counts[key], key

    for tag in (
        "pixels",
        "hash",
        "seconds",
        "signals",
        "reference",
        "audit",
        "layout",
        "features",
        "extra",
        "support",
        "pred",
        "allocation",
        "decisions",
        "review",
        "verification/seed",
        "verification/reference_seeds",
        "verification/ref_replay",
    ):
        compare(tag, (p for p in (R / tag).rglob("*") if "chron_" not in str(p)))
    compare("scores", (R / "scores").rglob("*.npz"))
    compare(
        "tables",
        (
            p
            for p in (R / "tables").rglob("*")
            if extended
            or p.relative_to(R / "tables").parts[0]
            not in ("forward", "quality_curve", "chronological", "chron_stress")
        ),
    )
    for tag in tags:
        files = [R / tag / q for q in ["index.html", "brief.csv", "all_frames.csv"]]
        files += [R / tag / ("v" + v) / q for v in VERS for q in ["images.csv", "chapters.json"]]
        compare(tag, files)
    assert counts["scores"] == len(list((ROOT / "scores").rglob("*.npz")))
    if extended:
        compare("pair_review", (R / "review_pairs").rglob("*"))
        compare("first_review", (R / "review_first").rglob("*"))
        compare("dashboard", [R / "dashboard/index.html", R / "verification/dashboard.json"])
        for tag in ("forward", "forward_refit"):
            compare(tag, (R / tag).glob("*/pred.npz"))
        compare(
            "chrono",
            (
                p
                for p in (R / "chrono").rglob("*")
                if p.suffix in (".npz", ".json") and p.name != "meta.json" and "log" not in p.name
            ),
        )
        for name in ("shortlist", "shift_context"):
            compare(name, (p for p in (R / name).rglob("*") if p.suffix in (".json", ".npz")))
        compare(
            "ordered",
            [R / "ordered" / q for q in ("index.html", "brief.csv", "all_frames.csv")]
            + [
                R / f"ordered/v{v}" / q
                for v in VERS
                for q in (
                    "images.csv",
                    "chapters.json",
                    "light_order.json",
                    "full_order.json",
                    "probability.npz",
                )
            ],
        )
        compare(
            "ordered_audit",
            [
                R / "verification" / k
                for k in (
                    "order_changes.csv",
                    "order_metrics.csv",
                    "order_audit.json",
                    "ordered.json",
                    "chronological.json",
                )
            ],
        )
        for path in [
            "tables/shortlist/results.json",
            "tables/chron_stress/allocation.json",
            "tables/shift_context/summary.json",
            "tables/chronological/report.json",
            "tables/forward/refit.json",
        ]:
            assert path in digests, path
        assert len([p for p in (R / "chrono/distribution").glob("*/first/*/meta.json")]) == 130
        for p in (R / "chrono/distribution").glob("*/first/*/meta.json"):
            stable = lambda d: {k: v for k, v in read(d).items() if k != "elapsed"}
            assert stable(p) == stable(ROOT / p.relative_to(R)), p
    unchanged_sources = read(ROOT / "audit/survey.json")["sha256"]
    assert all(sha(PROJECT / k) == a for k, a in unchanged_sources.items())
    name = "cold_extended" if extended else "cold_run"
    report = dict(
        source=other,
        stages=len(keys),
        initial_sources=len(staged),
        amendments=diffs,
        inputs=len(unchanged_sources),
        supplements=len(list((R / "logs").glob("supp_*.ok"))),
        nfiles=len(digests),
        groups=counts,
        mismatches=changes,
        passed=not changes,
    )
    dump(ROOT / f"verification/{name}_hashes.json", digests, True)
    dump(ROOT / f"verification/{name}.json", report, True)
    print(counts, len(digests), len(changes), list(changes)[:7], flush=True)
    assert not changes


if __name__ == "__main__":
    check(sys.argv[1], "--extended" in sys.argv)
