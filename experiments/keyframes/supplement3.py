"""Run the time-order studies, extra audit and reports after the completely clean 45-step main graph. No public writes."""

from base3 import *
from run3 import launch, STAGES, LOG
import argparse

JOBS = [
    ("budget_curve", ["frontier3.py"]),
    ("review_pairs", ["pairs_view3.py"]),
    ("audit_saves", ["check_published3.py"]),
    ("rolling_rank", ["forward3.py", "forward_refit3.py"]),
    ("rolling_inputs", ["chron_roles3.py", "chron_inputs3.py", "chron_topics3.py"]),
    ("rolling_boundary", ["chron_net3.py"]),
    ("rolling_plain", ["chron_automatic3.py", "chron_check3.py", "chron_eval3.py"]),
    ("rolling_rankers", ["chron_train3.py", "chron_replay3.py", "chron_summary3.py"]),
    ("rolling_proxy", ["chron_proxy3.py"]),
    ("rolling_second", ["chron_meta3.py", "chron_allocate3.py", "chron_alloc_eval3.py"]),
    ("rolling_cases", ["chron_losses3.py"]),
    ("extra_profiles", ["shift_context3.py", "shift_context_eval3.py"]),
    (
        "presentation_order",
        [
            "shortlist3.py",
            "shortlist_eval3.py",
            "ordered3.py --package --verify",
            "audit_order3.py",
        ],
    ),
    ("summarize", ["finalize3.py"]),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--only", nargs="+", choices=[k for k, cmd in JOBS])
    args = parser.parse_args()
    if args.list:
        for k, cmd in JOBS:
            print(k, " / ".join(cmd))
        return
    if not args.only:
        assert all((LOG / (k + ".ok")).is_file() for k, *args0 in STAGES), "Run run3.py first"
    for k, cmd in JOBS:
        key = "supp_" + k
        if args.only and k not in args.only:
            continue
        if not args.only and (LOG / f"{key}.ok").exists():
            spec = read(LOG / f"{key}.ok")
            assert spec["commands"] == cmd and all(
                sha(ROOT / f) == digest for f, digest in spec["scripts"].items()
            ), "Use a new folder after editing sources"
            continue
        print("begin", k, flush=True)
        if launch((key, "", 1, cmd)) != 0:
            raise RuntimeError(str(LOG / f"{key}.log"))
        print("complete", k, flush=True)


if __name__ == "__main__":
    main()
