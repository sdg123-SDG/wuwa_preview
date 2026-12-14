"""Strictly earlier data for the four ranking proxies in each window."""

from chron_train3 import *
import stack_base3 as sb

POLICY = read(ROOT / "chrono_second_plan.json")


def stage(tag):
    sb.STACK = WORK / "distribution" / tag
    sb.CAL_SEEDS = SEEDBANK[tag][:2]
    assert sb.GROUP == "original" and sb.STACK.parent == WORK / "distribution"
    return sb.STACK


def tasks():
    jobs = defaultdict(set)
    ledger = []
    for te in PLAN["targets"]:
        tr, val = windows(te)
        for held in tr:
            inner = tuple(s for s in tr if s != held)
            assert 2 <= len(inner) <= 6 and set(inner).isdisjoint({te, val, held})
            for variant in JIT["train"]:
                jobs[inner].add((held, variant))
            ledger.append(dict(test=te, train=inner, held=held, validation=val))
        jobs[tr]
        ledger.append(dict(test=te, train=tr, held=te, validation=val))
    return jobs, ledger


def execute(job):
    tag, tr, query = job
    stage(tag)
    sb.run((tr, query))
    meta = read(sb.basepath(tr) / "meta.json")
    assert tuple(meta["train"]) == tr and meta["seeds"] == SEEDBANK[tag][:2]
    assert all(sha(sb.basepath(tr) / f) == digest for f, digest in meta["hashes"].items())
    return [tag, fitname(tr), len(query)]


if __name__ == "__main__":
    groups, ledger = tasks()
    jobs = [(tag, tr, sorted(query)) for tag in POLICY["groups"] for tr, query in groups.items()]
    with ProcessPoolExecutor(14) as pool:
        done = list(pool.map(execute, jobs))
    dump(
        WORK / "distribution/registry.json",
        dict(plan=sha(ROOT / "chrono_second_plan.json"), ledger=ledger, done=done),
        True,
    )
