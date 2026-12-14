"""Independent audit using the snapshot fields, the actual gallery JSON/CSV, and arithmetic rather than ranking code."""

from base3 import *
from common import REF
from lexicon import norm
import math, itertools
from bisect import bisect_right
from statistics import mean

T = ROOT / "verification"


def cnt(row):
    return set(row)


def meanvalue(rows, key):
    return mean(r[key] for r in rows)


def candidates():
    z = np.load(SNAP / "level3_chapter_frame.npz")
    items = defaultdict(dict)
    for v, s, t, y, source in zip(
        *(z[k] for k in ("video", "chapter_start", "t", "importance", "label_source"))
    ):
        if not y:
            continue
        assert source == "human" and y in ("重要", "一般")
        items[str(v)[1:], int(s)][int(t)] = 3 if y == "重要" else 1
    assert len(items) == 420 and sum(map(len, items.values())) == 1094
    return items


def eligible(v, rows):
    starts = [int(r["start"]) for r in rows]
    keys = set()
    with np.load(REF) as z:
        series = zip(
            *(
                z[k]
                for k in (
                    "video",
                    "rep_t",
                    "human_label",
                    "label_source",
                    "screen_status",
                    "text_fixed",
                    "text",
                )
            )
        )
        for name, t, c, l, status, new, old in series:
            if (
                name != "v" + v
                or l not in ("accept", "edit")
                or status != "reviewed"
                or c in ("无信息", "版本名")
                or c not in CLASSES
            ):
                continue
            keys.add((starts[bisect_right(starts, t) - 1], str(c), norm(str(new or old))))
    return keys


def compute(gt, ts):
    value = lambda xs: sum(a / math.log2(i + 2) for i, a in enumerate(xs[:3]))
    scores = [gt.get(t, 0) for t in ts]
    measured = value(scores) / value(sorted(gt.values(), reverse=True))
    return dict(
        n3=measured,
        hit=int(any(scores)),
        r3=sum(y > 0 for y in scores) / len(gt),
        p1=int(bool(scores and scores[0])),
    )


def window(gold, auto):
    out = {}
    for r in gold:
        s, e = int(r["start"]), int(r["end"])
        # On the nine unmodified outputs there are no ambiguous qualifying assignments.
        ids = [
            j
            for j, q in enumerate(auto)
            if 2 * (min(e, q["end_exclusive"]) - max(s, q["start"]))
            >= max(e, q["end_exclusive"]) - min(s, q["start"])
        ]
        assert len(ids) < 2
        if ids:
            out[s] = ids[0]
    assert len(set(out.values())) == len(out)
    return out


def check():
    y = candidates()
    stats = []
    counts = []
    hashes = {}
    block = []
    folders = ("release", "consensus", "enhanced")
    for folder in folders:
        base = ROOT / folder
        files = readcsv(base / "all_frames.csv")
        compact = readcsv(base / "brief.csv")
        assert (
            [k for k in files if k["selected"] == "True"] == compact
            and len(files) == 1521
            and len(compact) == 1014
        )
        assert not any(
            r["preview_word"].startswith(("=", "+", "-", "@", "\t", "\r")) for r in files
        )
        for p in (
            base / "brief.csv",
            base / "all_frames.csv",
            base / "index.html",
            base / "manifest.json",
        ):
            hashes[str(p.relative_to(ROOT))] = sha(p)
    refrows = readcsv(ROOT / "audit/status.csv")
    for v in VERS:
        source = read(UP / f"deliver/v{v}/chapters.json")
        tr, val = split(v)
        ref = [r for r in refrows if r["episode"] == v]
        starts = [int(r["start"]) for r in ref]
        keys = eligible(v, ref)
        h0 = phraw(v)
        refpred = read(ROOT / f"verification/ref_replay/{v}.json")
        assert [k["start"] for k in refpred] == starts
        out = {}
        bysec = {}
        extraarea = Counter()
        for f in folders:
            base = ROOT / f"{f}/v{v}"
            d = read(base / "chapters.json")
            assert len(d) == len(source) and sum(r["count"] for r in d) == len(d) * 2
            man = read(base / "manifest.json")
            assert tuple(man["train"]) == tr and man.get("validation", man.get("valid")) == val
            assert (
                sha(base / "chapters.json") == man["json_hash"]
                and sha(base / "images.csv") == man["csv_hash"]
            )
            for r, src in zip(d, source, strict=True):
                assert all(
                    r[k] == src[k] for k in ("index", "start", "end_exclusive", "topic", "topic_id")
                )
                assert [a["second"] for a in r["images"]] == r["seconds"] + r["backup_seconds"]
                assert [a["second"] for a in r["images"] if a["selected"]] == r["seconds"]
                assert [a["rank"] for a in r["images"]] == [1, 2, 3]
                for pic in r["images"]:
                    t = pic["second"]
                    assert (
                        r["start"] <= t < r["end_exclusive"]
                        and pic["file"] == f"data/frames/{v}/t_{t:06d}.jpg"
                    )
                    assert (PROJECT / pic["file"]).is_file() and pic[
                        "frame"
                    ] == f"/frame/{v}/{t}.jpg"
                    if f == "enhanced":
                        bysec[t] = set(
                            (starts[bisect_right(starts, t) - 1], x["category"], norm(x["text"]))
                            for x in pic["screen_information"]
                        )
            assert readcsv(base / "images.csv") == [
                r for r in readcsv(ROOT / f"{f}/all_frames.csv") if r["episode"] == v
            ]
            for rec, a in zip(
                readcsv(base / "images.csv"), [a for r in d for a in r["images"]], strict=True
            ):
                for k in (
                    "second",
                    "selected",
                    "file",
                    "frame",
                    "preview_word",
                    "preview_type",
                    "rank",
                ):
                    assert rec[k] == str(a[k]), (v, k, rec[k], a[k])
            out[f] = d
        assert Counter(r["count"] for r in out["enhanced"]) == Counter(
            r["count"] for r in out["consensus"]
        )
        assert [[a["second"] for a in r["images"]] for r in out["enhanced"]] == [
            [a["second"] for a in r["images"]] for r in out["consensus"]
        ]
        auto = out["enhanced"]
        mapping = window(ref, auto)
        high = [(s, y[v, s]) for s in starts if (v, s) in y]
        truth = {t for s, g in high for t in g}
        rank = [r["times"] for r in refpred]
        rank_records = [compute(g, rank[starts.index(s)]) for s, g in high]
        ref_score = meanvalue(rank_records, "n3")
        triples = [[a["second"] for a in r["images"]] for r in auto]
        choices = dict(
            two=[t[:2] for t in triples],
            three=triples,
            brief=[r["seconds"] for r in out["consensus"]],
            enhanced=[r["seconds"] for r in auto],
        )
        for mode, ts in choices.items():
            rec = [compute(g, ts[mapping[s]] if s in mapping else []) for s, g in high]
            series = list(itertools.chain.from_iterable(ts))
            assert len(series) == len(set(series))
            pool = set().union(*(bysec[t] for t in series))
            dups = []
            pairs = 0
            similar = 0
            for picks in ts:
                if len(picks) <= 1:
                    continue
                a = [
                    (int(h0[k], 16) ^ int(h0[j], 16)).bit_count() < 12
                    for k, j in itertools.combinations(picks, 2)
                ]
                dups.append(sum(a) / len(a))
                pairs += len(a)
                similar += sum(a)
            acc = dict(
                v=v,
                mode=mode,
                reference=ref_score,
                full=meanvalue(rec, "n3"),
                hit=meanvalue(rec, "hit"),
                p1=meanvalue(rec, "p1"),
                r3=meanvalue(rec, "r3"),
                pictures=len(series),
                labels=len(truth),
                found=len(truth & set(series)),
                pairs=pairs,
                repeats=similar,
                duplicate=mean(dups),
                typed=len(keys & pool),
                available=len(keys),
                ranked=len(rec),
                matched=sum(s in mapping for s, g in high),
            )
            stats.append(acc)
            if mode == "enhanced":
                block.extend(
                    dict(v=v, start=i, category=c, text=x, found=int((i, c, x) in pool))
                    for i, c, x in sorted(keys)
                )
        notes = read(ROOT / f"enhanced/v{v}/manifest.json")["solver"]
        assert notes["gap"] < 1.0e-8
        for key in ("duplicates", "near", "warnings", "fraction"):
            assert notes["solution"][key] <= notes["baseline"][key]
        for key in ("terms", "confidence", "cards"):
            assert notes["solution"][key] >= notes["baseline"][key]
    published = read(ROOT / "tables/analysis/automatic.json")["summary"]
    published["enhanced"] = next(
        s
        for s in read(ROOT / "tables/allocation/report.json")["summary"]
        if s["method"] == "quality_text" and s["tag"] == "consensus"
    )
    gold = next(
        s
        for s in read(ROOT / "tables/analysis/reference.json")["summary"]
        if s["model"] == "average"
    )
    report = {}
    for m in ("two", "three", "brief", "enhanced"):
        rr = [r for r in stats if r["mode"] == m]
        assert len(rr) == 9
        s = {k: meanvalue(rr, k) for k in ("reference", "full", "p1", "r3", "hit", "duplicate")}
        s.update(
            {
                k: sum(r[k] for r in rr)
                for k in (
                    "pictures",
                    "labels",
                    "found",
                    "pairs",
                    "repeats",
                    "typed",
                    "available",
                    "ranked",
                    "matched",
                )
            }
        )
        check = published[m]
        mapkeys = dict(
            full="n3",
            pictures="proposed",
            labels="n_labels",
            found="recovered",
            ranked="rank_ref",
            matched="rank_match",
        )
        for k, a in s.items():
            if k == "reference":
                assert abs(a - gold["n3"]) < 1.0e-10
                continue
            if k == "available":
                assert a == 672
                continue
            assert abs(a - check[mapkeys.get(k, k)]) < 1.0e-10, (k, a, check[mapkeys.get(k, k)])
        report[m] = s
    print(
        "Independent recount",
        [(m, round(x["full"], 4), x["found"], x["typed"]) for m, x in report.items()],
    )
    write_csv(T / "audit_display.csv", stats)
    write_csv(T / "coverage_by_key.csv", block)
    dump(T / "published.json", dict(verified=True, source_sha256=hashes, results=report), True)


if __name__ == "__main__":
    check()
