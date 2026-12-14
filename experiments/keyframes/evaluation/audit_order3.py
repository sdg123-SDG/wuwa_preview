"""Audit the published reordered prefix directly against the historical hand-label snapshot."""

from check_published3 import *
from statistics import mean


def main():
    d = ROOT / "ordered"
    hand = candidates()
    s = readcsv(ROOT / "audit/status.csv")
    all_rows = []
    changes = []
    metrics = []
    sizes = []
    pair_count = 0
    dup = 0
    for v in VERS:
        tr, val = split(v)
        base = d / f"v{v}"
        m = read(base / "manifest.json")
        assert tuple(m["train"]) == tr and m["validation"] == val and m["episode"] == v
        assert m["hash_json"] == sha(base / "chapters.json") and m["hash_csv"] == sha(
            base / "images.csv"
        )
        weights = d / "weights" / v
        cfg = read(weights / "index.json")
        byte = 0
        for tag, meta in cfg["models"].items():
            for file, digest in meta["files"].items():
                fn = weights / tag / file
                assert sha(fn) == digest
                byte += fn.stat().st_size
        assert byte == m["extra_bytes"] == cfg["extra_bytes"]
        sizes.append(byte)
        q = read(base / "chapters.json")
        a = read(ROOT / f"enhanced/v{v}/chapters.json")
        full = read(base / "full_order.json")
        lite = read(base / "light_order.json")["brief"]
        meta = readcsv(base / "images.csv")
        picture = iter(meta)
        whole = read(UP / f"deliver/v{v}/chapters.json")
        reference = [r for r in s if r["episode"] == v]
        starts = [int(r["start"]) for r in reference]
        aligned = window(reference, whole)
        reverse = {i: st for st, i in aligned.items()}
        humans = {t for (vv, _), labels in hand.items() if vv == v for t in labels}
        classes = eligible(v, reference)
        picks = set()
        seen = set()
        pHash = phraw(v)
        for j, (c, src, base0, other) in enumerate(zip(q, whole, a, full, strict=True)):
            assert all(
                c[k] == src[k] for k in ("index", "topic", "start", "end_exclusive", "topic_id")
            )
            assert set(c["seconds"]) == set(base0["seconds"]) == set(lite[j])
            assert (
                c["backup_seconds"] == base0["backup_seconds"]
                and c["review_no_picture"] == base0["review_no_picture"]
            )
            assert set(other) == set(c["seconds"] + c["backup_seconds"])
            assert [x["second"] for x in c["images"]] == c["seconds"] + c["backup_seconds"]
            for k, im in enumerate(c["images"]):
                t = im["second"]
                line = next(picture)
                assert int(line["chapter"]) == j + 1 and im["rank"] == k + 1
                assert all(
                    line[w] == str(im[w])
                    for w in (
                        "rank",
                        "selected",
                        "second",
                        "frame",
                        "file",
                        "preview_word",
                        "preview_type",
                    )
                )
                assert int(line["second"]) == t and c["start"] <= t < c["end_exclusive"]
                assert (
                    im["file"] == f"data/frames/{v}/t_{t:06d}.jpg"
                    and (PROJECT / im["file"]).is_file()
                )
                dist = [
                    (int(pHash[t], 16) ^ int(pHash[z["second"]], 16)).bit_count()
                    for z in c["images"][:k]
                ]
                assert im["min_hash_distance"] == min(dist, default=None) and im[
                    "similar_to_earlier"
                ] == any(u < 12 for u in dist)
                if im["selected"]:
                    assert k < c["count"] and t not in picks
                    picks.add(t)
                    pair_count += len(dist)
                    dup += sum(u < 12 for u in dist)
                    for word in im["screen_information"]:
                        seen.add(
                            (
                                starts[bisect_right(starts, t) - 1],
                                word["category"],
                                norm(word["text"]),
                            )
                        )
            if c["seconds"][0] != base0["seconds"][0]:
                g = hand.get((v, reverse.get(j)), {})
                changes.append(
                    dict(
                        v=v,
                        chapter=j + 1,
                        start=c["start"],
                        topic=c["topic"],
                        before=base0["seconds"][0],
                        after=c["seconds"][0],
                        evaluated=int(bool(g)),
                        before_hit=int(base0["seconds"][0] in g),
                        after_hit=int(c["seconds"][0] in g),
                    )
                )
        assert next(picture, None) == None
        all_rows.extend(meta)
        for mode, p in (
            ("brief", [c["seconds"] for c in q]),
            ("expanded", [c["seconds"] + c["backup_seconds"] for c in q]),
            ("full", full),
            ("light", lite),
        ):
            hit = [
                compute(human, p[aligned[st]] if st in aligned else [])
                for (vv, st), human in hand.items()
                if vv == v
            ]
            seconds = {t for row in p for t in row}
            metrics.append(
                dict(
                    v=v,
                    mode=mode,
                    selected=len(seconds),
                    found=len(seconds & humans),
                    typed=len(classes & seen) if mode in ("brief", "light") else None,
                    **{k: meanvalue(hit, k) for k in ("n3", "hit", "p1", "r3")},
                )
            )
    assert (
        len(changes) == 38 and len(all_rows) == 1521 and readcsv(d / "all_frames.csv") == all_rows
    )
    assert [r for r in all_rows if r["selected"] == "True"] == readcsv(d / "brief.csv")
    assert (dup, pair_count) == (20, 690)
    scores = read(ROOT / "tables/shortlist/results.json")["results"]
    summary = {}
    for mode in ("brief", "expanded", "full", "light"):
        rows = [r for r in metrics if r["mode"] == mode]
        report = {k: meanvalue(rows, k) for k in ("n3", "p1", "hit", "r3")}
        report.update(
            selected=sum(r["selected"] for r in rows), found=sum(r["found"] for r in rows)
        )
        if mode in ("brief", "light"):
            report["typed"] = sum(r["typed"] for r in rows)
            assert report["typed"] == 281
        assert report["found"] == (363 if mode in ("brief", "light") else 401)
        if mode != "expanded":
            target = next(
                z
                for z in scores
                if z["scope"] == "loeo"
                and z["tag"] == ("original" if mode == "light" else "mean")
                and z["arm"] == "order"
                and z["budget_name"] == ("full" if mode == "full" else "brief")
            )
            for k in ("n3", "p1", "hit", "r3"):
                assert abs(report[k] - target[k]) < 1.0e-10
        summary[mode] = report
        print(
            mode,
            report["selected"],
            report["found"],
            round(report["n3"], 4),
            round(report["p1"], 4),
        )
    count = dict(
        changed=len(changes),
        eligible=sum(r["evaluated"] for r in changes),
        gained=sum(r["after_hit"] > r["before_hit"] for r in changes),
        lost=sum(r["after_hit"] < r["before_hit"] for r in changes),
    )
    assert read(T / "viewer_ordered.json")["sha256"] == sha(d / "index.html")
    print(count)
    write_csv(T / "order_changes.csv", changes)
    write_csv(T / "order_metrics.csv", metrics)
    dump(
        T / "order_audit.json",
        dict(summary=summary, counts=count, verified=True, extra_mb=mean(sizes) * 1.0e-6),
        True,
    )


if __name__ == "__main__":
    main()
