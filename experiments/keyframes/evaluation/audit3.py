"""Freeze only second IDs, reference status and judged relevance. Never use old feature matrices."""

from base3 import *
from kf_api import candidates
from scipy.optimize import linear_sum_assignment


def build(v, bounds, h, method):
    n = dur(v)
    assert len(h) == n and bounds[0][0] == 0 and bounds[-1][1] == n
    assert all(a[1] == b[0] for a, b in zip(bounds, bounds[1:]))
    rows = []
    for i, (s, e) in enumerate(bounds):
        assert 0 <= s < e <= n
        frames = candidates(s, e, n, h)
        t = [t for t, k in frames]
        assert (
            len(t) == len(set(t)) and t == sorted(t) and len(t) <= 36 and s <= min(t) <= max(t) < e
        )
        rows.append(dict(v=v, j=i, start=s, end=e, t=t, cut=[int(k == "切") for t, k in frames]))
    dump(ROOT / "layout" / method / (v + ".json"), rows)
    return rows


def main():
    f = SNAP / "level3_chapter_frame.npz"
    keys = "video t chapter_idx chapter_start chapter_end cand_src relevance importance label_source chapter_done chapter_no_visual".split()
    with np.load(f) as z:
        d = {k: z[k] for k in keys}
    assert len(d["t"]) == 9560 and set(d["label_source"]) == {"human", ""}
    assert (d["label_source"] == "human").sum() == 1094
    frozen = read(FROZEN / "chapter_predictions.json")
    selections = read(FROZEN / "mmr/selections_lambdarank.json")
    fingerprints = [
        f,
        FROZEN / "chapter_predictions.json",
        FROZEN / "mmr/selections_lambdarank.json",
        FROZEN / "mmr/outer_per_video.csv",
        PROJECT / "src/kf_api.py",
    ]
    allstates = Counter()
    summary = []
    questions = []
    freq = Counter()
    sources = []
    display = []
    for v in VERS:
        n = dur(v)
        h = phraw(v)
        assert list(h) == list(range(n)) and all(len(q) == 16 for q in h.values())
        save(
            ROOT / "hash" / (v + ".npz"),
            value=np.array([int(h[i], 16) for i in range(n)], dtype=np.uint64),
        )
        ann = KF / f"v{v}_关键帧标注.json"
        gt = read(ann)
        labels = gt["labels"]
        chap = gt["chapters"]
        base = DATA / "annotations/topics/edit" / f"v{v}_分段.json"
        segs = read(base)["segs"]
        assert all(s["ok"] for s in segs)
        ref = build(v, [(a["s"], a["e"]) for a in segs], h, "ref")
        file = UP / f"deliver/v{v}/chapters.json"
        auto = read(file)
        deploy = build(v, [(a["start"], a["end_exclusive"]) for a in auto], h, "auto")
        meta = read(file.with_name("manifest.json"))
        tr, val = split(v)
        assert tuple(meta["train"]) == tr and meta["valid"] == val and meta["test"] == v
        fingerprints.extend(
            [
                base,
                ann,
                DATA / "ocr" / (v + "_frames.json"),
                file,
                file.with_name("manifest.json"),
                file.with_name("seconds.npz"),
                UP / f"features/isolated/{v}.npz",
                UP / f"features/isolated/{v}.json",
                PREP / f"v{v}.npz",
            ]
        )
        vid = d["video"] == "v" + v
        assert np.array_equal(d["t"][vid], flat(ref))
        assert (
            sum(q["imp"] in ("一般", "重要") for q in labels.values())
            == (d["importance"][vid] != "").sum()
        )
        states = Counter()
        targets = []
        oldrank = {}
        actual = set(flat(deploy).tolist())
        for i, row in enumerate(ref):
            s = row["start"]
            e = row["end"]
            q = mt(v, s)
            ix = np.flatnonzero(vid & (d["chapter_start"] == s))
            assert np.array_equal(d["t"][ix], row["t"]) and (d["chapter_end"][ix] == e).all()
            assert np.array_equal(d["cand_src"][ix] == "切", row["cut"])
            st = chap[str(s)]
            done = bool(st.get("done"))
            no = bool(st.get("no_visual"))
            assert np.all(d["chapter_done"][ix] == done) and np.all(
                d["chapter_no_visual"][ix] == no
            )
            g = []
            for j, t in zip(ix, row["t"]):
                item = labels.get(str(t), {})
                assert d["importance"][j] == item.get("imp", "") and d["label_source"][
                    j
                ] == item.get("by", "")
                assert item.get("by", "human") == "human"
                g.append({"重要": 2, "一般": 1, "": 0}[item.get("imp", "")])
                if g[-1]:
                    freq[str(t - s)] += 1
                assert (DATA / f"frames/{v}/t_{t:06d}.jpg").is_file()
            pos = [t for t, u in zip(row["t"], g) if u > 0]
            status = "D" if not done else "X" if no and pos else "A" if no else "B" if pos else "C"
            if status in ("X", "C", "D"):
                questions.append(
                    dict(
                        episode=v,
                        start=s,
                        end=e,
                        status=status,
                        labels=len(pos),
                        topic=segs[i]["cat"],
                    )
                )
            states[status] += 1
            if pos:
                assert done and frozen[q]["t"] == row["t"] and frozen[q]["gains"] == g
                assert q in selections and len(selections[q]["sel"]["orig"]) == min(
                    3, len(row["t"])
                )
                oldrank[q] = dict(order=selections[q]["sel"], scores=frozen[q]["scores"])
                targets.extend(pos)
            display.append(
                dict(
                    episode=v,
                    start=s,
                    end=e,
                    status=status,
                    topic=segs[i]["cat"],
                    candidates=len(ix),
                    selected=len(pos),
                )
            )
            row = dict(row, g=g, status=status, topic=segs[i]["cat"])
            ref[i] = row
        dump(ROOT / "reference" / (v + ".json"), ref)
        dump(ROOT / "history" / (v + ".json"), oldrank)
        allstates.update(states)
        # Candidate generation is independent of the positive times. Evaluate possible recall after generation.
        picked = sum(len(r["t"]) for r in ref if max(r["g"]) > 0)
        summary.append(
            dict(
                v=v,
                seconds=n,
                chapters=len(ref),
                auto=len(deploy),
                candidates=int(vid.sum()),
                rank_n=picked,
                human=len(targets),
                positive=len(oldrank),
                **{k: states[k] for k in ("A", "B", "C", "D", "X")},
                auto_cands=len(actual),
                reachable=sum(t in actual for t in targets),
                within2=sum(int(min(abs(np.array(list(actual)) - t)) <= 2) for t in targets),
            )
        )
    assert sum(r["human"] for r in summary) == 1094
    assert sum(r["positive"] for r in summary) == len(frozen) == 420
    assert allstates == {"A": 64, "B": 419, "C": 9, "D": 4, "X": 1}, allstates
    totals = {k: sum(x[k] for x in summary) for k in summary[0] if k != "v"}
    dump(
        ROOT / "audit/survey.json",
        dict(
            episodes=summary,
            total=totals,
            gains=Counter(d["importance"].tolist()),
            relevance=Counter(d["relevance"].tolist()),
            source=Counter(d["label_source"].tolist()),
            sha256={str(p.relative_to(PROJECT)): sha(p) for p in fingerprints},
        ),
        True,
    )
    write_csv(ROOT / "audit/status.csv", display)
    write_csv(ROOT / "audit/unresolved.csv", questions)
    print(totals)


if __name__ == "__main__":
    main()
