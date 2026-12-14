"""Build one or all supplied held-out episodes. No editing or overrides of release records."""

from choice import *
import argparse, sys

SOURCE_FILES = (
    "shared.py",
    "lines.py",
    "motion.py",
    "headings.py",
    "reread.py",
    "isolate.py",
    "gifts.py",
    "font_input.py",
    "font_vote_win.py",
    "review_input.py",
    "review_win.py",
    "gap_win.py",
    "gap_topology_win.py",
    "topology_win.py",
    "calibrate.py",
    "gaps.py",
    "stories.py",
    "cards.py",
    "choice.py",
    "generate.py",
)
MODELS = PROJ / "models" / "openocr_mobile"


def engine():
    files = {n: sha(HOME / n) for n in SOURCE_FILES}
    files.update(
        {
            "weights/" + n: sha(MODELS / n)
            for n in ("ppocr_keys_v1.txt", "openocr_rec_model.onnx", "openocr_det_model.onnx")
        }
    )
    return dict(files=files, sha256=hashlib.sha256(serial(files).encode()).hexdigest())


def inputs(v):
    shared = (
        "font_votes.json",
        "role_votes.json",
        "topology.json",
        "gap_votes.json",
        "gap_topology.json",
    )
    fs = [
        cache / (v + "_" + n)
        for n in ("lines.json", "gifts.json", "reread.json", "glyph.json", "vision.pkl")
    ] + [cache / name for name in shared]
    return {p.name: sha(p) for p in fs}


def verify(v, Q, B, M, V, tiles, hero, summary):
    corrected, logs = review(v)
    assert len(hero) == len(set(hero)) == 3 and set(hero) <= set(M)
    assert len({t["id"] for t in tiles}) == len(tiles) == 4
    assert len(set(hero + [z["second"] for z in tiles])) == 7
    assert all(
        z["second"] in Q[z["id"] - 1]["frames"] and z["title"] == Q[z["id"] - 1]["title"]
        for z in tiles
    )
    assert {i for q in Q for i in q["frames"]} == set(V) == set(M)
    assert {q["id"] for q in Q} == set(range(1, len(Q) + 1))
    for q in Q:
        for s in q["sentences"]:
            times = list(dict.fromkeys(t for t, j in s["source"]))
            assert times == sorted(times) and times[0] >= s["t"] and times[-1] <= s["end"]
            assert all(
                q["start"] <= t < q["end"] and any(b["index"] == j for b in B[t])
                for t, j in s["source"]
            )
            assert s["source"] == [k for t in times for k in corrected[t]["keys"]]
            assert bare("".join(corrected[t]["text"] for t in times)) == bare(s["text"]), (
                v,
                q["id"],
                times,
                s["text"],
            )
            assert s["text"].count("「") == s["text"].count("」")
        for f in q["facts"]:
            assert q["start"] <= f["t"] < q["end"]
            assert any(b["index"] == f["block"] for b in B[f["t"]])
    for z in summary:
        q = Q[z["chapter"] - 1]
        assert z["pic"] in q["frames"] and q["topic"] == z["topic"]
        assert z["sentences"] or z["facts"]
        for k in ("sentences", "facts"):
            assert all(any(c["topic"] == z["topic"] and part in c[k] for c in Q) for part in z[k])
        assert any(x in q[k] for k in ("sentences", "facts") for x in z[k])
    return {
        str(t): sha(imgpath(v, t)) for t in sorted(set(M) | {f["t"] for q in Q for f in q["facts"]})
    }


def produce(task):
    v, out = task
    dest = HOME / out / v
    Q, B, M, upstream = source(v)
    # Always rebuild release text. Do not load *_demo, *_text or previous digests.
    name, nlog = document(v, Q, B, M)
    V, F, hashes = load(cache / (v + "_vision.pkl"))
    assert hashes == upstream
    hero, tiles, rows, log = build(v, Q, V, F, M)
    picHashes = verify(v, Q, B, M, V, tiles, hero, rows)
    assert all(z["hash"] == picHashes[str(t)] for t, z in V.items())
    edition = dict(
        name=name,
        bv=src_url(v),
        hero=hero,
        highlights=tiles,
        crop={
            t: {k: V[t][k] for k in ("x", "y", "zoom", "top", "bottom")}
            for t in hero + [h["second"] for h in tiles]
        },
    )
    d = dict(version=v, duration=len(B), chapters=Q, summary=rows)
    artifact = hashlib.sha256(serial([d, edition]).encode()).hexdigest()
    audit = dict(
        version=v,
        engine=engine()["sha256"],
        inputs=upstream,
        features=inputs(v),
        header=nlog["header"],
        text=nlog["chapters"],
        subtitles=nlog["profile_check"],
        visual=V,
        pictures=picHashes,
        ranking=log,
        artifact=artifact,
    )
    if dest.exists() and out == "first":
        raise FileExistsError("Frozen first pass. Choose another run or use --out replay.")
    dest.mkdir(parents=True, exist_ok=True)
    for file, obj in [("digest", d), ("edition", edition), ("trace", audit)]:
        save(dest / (file + ".json"), obj)
    return (v, name, len(Q), len(M), len(rows), len(picHashes), artifact)


def run(out="trial", chosen=None, freeze=False):
    versions_run = chosen or versions
    assert all(v in versions and re.fullmatch(r"\d+\.\d+", v) for v in versions_run)
    key = HOME / "frozen.json"
    if freeze:
        if key.exists():
            assert read(key) == engine()
        else:
            save(key, engine())
    if out != "trial":
        assert engine() == read(key)
    results = parallel(produce, [(v, out) for v in versions_run], n=5)
    for x in results:
        print(*x, flush=True)
    if out != "trial":
        assert engine() == read(key)
    if out == "replay":
        for v in versions_run:
            for name in ("edition.json", "digest.json", "trace.json"):
                assert sha(HOME / "first" / v / name) == sha(HOME / out / v / name), (v, name)
        print("Byte-identical release and audit records for all", len(versions_run), "episodes.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("versions", nargs="*")
    ap.add_argument("--out", choices=["first", "trial", "replay"], default="trial")
    ap.add_argument("--freeze", action="store_true")
    args = ap.parse_args()
    run(args.out, args.versions, args.freeze)
