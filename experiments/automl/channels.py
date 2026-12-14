"""Additional same-chapter OCR recall audit for the distribution channels."""

from pathlib import Path
import json, sys, csv
from collections import Counter
import numpy as np

HERE = Path(__file__).resolve().parent
R = HERE.parent.parent
sys.path[:0] = [str(R / "keyframes_20261212"), str(R / "progressive_20261212")]
from base3 import VERS, UP, refs, read, readcsv, write_csv, split, CLASSES, ROOT
from information3 import screen_words, norm

keys = [a for a in readcsv(ROOT / "tables/evidence/audit_keys.csv") if a["method"] == "any_second"]
assert len(keys) == 672
data = []
all_pics = 0
total_ch = 0
proof = 0
for v in VERS:
    refs_v = refs(v)
    sub, screen = read(UP / f"timeline/isolated/{v}.json")
    episode_text = "".join(norm(s) for j, s in enumerate(sub) if j == 0 or s != sub[j - 1])
    pages = read(R / f"shore_v2_20261212/first/{v}/digest.json")["chapters"]
    raw, typed, imp = screen_words(v, split(v)[0])
    pics = {t for q in pages for t in q["frames"]}
    evidence = {tag["t"] for q in pages for tag in q["facts"]}
    proof += sum(len(q["facts"]) for q in pages)
    bundles = pics | evidence
    total_ch += len(pages)
    all_pics += len(bundles)
    for record in keys:
        if record["episode"] != v:
            continue
        i = int(record["j"])
        u = refs_v[i]
        a, b = u["start"], u["end"]
        assert a == int(record["start"])
        w = record["word"]
        k = CLASSES.index(record["category"])

        def channel(q):
            return int(any(w in line for line in q[a:b]))

        caption = channel(sub)
        noncap = channel(screen)

        def collapsed(lines):
            out = []
            prev = ""
            for line in lines:
                s = norm(line)
                if s and s != prev:
                    out.append(s)
                prev = s
            return "".join(out)

        join_sub = int(w in collapsed(sub[a:b]))
        wide = int(w in collapsed(sub[max(0, a - 10) : b + 10]))
        anywhere = int(w in episode_text)
        hit = [t for t in range(a, b) if (w, k) in typed[t]]
        assert bool(hit) == bool(int(record["found_typed"]))
        name_hit = any(a <= z["t"] < b and w in norm(z["text"]) for q in pages for z in q["facts"])
        data.append(
            dict(
                v=v,
                j=i,
                a=a,
                b=b,
                word=w,
                category=record["category"],
                caption=caption,
                noncap=noncap,
                join_sub=join_sub,
                join_extra=int(noncap and not join_sub),
                wide_extra=int(noncap and not wide),
                only_screen=int(noncap and not anywhere),
                extra=int(noncap and not caption),
                either=int(noncap or caption),
                typed=int(bool(hit)),
                ranked=int(bool(pics.intersection(hit))),
                archive=int(bool(bundles.intersection(hit))),
                name=int(name_hit),
                pict_extra=int(not pics.intersection(hit) and bool(bundles.intersection(hit))),
            )
        )
assert all_pics == 1196 and proof == 616 and len(data) == 672 and total_ch == 507


def score(a):
    return dict(
        n=len(a),
        **{
            k: sum(r[k] for r in a)
            for k in [
                "caption",
                "noncap",
                "extra",
                "either",
                "typed",
                "ranked",
                "archive",
                "name",
                "pict_extra",
                "join_sub",
                "join_extra",
                "wide_extra",
                "only_screen",
            ]
        },
    )


s = dict(
    overall=score(data),
    longer=score([r for r in data if len(r["word"]) >= 4]),
    recent=score([r for r in data if r["v"] not in ("3.0", "3.1")]),
    episode={v: score([r for r in data if r["v"] == v]) for v in VERS},
    by_class={c: score([r for r in data if r["category"] == c]) for c in CLASSES},
    n_images=all_pics,
    n_evidence=proof,
)
write_csv(HERE / "channel_audit.csv", data)
(HERE / "channel_audit.json").write_text(json.dumps(s, ensure_ascii=False, indent=1))
print(s["overall"], s["longer"], s["recent"])
print(
    [
        (k, s["by_class"][k]["n"], s["by_class"][k]["caption"], s["by_class"][k]["extra"])
        for k in CLASSES
    ]
)
print([(v, s["episode"][v]["extra"], s["episode"][v]["pict_extra"]) for v in VERS])
