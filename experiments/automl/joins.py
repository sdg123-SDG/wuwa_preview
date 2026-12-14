"""Audit the OCR -> segmentation -> selection -> digest join without changing inputs."""

from pathlib import Path
import gzip, json, re, unicodedata, sys, collections, csv

root = Path(__file__).resolve().parents[2]
out = Path(__file__).resolve().parent


def read(f):
    return json.loads(f.read_text())


def bare(s):
    return re.sub("[^0-9a-z一-鿿]", "", unicodedata.normalize("NFKC", s).lower())


def date_key(text):
    s = unicodedata.normalize("NFKC", text).replace(" ", "")
    m = re.fullmatch(r"有效期至(\d{2,4})[年/-](\d{1,2})[月/-](\d{1,2})日?(\d{2}):(\d{2})", s)
    if not m:
        return None
    from datetime import datetime

    y, mo, d, h, mi = map(int, m.groups())
    return datetime(2000 + y if y < 100 else y, mo, d, h, mi)


def nums(data):
    return dict(
        n=len(data),
        **{
            k: sum(row[k] for row in data)
            for k in [
                "inside",
                "typed",
                "indexed",
                "whole",
                "date1",
                "date2",
                "traced",
                "in_block",
                "in_any",
                "in_span",
                "chapter_picture",
            ]
        },
    )


rows = []
chaps = 0
nphotos = 0
for v in (f"3.{i}" for i in range(9)):
    d = root / f"progressive_20261212/deliver/v{v}"
    units = read(d / "chapters.json")
    ranked = read(root / f"keyframes_20261212/ordered/v{v}/chapters.json")
    views = read(root / f"shore_v2_20261212/first/{v}/digest.json")["chapters"]
    assert len(units) == len(ranked) == len(views)
    chaps += len(units)
    with gzip.open(d / "blocks.jsonl.gz", "rt") as handle:
        blocks = {}
        for line in handle:
            rec = json.loads(line)
            assert rec["episode"] == v
            blocks[rec["second"]] = {
                u["index"]: (u["text"], bare(u["text"]), u["category"]) for u in rec["blocks"]
            }
    for p, q, z in zip(units, ranked, views):
        assert (
            (p["index"], p["start"], p["end_exclusive"], p["topic"])
            == (q["index"], q["start"], q["end_exclusive"], q["topic"])
            == (z["id"], z["start"], z["end"], z["topic"])
        )
        assert q["seconds"] == z["frames"]
        assert len(z["frames"]) == len(set(z["frames"])) and 1 <= len(z["frames"]) <= 3
        assert all(z["start"] <= t < z["end"] for t in z["frames"])
        nphotos += len(z["frames"])
        for f in z["facts"]:
            label = f.get("name", f["text"])
            name = bare(label)
            t = f["t"]
            i = f.get("block")
            hit = blocks[t].get(i, ("", "", ""))
            l, r = f.get("span", [t, t])
            date1 = date2 = False
            if f["type"] == "日期":
                goal = date_key(f["text"])
                assert goal
                date1 = date_key(hit[0]) == goal
                date2 = not date1 and any(
                    date_key(hit[0] + r[0]) == goal
                    for r in blocks[t].values()
                    if re.fullmatch(r"\d{2}[:：]\d{2}", r[0])
                )
            row = dict(
                date1=int(date1),
                date2=int(date2),
                traced=int(date1 or date2 or bool(name) and name in hit[1]),
                version=v,
                chapter=z["id"],
                second=t,
                block=i,
                name=label,
                display=f["text"],
                source=hit[0],
                kind=f["type"],
                ocr_class=hit[2],
                inside=int(z["start"] <= t < z["end"]),
                typed=int(f["type"] == hit[2]),
                indexed=int(i in blocks[t]),
                whole=int(bool(bare(f["text"])) and bare(f["text"]) in hit[1]),
                in_block=int(bool(name) and name in hit[1]),
                in_any=int(bool(name) and any(name in s[1] for s in blocks[t].values())),
                in_span=int(
                    bool(name)
                    and any(
                        name in s[1]
                        for j in range(max(l, z["start"]), min(z["end"], r + 1))
                        for s in blocks[j].values()
                    )
                ),
                chapter_picture=int(t in z["frames"]),
            )
            rows.append(row)
rep = dict(
    overall=nums(rows),
    by_version={
        v: nums([r for r in rows if r["version"] == v])
        for v in sorted(set(r["version"] for r in rows))
    },
    by_type={
        v: nums([r for r in rows if r["kind"] == v]) for v in sorted(set(r["kind"] for r in rows))
    },
    chapters=chaps,
    photos=nphotos,
)
(out / "joins.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2))
with (out / "joins.csv").open("w", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print(rep["overall"], chaps, nphotos)
print([(k, v["n"], v["indexed"], v["in_block"], v["in_span"]) for k, v in rep["by_type"].items()])
for r in [r for r in rows if not r["in_block"]][:8]:
    print(r["version"], r["second"], r["block"], r["name"], r["source"], r["kind"])
