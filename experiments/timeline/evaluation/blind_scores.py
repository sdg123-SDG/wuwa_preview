"""Score a future independent, exhaustive review. Never infer truth from a machine prediction."""

from common import *
from collections import Counter
from scipy.optimize import linear_sum_assignment
from rapidfuzz.distance import Levenshtein
from screen import overlap
import argparse, unicodedata, gzip, csv

SRC = ROOT / "review/frame_sample.csv"
BLANK = ROOT / "review/blank.json"


def template():
    with SRC.open(encoding="utf-8-sig") as f:
        seeds = list(csv.DictReader(f))
    assert len(seeds) == 90
    entries = []
    for row in seeds:
        entries.append(
            dict(
                episode=row["episode"],
                second=int(row["second"]),
                frame=row["frame"],
                sha256=row["sha256"],
                status="pending",
                blocks=[],
            )
        )
    return dict(version=1, permitted_labels=CLASSES, images=entries)


def normalized(s):
    return "".join(unicodedata.normalize("NFKC", s).split())


def box(q):
    a = np.asarray(q, dtype="f8")
    if a.shape == (4, 2):
        a = np.concatenate((a.min(0), a.max(0)))
    if a.shape != (4,) or not (0 <= a[0] < a[2] <= 1280 and 0 <= a[1] < a[3] <= 720):
        raise ValueError("box coordinates must lie in 1280 by 720")
    return a


def validate(data):
    form = template()
    if data["version"] != 1 or len(data["images"]) != len(form["images"]):
        raise ValueError("Incorrect sample list")
    pending = 0
    for a, b in zip(data["images"], form["images"], strict=True):
        for key in ("frame", "episode", "second", "sha256"):
            if a[key] != b[key]:
                raise ValueError((key, b["frame"]))
        if sha(PROJECT / b["frame"]) != b["sha256"]:
            raise ValueError("Source image changed")
        if a["status"] != "reviewed":
            pending += 1
            continue
        if not isinstance(a["blocks"], list):
            raise TypeError("blocks must be an array")
        for r in a["blocks"]:
            box(r["box"])
            if type(r["readable"]) is not bool:
                raise TypeError("readable must be boolean")
            if r["readable"]:
                if (
                    not isinstance(r["text"], str)
                    or not normalized(r["text"])
                    or r["category"] not in CLASSES
                ):
                    raise ValueError(
                        "Readable text requires both a transcription and a valid class"
                    )
    if pending:
        raise ValueError(f"仍有 {pending} 张未完成逐框复核，未计分。")
    return data


def match(refs, pred):
    x = np.asarray([box(a["box"]) for a in refs], float).reshape(-1, 4)
    y = np.asarray([box(p["quad_px"]) for p in pred], float).reshape(-1, 4)
    iou = overlap(x, y)[0]
    a, b = linear_sum_assignment(np.where(iou >= 0.5, 1 - iou, 1.0e6))
    return {int(i): int(j) for i, j in zip(a, b) if iou[i, j] >= 0.5}


def evaluate_frame(items, pred, key):
    refs = [r for r in items if r["readable"]]
    ignore = [r for r in items if not r["readable"]]
    hit = match(refs, pred)
    unmatched = set(range(len(pred))) - set(hit.values())
    # A prediction whose area is at least half inside an illegible region only counts as ignored if unmatched.
    skip = set()
    for j in unmatched:
        b = box(pred[j]["quad_px"])
        for q in ignore:
            c = box(q["box"])
            area = np.maximum(np.minimum(c[2:], b[2:]) - np.maximum(c[:2], b[:2]), 0.0).prod()
            if area >= 0.5 * (b[2:] - b[:2]).prod():
                skip.add(j)
    count = Counter(
        frames=1, truth=len(refs), pred=len(pred) - len(skip), hit=len(hit), ignored=len(skip)
    )
    for i, r in enumerate(refs):
        text = normalized(r["text"])
        count["chars"] += len(text)
        if i not in hit:
            count["edit_all"] += len(text)
            continue
        p = pred[hit[i]]
        s = normalized(p["text"])
        d = Levenshtein.distance(text, s)
        count["exact"] += int(d == 0)
        count["class"] += int(p[key] == r["category"])
        count["both"] += int(d == 0 and p[key] == r["category"])
        count["edit_matched"] += d
        count["edit_all"] += d
        count["chars_matched"] += len(text)
    for j in unmatched - skip:
        count["edit_all"] += len(normalized(pred[j]["text"]))
    return count


def metrics(c):
    def rate(x, d):
        return x / d if d else None

    z = dict(counts=dict(c))
    for q in ("hit", "exact", "class", "both"):
        z[q] = dict(
            precision=rate(c[q], c["pred"]),
            recall=rate(c[q], c["truth"]),
            f1=rate(2 * c[q], c["pred"] + c["truth"]),
        )
    z["matched_character_error"] = rate(c["edit_matched"], c["chars_matched"])
    z["blockwise_error_with_misses_and_extras"] = rate(c["edit_all"], c["chars"])
    return z


def score(data):
    data = validate(data)
    out = {}
    for k in ("category", "ensemble_category"):
        totals = Counter()
        by = {}
        for v in VERS:
            r = {a["second"]: a for a in data["images"] if a["episode"] == v}
            cnt = Counter()
            with gzip.open(ROOT / f"deliver/v{v}/blocks.jsonl.gz", "rt", encoding="utf-8") as f:
                for t, line in enumerate(f):
                    if t not in r:
                        continue
                    a = json.loads(line)
                    assert a["episode"] == v and t == a["second"]
                    cnt.update(evaluate_frame(r[t]["blocks"], a["blocks"], k))
            assert cnt["frames"] == 10
            totals.update(cnt)
            by[v] = metrics(cnt)
        out[k] = dict(pooled=metrics(totals), folds=by)
    return out


def self_test():
    # Synthetic unit tests only. These do not create or label any video sample.
    assert not match([], [])
    a = [
        dict(readable=True, text="Ａ B", category=CLASSES[0], box=[12, 10, 112, 60]),
        dict(readable=False, box=[20, 80, 90, 110]),
    ]
    b = [
        dict(text="AB", category=CLASSES[0], quad_px=[[12, 10], [112, 10], [112, 60], [12, 60]]),
        dict(text="?", category=CLASSES[1], quad_px=[20, 80, 90, 110]),
        dict(text="Y", category=CLASSES[1], quad_px=[30, 400, 60, 420]),
    ]
    c = evaluate_frame(a, b, "category")
    m = metrics(c)
    assert c["hit"] == c["class"] == c["ignored"] == c["exact"] == c["both"] == 1
    assert c["pred"] == 2 and m["both"]["precision"] == 0.5 and m["both"]["recall"] == 1.0
    assert (
        m["matched_character_error"] == 0.0 and m["blockwise_error_with_misses_and_extras"] == 0.5
    )
    assert evaluate_frame(a, [], "category")["edit_all"] == 2
    assert evaluate_frame([], b, "category")["pred"] == 3
    assert evaluate_frame(a, b + b, "category")["hit"] == 1
    assert evaluate_frame(a, [dict(b[0], text="AC")], "category")["both"] == 0
    try:
        validate(template())
    except ValueError as ex:
        assert "未计分" in str(ex)
    else:
        raise AssertionError("Pending review must never be scored")
    print("Tests OK. No human truth was supplied or inferred.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--template", action="store_true")
    g.add_argument("--self-test", action="store_true")
    g.add_argument("--file", type=Path)
    a = ap.parse_args()
    if a.template:
        form = template()
        if BLANK.exists():
            if read(BLANK) != form:
                raise RuntimeError("Template already changed. Preserved.")
        else:
            with BLANK.open("x", encoding="utf-8") as f:
                json.dump(form, f, ensure_ascii=False, indent=2)
        print("Blank only", BLANK)
    elif a.self_test:
        self_test()
    else:
        try:
            result = score(read(a.file))
        except (ValueError, KeyError, TypeError) as e:
            ap.error(str(e))
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
