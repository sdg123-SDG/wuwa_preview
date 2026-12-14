"""Keep this ablation next to, but separate from, the two main block outputs."""

import strict_replay
from common import *
import gzip, csv
from block_score import delta, summary
from diagnostics import write_csv
from sklearn.metrics import f1_score
from screen import map_targets
from transfer import model_dir
from episode_score import compare

src = ROOT / "mentions/isolated"


def run():
    dest = src / "predictions"
    d = read(src / "scores.json")
    with np.load(src / "heldout.npz") as x:
        a = x["combined_context"]
        b = x["all"]
    g = gold()
    observed = g["src"] != "bulk"
    rows = []
    checks = []
    by_counts = []
    held = np.full(len(g["v"]), -1, dtype=int)
    for v in VERS:
        tr, val = split(v)
        dr = ROOT / f"deliver/v{v}"
        scores = dict(np.load(model_dir("isolated", "mentions") / v / (fitname(tr) + ".npz")))
        assert tuple(scores["train"]) == tr and v == str(scores["episode"])
        q = scores["links"]
        meta = read(dr / "manifest.json")
        assert q.shape == (meta["n_blocks"], 17)
        raw = dict(np.load(ROOT / "features/isolated" / (v + ".npz")))
        t = raw["t"]
        idx = np.arange(len(t)) - np.searchsorted(t, t)
        meta0 = dict(
            episode=v, train=tr, val=val, source_sha256=sha(dr / "blocks.jsonl.gz"), n=len(q)
        )
        by_counts.append(meta0)
        file = dest / f"v{v}.npz"
        save(file, second=t, index=idx, class_scores=q, category=q.argmax(1), class_names=CLASSES)
        z = dict(np.load(file))
        assert np.array_equal(q, z["class_scores"])
        assert np.allclose(q.sum(1), 1.0, atol=1.0e-6) and np.array_equal(
            z["category"], q.argmax(1)
        )
        for s in np.unique(g["t"][g["v"] == v]):
            ids = np.flatnonzero((g["v"] == v) & (g["t"] == s))
            js = np.flatnonzero(t == s)
            for i, j in map_targets(g, ids, raw["B"][js]).items():
                held[i] = int(z["category"][js[j]])
        ix = observed & (g["v"] == v)
        assert np.array_equal(held[ix], b[ix])
        truth = g["label"][ix]
        macro = f1_score(truth, b[ix], labels=np.unique(truth), average="macro", zero_division=0)
        assert abs(macro - d["all"]["folds"][v]["end"]) < 1e-10
        checks.append(
            dict(
                episode=v,
                n=len(truth),
                base=d["context"]["folds"][v]["end"],
                ensemble=d["combined_context"]["folds"][v]["end"],
                reference=macro,
            )
        )
    assert summary(g, held) == d["all"]
    with (ROOT / "diagnostics/block_errors.csv").open(encoding="utf-8-sig") as f:
        original = list(csv.DictReader(f))
    for x, i in zip(original, np.flatnonzero(observed), strict=True):
        assert x["id"] == g["ident"][i]
        if b[i] != a[i]:
            rows.append(dict(**x, reference_prediction=CLASSES[b[i]] if b[i] >= 0 else "未对齐"))
    write_csv(src / "disagreements.csv", rows)
    write_csv(src / "comparisons.csv", checks)
    result = dict(
        files=by_counts,
        total=sum(s["n"] for s in by_counts),
        against_ensemble=delta(g, a, b),
        against_small=delta(
            g, np.load(ROOT / "formats/isolated/heldout.npz")["norm_light_counts"], b
        ),
    )
    dump(dest / "manifest.json", result, True)
    print(result["total"], result["against_ensemble"]["end"])


if __name__ == "__main__":
    run()
