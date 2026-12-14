"""Consistency checks and a content manifest for the published research outputs."""

from common import *
import csv, gzip, platform, re, subprocess, importlib.metadata as packages
from collections import Counter
from urllib.parse import quote
import urllib.request
from review_pages import MAIN, AUX, CASES, INDEX, BLIND
from sklearn.metrics import f1_score


def version():
    import torch

    packages_used = (
        "numpy",
        "torch",
        "lightgbm",
        "scikit-learn",
        "scipy",
        "joblib",
        "rapidfuzz",
        "opencv-python-headless",
        "onnxruntime",
        "pillow",
        "threadpoolctl",
    )
    meta = dict(
        python=sys.version,
        platform=platform.system(),
        machine=platform.machine(),
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        packages={p: packages.version(p) for p in packages_used},
    )
    if "--check" in sys.argv:
        assert read(ROOT / "verification/environment.json") == meta
    else:
        dump(ROOT / "verification/environment.json", meta, True)


def verify_docs():
    pages = {MAIN, AUX, CASES, INDEX, BLIND}
    d = PROJECT / "docs"
    data = read(ROOT / "verification/http.json")
    assert set(data) == pages
    with urllib.request.urlopen("http://127.0.0.1:8791/docs", timeout=8) as h:
        index = h.read().decode()
    for page in pages:
        assert sha(ROOT / "reports" / page) == sha(d / page) == data[page]["digest"]
        assert page in index
        body = (d / page).read_text()
        with urllib.request.urlopen("http://127.0.0.1:8791/docs/" + quote(page), timeout=8) as h:
            html = h.read().decode()
        assert "�" not in html and body.splitlines()[0][2:] in html
        for target in re.findall(r"\]\(/docs/(.+?\.md)\)", body):
            assert (d / target).is_file() and ('href="/docs/' + target + '"') in html
        assert html.count('href="/frame/') == data[page]["frames"]
        for line in body.splitlines():
            if line.startswith("|"):
                assert line.endswith("|") and "nan" not in line and "inf" not in line
    return data


def classes_from_export():
    # Recompute the 17-class metrics from the actual compressed delivery, after conversion to strings and back.
    from screen import map_targets
    from block_score import summary

    g = gold()
    exp = g["src"] != "bulk"
    keys = {"category": "small", "ensemble_category": "ensemble"}
    pred = {k: np.full(len(exp), -1, int) for k in keys}
    answers = {}
    nrows = nblocks = 0
    for v in VERS:
        directory = ROOT / "deliver" / ("v" + v)
        meta = read(directory / "manifest.json")
        tr, val = split(v)
        assert tuple(meta["train"]) == tr and meta["valid"] == val and meta["test"] == v
        source = dict(np.load(ROOT / "features/isolated" / (v + ".npz")))
        n = meta["n_seconds"]
        assert len(source["t"]) == meta["n_blocks"]
        with gzip.open(directory / "blocks.jsonl.gz", "rt", encoding="utf-8") as f:
            head = 0
            review = set(g["t"][g["v"] == v].tolist())
            for t, line in enumerate(f):
                row = json.loads(line)
                assert t == row["second"] and v == row["episode"]
                b = row["blocks"]
                end = head + len(b)
                assert np.all(source["t"][head:end] == t)
                if t in review:
                    ids = np.flatnonzero((g["v"] == v) & (g["t"] == t))
                    if b:
                        xy = np.array([r["quad_px"] for r in b], float) / [1280, 720]
                        coords = np.hstack([xy.min(1), xy.max(1)])
                        assert np.allclose(coords, source["B"][head:end])
                        for i, j in map_targets(g, ids, coords).items():
                            for k in pred:
                                pred[k][i] = CLASSES.index(b[j][k])
                nblocks += len(b)
                head = end
                nrows += 1
            assert t == n - 1 and head == meta["n_blocks"]
    assert (nblocks, nrows) == (267617, 34315)
    for k, name in keys.items():
        metric = summary(g, pred[k])
        expected = read(ROOT / "diagnostics/blocks.json")["methods"][name]
        for key in ("n", "correct", "matched", "end", "conditional", "folds", "classes"):
            assert metric[key] == expected[key], (key, k)
        answers[name] = {k: metric[k] for k in ("n", "correct", "matched", "end", "conditional")}
    return answers


def finish():
    version()
    docs = verify_docs()
    role_metrics = classes_from_export()
    sources = read(ROOT / "survey.json")["sha256"]
    src = {p: sha(PROJECT / p) for p in sources}
    assert src == sources, "A source file changed"
    b = read(ROOT / "verification/replication_clean01.json")
    assert b["same_metrics"] and b["identical"]
    assert len(read(ROOT / "verification/slim_cpu.json")["details"]) == 54
    assert all(
        q["status"] == "pending" and not q["blocks"]
        for q in read(ROOT / "review/blank.json")["images"]
    )
    assert len(read(ROOT / "verification/pixels.json")) == 1404
    assert (
        len(read(ROOT / "verification/roles.json"))
        == len(read(ROOT / "transfer/isolated_mentions/check.json"))
        == 63
    )
    assert len(read(ROOT / "verification/trees_mentions.json")) == 27
    assert len(read(ROOT / "verification/mentions.json")) == 27
    for p in ROOT.glob("*.py"):
        compile(p.read_text(), str(p), "exec")
    files = []
    for pat in (
        "*.py",
        "*.md",
        "reports/*.md",
        "survey.json",
        "review/*",
        "deliver/**/*",
        "verification/*.json",
        "diagnostics/**/*.csv",
        "diagnostics/**/*.json",
        "order/isolated_*/**/scores.json",
        "compact/summary.json",
        "mentions/isolated/scores.json",
        "mentions/isolated/predictions/*",
        "mentions/isolated/*.csv",
        "slim/fixed/comparisons.json",
        "slim/portable/*/*/independent/chapters.json",
        "microcut/three/scores.json",
        "crop/isolated/scores.json",
        "coverage/isolated_counts/three/valid/valid/report.json",
        "replications/clean01/plan.json",
        "replications/clean01/comparison.json",
    ):
        files.extend([x for x in ROOT.glob(pat) if x.is_file() and x.name != "inventory.json"])
    checks = {q.relative_to(ROOT).as_posix(): sha(q) for q in sorted(set(files))}
    out = dict(
        compiled=len(list(ROOT.glob("*.py"))),
        sources_checked=len(src),
        pages=len(docs),
        links=sum(p["frames"] for p in docs.values()),
        role_metrics=role_metrics,
        sha256=checks,
    )
    if "--check" in sys.argv:
        assert out == read(ROOT / "verification/inventory.json")
    else:
        dump(ROOT / "verification/inventory.json", out, True)
    print({k: v for k, v in out.items() if k != "sha256"}, "artifacts", len(checks))


if __name__ == "__main__":
    finish()
