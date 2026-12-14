"""Cross-fitted whole-video reference features, independent of the main delivered predictor."""

from mentions import *
from transfer import model_dir, load_video, compute_profiles, verify
from timebase import nov
from functools import lru_cache
import joblib
from scipy.special import softmax

FAMILY = "mentions"
DEST = model_dir(MODE, FAMILY)


def numeric(h, s):
    return dict(stat=s, panel=np.column_stack([h[:, :70], h[:, 210:]]), speak=h[:, 70:210])


def transform(B, d, h, s, doc):
    base = matrix(normalized(d, B["basis"]), "context")
    z = {}
    for key, x in numeric(h, s).items():
        mu, sd = B["stat"][key]
        z[key] = sparse.csr_matrix(normalize(np.clip((x - mu) / sd, -3.0, 3.0)), dtype="f8")
    u = [a.transform(doc[:, i]) for i, a in enumerate(B["vec"])]
    z["quote"] = normalize(sparse.hstack(u[:2], format="csr"))
    for k, y in zip(("around", "near", "left", "right"), u[2:]):
        z[k] = y
    return sparse.hstack([base] + [z[k] * r for k, r in CHOICES["all"].items()], format="csr")


@lru_cache(maxsize=1)
def prepared():
    d = aligned(MODE)
    h, s, docs = features(d)
    return d, h, s, docs


def train(allowed):
    d, h, s, doc = prepared()
    a = np.flatnonzero(np.isin(d["v"], allowed) & (d["src"] != "bulk"))
    basis = Basis(d, a)
    basis.scale.pop("img")
    stats = {k: (x[a].mean(0), x[a].std(0).clip(0.008)) for k, x in numeric(h, s).items()}
    vec = [
        TfidfVectorizer(
            analyzer="char",
            ngram_range=(1, 3),
            lowercase=False,
            min_df=2,
            max_features=2600,
            sublinear_tf=True,
        ).fit(doc[a, j])
        for j in range(6)
    ]
    B = dict(basis=basis, stat=stats, vec=vec, train=allowed)
    X = transform(B, d, h, s, doc)
    model = LinearSVC(C=0.65, max_iter=4500, dual=True, random_state=SEED)
    model.fit(X[a], d["y"][a], sample_weight=weights(d, a, 0.5, 0.0))
    B["model"] = model
    return B


def predict(B, v):
    d = dict(np.load(ROOT / "features" / MODE / (v + ".npz")))
    d["words"] = np.asarray(read(ROOT / "features" / MODE / (v + ".json")))
    f = OUT / "reference" / (v + ".npz")
    a = dict(np.load(f))
    r = read(f.with_suffix(".json"))
    ptr = a["ptr"]
    assert np.array_equal(a["t"], d["t"])
    rows = np.column_stack(
        [np.asarray(r["raw"], object)[ptr]]
        + [np.asarray(r[k], object) for k in ("near", "left", "right")]
    )
    out = []
    for j in range(0, len(ptr), 2048):
        sl = slice(j, j + 2048)
        u = {k: d[k][sl] for k in ("words", "local", "near", "freq", "env")}
        x = transform(B, u, a["scope"][ptr[sl]], a["stats"][ptr[sl]], rows[sl])
        out.append(probs(B["model"], x))
    pred = resolve(apply_links(np.vstack(out), d["links"]), *flags(d), "counts")
    return pred, compute_profiles(pred, d)


def run(job):
    threadpool_limits(limits=1)
    allowed, tg = job
    name = fitname(allowed)
    dst = DEST / (name + ".joblib")
    if not dst.exists():
        bundle = train(allowed)
        tmp = dst.with_suffix(".tmp")
        joblib.dump(bundle, tmp, compress=3)
        tmp.replace(dst)
    B = joblib.load(dst)
    assert tuple(B["train"]) == allowed
    for v in tg:
        assert v not in allowed
        path = DEST / v / (name + ".npz")
        if path.exists():
            continue
        p, x = predict(B, v)
        assert np.isfinite(p).all() and np.allclose(p.sum(1), 1.0, atol=2.0e-6)
        z = dict(train=allowed, episode=v, x=x, change=nov(x))
        if len(allowed) == 7:
            z["links"] = p
        save(path, **z)
    return name


def compare(job):
    threadpool_limits(limits=1)
    allowed, tg = job
    name = fitname(allowed)
    B = joblib.load(DEST / (name + ".joblib"))
    assert tuple(B["train"]) == allowed
    errors = {}
    for v in tg:
        p, x = predict(B, v)
        with np.load(DEST / v / (name + ".npz")) as z:
            assert v not in allowed and tuple(z["train"]) == allowed and str(z["episode"]) == v
            errors[v] = float(np.max(abs(z["x"] - x)))
            assert errors[v] < 1.0e-5
            if "links" in z:
                assert np.allclose(p, z["links"], atol=1.0e-6)
    return dict(fit=name, errors=errors)


if __name__ == "__main__":
    check = "--check" in sys.argv
    DEST.mkdir(parents=True, exist_ok=True)
    jobs = list(groups().items())
    with ProcessPoolExecutor(max_workers=12) as pool:
        out = []
        for i, q in enumerate(pool.map(compare if check else run, jobs)):
            if i % 10 == 0:
                print(i + 1, flush=True)
            out.append(q)
    assert len(out) == 63
    if check:
        dump(DEST / "check.json", out, True)
    verify(MODE, FAMILY)
    assert read(DEST / "audit.json")["report"] == read(OUT / "scores.json")["all"]
