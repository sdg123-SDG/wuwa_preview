"""Training-fold character n-gram projections for OpenOCR captions and screen text."""

from common import *
from concurrent.futures import ProcessPoolExecutor
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import vstack
from threadpoolctl import threadpool_limits
import joblib


def make(job):
    mode, test = job
    train, val = split(test)
    dest = ROOT / "chars" / mode / test
    if (dest / "spec.json").is_file():
        return test, "cached"
    dest.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        data = {v: read(ROOT / "timeline" / mode / (v + ".json")) for v in VERS}
        meta = dict(train=train, valid=val, test=test, vocabs=[], ratios=[])
        out = {v: [] for v in VERS}
        for ch in (0, 1):
            vec = TfidfVectorizer(
                analyzer="char",
                ngram_range=(1, 3),
                max_features=7400,
                min_df=5,
                sublinear_tf=True,
                norm="l2",
                dtype=np.float32,
                lowercase=False,
            )
            vec.fit([s for v in train for s in data[v][ch] if s])
            xs = {v: vec.transform(data[v][ch]) for v in VERS}
            svd = TruncatedSVD(n_components=112, n_iter=5, random_state=SEED + ch)
            svd.fit(vstack([xs[v] for v in train], format="csr"))
            # Use train-fitted standardization downstream. No data from other episodes in new document construction.
            for v in VERS:
                z = svd.transform(xs[v]).astype("f4")
                out[v].append(z)
            meta["vocabs"].append(len(vec.vocabulary_))
            meta["ratios"].append(float(svd.explained_variance_ratio_.sum()))
            joblib.dump((vec, svd), dest / f"model{ch}.joblib", compress=2)
        for v in VERS:
            save(dest / (v + ".npz"), sub=out[v][0], screen=out[v][1])
        dump(dest / "spec.json", meta, True)
    return test, meta["vocabs"]


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=6) as pool:
        for r in pool.map(make, [(m, v) for m in sys.argv[1:] for v in VERS]):
            print(r, flush=True)
