"""Build the same-sized temporal representation for controlled feature ablations."""

from common import *
from timebase import window, nov
from transfer import profiles

FEATURES = {
    "av": ("av", "image", "position"),
    "sub": ("av", "image", "position", "sub"),
    "text": ("av", "image", "position", "sub", "screen", "layout", "cues", "change"),
    "roles": ("av", "image", "position", "sub", "screen", "layout", "cues", "change", "roles"),
    "noclock": ("av", "image", "sub", "screen", "layout", "cues", "change", "roles"),
    "plain": ("av", "position", "sub", "screen", "layout", "cues", "roles"),
    "noimage": ("av", "position", "sub", "screen", "layout", "cues", "roles"),
    "roleonly": ("av", "image", "position", "roles"),
    "avraw": ("av",),
    "timeav": ("av", "position"),
    "captions": ("av", "position", "sub"),
    "clean": ("av", "position", "sub", "screen", "layout", "cues", "change", "roles"),
    "cleantext": ("av", "position", "sub", "screen", "layout", "cues", "change"),
    "nolex": ("av", "position", "layout", "cues", "change", "roles"),
}
SCALE = dict(
    av=0.65,
    image=0.57,
    position=2.4,
    sub=1.0,
    screen=1.0,
    layout=0.95,
    cues=1.45,
    change=0.47,
    roles=1.45,
    stack=2.0,
)


def views(mode, family, test, v, setting):
    train, val = split(test)
    allowed = FEATURES[setting.split("_")[0]]
    tpath = ROOT / "timeline" / mode / (v + ".npz")
    d = dict(np.load(tpath))
    with np.load(PREP / f"v{v}.npz") as z:
        x = z["x"].astype("f4")
    n = len(x)
    chars = ROOT / "chars" / mode / test
    assert tuple(read(chars / "spec.json")["train"]) == train
    with np.load(chars / (v + ".npz")) as z:
        sub, sc = z["sub"], z["screen"]
    h = dict(
        av=np.column_stack([x[:, :180], x[:, 540:591]]),
        image=visual_input(v, n, "image" in allowed).astype("f4"),
        position=d["clock"],
        sub=sub,
        screen=sc,
        layout=d["layout"],
        cues=d["cues"],
    )
    if "image" not in allowed:
        d["vnov"][:, :60] = 0.0
        d["basic"][:, 15:17] = 0.0
    h["change"] = np.column_stack(
        [d["vnov"][:, 0::5], d["vnov"][:, 1::5], d["tnov"][:, 0::5], d["tnov"][:, 1::5], d["basic"]]
    )
    if "roles" in allowed:
        if "image" not in allowed:
            assert family != "image"
        role, change = profiles(mode, family, v, train)
        h["roles"] = np.column_stack((role, change[:, 0::5], change[:, 1::5]))
    else:
        h["roles"] = np.zeros((n, 80), "f4")
    for k in h:
        if k not in allowed:
            h[k] = np.zeros_like(h[k])
    if "_" in setting:
        ext = setting.split("_", 1)[1]
        from branch import stack_for

        h["stack"] = stack_for(mode, v, train, ext)
    return h


def create(mode, family, test, setting):
    train, val = split(test)
    features = {v: views(mode, family, test, v, setting) for v in VERS}
    slices = {}
    scale = []
    at = 0
    for k, x in features[test].items():
        d = x.shape[1]
        slices[k] = [at, at + d]
        at += d
        scale.extend([SCALE[k]] * d)
    xs = {v: np.column_stack(list(h.values())).astype("f4") for v, h in features.items()}
    del features
    a = np.concatenate([xs[v] for v in train])
    mean = a.mean(0, dtype="f8").astype("f4")
    std = a.std(0, dtype="f8").clip(0.001).astype("f4")
    return xs, dict(mean=mean, std=std, gain=np.array(scale, "f4")), slices


def apply(x, stat):
    f = np.clip((x - stat["mean"]) / stat["std"], -5, 5) * stat["gain"]
    assert np.isfinite(f).all()
    return np.ascontiguousarray(f.T, dtype="f4")
