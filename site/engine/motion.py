from shared import *


def visual(v, t, R, bs):
    path = imgpath(v, t)
    img = cv.imread(str(path))
    H, W = img.shape[:2]
    scale = 400 / W
    pic = cv.resize(img, (400, round(H * scale)), interpolation=cv.INTER_AREA)
    h, w = pic.shape[:2]
    gray = cv.cvtColor(pic, cv.COLOR_BGR2GRAY)

    def border(seq):
        for i, row in enumerate(seq[: len(seq) // 5]):
            if row.mean() > 18 or row.std() > 12:
                return i
        return len(seq) // 5

    top, bot = border(gray), border(gray[::-1])
    left, right = border(gray.T), border(gray.T[::-1])
    region = np.zeros((h, w), np.uint8)
    region[top : h - bot, left : w - right] = 1
    overlay = np.zeros_like(region)
    for x in bs:
        if x["recognition_score"] < 0.64:
            continue
        coords = np.round(np.array(x["quad_px"]) * scale).astype(np.int32)
        cv.fillConvexPoly(overlay, coords, 1)
    valid = region > 0
    visible = valid & (overlay == 0)
    if visible.sum() < 100:
        visible = valid
    lab = cv.cvtColor(pic, cv.COLOR_BGR2Lab).astype(np.float32)
    sat = cv.cvtColor(pic, cv.COLOR_BGR2HSV)[:, :, 1]
    g = gray.astype(np.float32)
    contrast = bounded(g[visible].std() / 60)
    color = bounded(sat[visible].mean() / 125)

    def blur(a, s):
        return cv.GaussianBlur(a, (0, 0), s)

    detail = np.abs(g - blur(g, 2.0))
    sharp = bounded(np.mean(detail[visible]) / 10)
    tone = bounded(1 - abs(g[visible].mean() - 124) / 132)
    exposure = 1 - np.mean(((g < 12) | (g > 248))[visible])

    # Frequency-tuned colour contrast, local detail, and strong edges.
    def norm(a):
        return np.minimum(a / max(np.percentile(a[visible], 96), 1e-5), 1)

    contrast_map = np.linalg.norm(blur(lab, 2) - np.mean(lab[visible], axis=0), axis=2)
    mid = np.linalg.norm(blur(lab, 3) - blur(lab, 21), axis=2)
    sal = (0.36 * norm(contrast_map) + 0.30 * norm(mid) + 0.34 * norm(blur(detail, 3))) * visible
    yy, xx = np.indices(gray.shape)
    xx = (xx + 0.5) / w
    yy = (yy + 0.5) / h
    A = (
        blur(sal.astype(np.float32), 18)
        * (1 - 0.54 * (xx - 0.50) ** 2 - 0.85 * (yy - 0.42) ** 2)
        * region
    )
    _, _, _, (x, y) = cv.minMaxLoc(A)
    focus = bounded((float(A.max()) / max(0.01, float(A[valid].mean())) - 1) / 1.4)
    density = float(overlay[valid].mean())
    clear = math.exp(-density * 20)
    ux = bounded(0.74 * (x + 0.5) / w + 0.26 * 0.5)
    uy = bounded(0.74 * (y + 0.5) / h + 0.26 * 0.5)
    # Use the same crop conversion for every still; extra zoom only removes borders.
    zoom = max(1.03, 1 / (1 - (top + bot) / h), 1 / (1 - (left + right) / w))
    quality = (
        0.17 * contrast
        + 0.12 * sharp
        + 0.16 * color
        + 0.19 * focus
        + 0.14 * tone
        + 0.12 * exposure
        + 0.10 * bounded(1 - density * 5)
    )
    priority = 0.65 / R["rank"] + 0.35 * bounded((R["value"] + 0.2) / 3.2)
    hero = (
        0.54 * quality + 0.30 * clear + 0.09 * priority + 0.07 * R["topic_p"] - 0.14 * R["review"]
    )
    tile = (
        0.48 * quality + 0.25 * priority + 0.15 * clear + 0.12 * R["topic_p"] - 0.09 * R["review"]
    )
    tiny = cv.resize(gray, (32, 32), interpolation=cv.INTER_AREA)
    dct = cv.dct(tiny.astype("float32"))[:8, :8].flatten()[1:]
    hist = cv.calcHist(
        [cv.cvtColor(pic, cv.COLOR_BGR2HSV)], [0, 1], region, [18, 6], [0, 180, 0, 256]
    ).ravel()
    hist /= max(float(hist.sum()), 1.0)
    result = {
        "second": t,
        "hash": sha(path),
        "x": shorten(ux),
        "y": shorten(uy),
        "zoom": shorten(zoom),
        "top": shorten(top / h),
        "bottom": shorten(bot / h),
        "coverage": shorten(density),
        "quality": shorten(quality),
        "priority": shorten(priority),
        "hero": shorten(hero),
        "tile": shorten(tile),
    }
    midbox = overlay[round(0.18 * h) : round(0.81 * h), round(0.05 * w) : round(0.95 * w)]
    bordercentral = bounded(2 * (top + bot) / h)
    hsv = cv.cvtColor(pic, cv.COLOR_BGR2HSV)
    color_pixels = visible & (g > 45) & (g < 235)
    rich = float(np.mean((sat > 68) & color_pixels))
    # Horizontal and vertical straight lines extending over much of a frame
    # are characteristic of UI panels. Ignore the letterboxing itself.
    lines = cv.Canny(gray, 65, 135) * cv.erode(region, np.ones((6, 6), "uint8"))
    straight = sum(
        np.count_nonzero(cv.morphologyEx(lines, cv.MORPH_OPEN, np.ones((j, k), "uint8")))
        for j, k in ((1, 42), (35, 1))
    )
    # Local maxima score composition. A bright feature at the top edge is a poor focal point.
    normalized = sal / (sal.sum() + 1e-10)
    mass = float(
        normalized[round(0.14 * h) : round(0.79 * h), round(0.15 * w) : round(0.85 * w)].sum()
    )
    result.update(
        {
            k: shorten(value)
            for k, value in dict(
                contrast=contrast,
                sharp=sharp,
                color=color,
                rich=rich,
                tone=tone,
                exposure=exposure,
                focus=focus,
                center=midbox.mean(),
                bar=bordercentral,
                edge=straight / (w + h),
                mass=mass,
            ).items()
        }
    )
    return result, (dct > np.median(dct), hist)


def diverse_score(a, b):
    return 0.48 * bounded(1 - float(np.mean(a[0] != b[0])) * 1.85) + 0.52 * float(
        np.minimum(a[1], b[1]).sum()
    )


def describe(z):
    tiny = cv.resize(z, (16, 9), interpolation=cv.INTER_AREA)
    lab = cv.cvtColor(tiny, cv.COLOR_BGR2Lab).astype("f")
    g = cv.cvtColor(z, cv.COLOR_BGR2GRAY)
    top = np.mean(g[2:6])
    bottom = np.mean(g[-6:-2])
    skirt = top < 16 and bottom < 16
    edges = cv.Canny(g, 55, 130)
    grid = cv.resize(edges, (16, 9), interpolation=cv.INTER_AREA).astype("f")
    return np.concatenate([lab.ravel(), grid.ravel() * 0.5]), float(skirt)


def prepare(v):
    Q, B, M, d = source(v)
    V = {}
    F = {}
    T = []
    flags = []
    for t in range(len(B)):
        im = cv.imread(str(imgpath(v, t)), cv.IMREAD_REDUCED_COLOR_8)
        r, b = describe(im)
        T.append(r)
        flags.append(b)
    T = np.array(T)
    flags = np.array(flags)
    x = np.arange(len(B))
    intros = np.array(
        [q["topic"] in ("开场与主持", "结语片尾") for q in Q for t in range(q["start"], q["end"])]
    )
    for t, r in M.items():
        vis, f = visual(v, t, r, B[t])
        dis = np.abs(T - T[t]).mean(1)
        nbr = dis[abs(x - t) == 1]
        near = dis[(abs(x - t) <= 3) & (x != t)]
        remote = dis[abs(x - t) > 50]
        dist = dis[intros & (abs(x - t) > 10)]
        remoteclose = (dis < 7.7) & (abs(x - t) > 50)
        # A mid-dissolve can be close to a *mixture* of two shots but far
        # from either shot by itself.
        blend = 0.0
        if 0 < t < len(B) - 1:
            residual = T[t] - T[t - 1]
            whole = T[t + 1] - T[t - 1]
            a = (whole @ residual) / max(1.0, float(whole @ whole))
            if 0.09 < a < 0.91:
                blend = bounded(
                    (1 - float(np.abs(residual - a * whole).mean()) / max(1.0, float(min(nbr))))
                    * 2.5
                )
        additions = dict(
            adj_best=min(nbr),
            adj_worst=max(nbr),
            adj_mean=np.mean(near),
            flat=np.median(near),
            repeated=remoteclose.sum(),
            distant_min=remote.min(),
            anchor=dist.min() if len(dist) > 0 else 100.0,
            edit=blend,
            sequence_bar=flags[abs(x - t) <= 3].mean(),
            bcount=sum(b["p"] > 0.8 for b in B[t]),
            center_size=sum(b["p"] > 0.78 and b["layout"] == "版面文字" for b in B[t]),
        )
        vis.update({k: shorten(z) for k, z in additions.items()})
        V[t] = vis
        F[t] = f
    dump(cache / (v + "_vision.pkl"), (V, F, d))
    return v, len(V)


if __name__ == "__main__":
    print(parallel(prepare, n=5))
