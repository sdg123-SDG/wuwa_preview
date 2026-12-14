"""An auxiliary controlled test, never used to fit or select real-video models.
Temporary English/digit overlays with known strings. The real episode frames and annotation files remain unchanged.
"""

from common import *
from screen import geometry, union_frames, nonempty, map_targets
from run_openocr import make_reader, recognize, crop_line, DBPostProcess
from PIL import Image, ImageFont, ImageDraw
from rapidfuzz.distance import Levenshtein
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import string, cv2

FONTS = ("DejaVuSans.ttf", "DejaVuSansMono-Bold.ttf", "DejaVuSerif.ttf")
TASKS = ("date", "count", "clock", "code")
N_CASE = 12


def create(v, index):
    seed = SEED + 300 + int(v[-1]) * N_CASE + index
    rng = np.random.default_rng(seed)
    duration = read(PREP / f"v{v}.json")["seconds"]
    t = int((index + rng.uniform(0.12, 0.88)) * duration / N_CASE)
    image = cv2.imread(str(DATA / f"frames/{v}/t_{t:06d}.jpg"))
    assert image.shape == (720, 1280, 3)
    strings = [
        f"{rng.integers(2024, 2030)}.{rng.integers(1, 13):02d}.{rng.integers(1, 29):02d}",
        "X" + str(rng.choice([10, 20, 30, 100, 160, 1000, 10000])),
        f"{rng.integers(0, 11):02d}:{rng.integers(0, 60):02d}",
        "".join(
            rng.choice(list(string.ascii_uppercase + string.digits), size=int(rng.integers(8, 14)))
        ),
    ]
    # Each task covers all sizes and all typefaces in each episode. Random positions come from a prespecified grid.
    sizes = (18, 24, 32, 44)
    frame = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).convert("RGBA")
    boxes = []
    params = []
    for j, text in enumerate(strings):
        size = sizes[(index + j) % len(sizes)]
        fontname = FONTS[(index + 2 * j) % len(FONTS)]
        f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/" + fontname, size)
        left, top, right, bottom = f.getbbox(text)
        w = right - left
        h = bottom - top
        cx = (340 if j % 2 == 0 else 920) + int(rng.integers(-65, 66))
        cy = (205 if j < 2 else 495) + int(rng.integers(-65, 66))
        x, y = cx - w // 2, cy - h // 2
        ink = (255, 255, 255, 255) if (index + j * 2 + int(v[-1])) % 3 else (19, 26, 33, 255)
        alpha = int(rng.integers(118, 238))
        bg = (0, 5, 17, alpha) if ink[0] > 200 else (255, 255, 255, alpha)
        canvas = Image.new("RGBA", frame.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(canvas)
        d.rectangle((x - 25, y - 15, x + w + 25, y + h + 15), fill=bg)
        d.text((x - left, y - top), text, font=f, fill=ink)
        frame = Image.alpha_composite(frame, canvas)
        pad = int(round(h * 0.17))
        boxes.append([x - pad, y - pad, x + w + pad, y + h + pad])
        params.append((size, fontname))
    pixels = cv2.cvtColor(np.array(frame.convert("RGB")), cv2.COLOR_RGB2BGR)
    if rng.random() < 0.45:
        pixels = cv2.GaussianBlur(pixels, (3, 3), 0.80)
    ok, b = cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(70, 96))])
    assert ok
    return cv2.imdecode(b, cv2.IMREAD_COLOR), t, np.asarray(boxes), strings, params


def setup():
    global reader
    reader = make_reader()


def run(job):
    v, i = job
    img, t, coords, words, params = create(v, i)
    det, rec, keys, prep, post = reader
    variants = {}
    base = dict(width=1280, height=720)
    for edge in (960, 1280):
        prep.limit_side_len = edge
        score = det.run(None, {det.get_inputs()[0].name: prep(img).astype("f4")})[0]
        for label, process in [("s" + str(edge), post)] + (
            [("wide", DBPostProcess(thresh=0.28, box_thresh=0.46, unclip_ratio=2.0))]
            if edge == 1280
            else []
        ):
            polygons, probs = process(score, (720, 1280))
            blocks = []
            for poly, c in zip(polygons, probs):
                text, conf = recognize(crop_line(img, poly), rec, keys)
                if text.strip():
                    blocks.append(
                        dict(
                            text=text,
                            rec_confidence=conf,
                            det_confidence=float(c),
                            quad_px=poly.astype(int).tolist(),
                        )
                    )
            variants[label] = dict(**base, blocks=blocks)
    variants["dual"] = union_frames(variants["s1280"], variants["s960"])
    out = []
    for j, (x, y, x2, y2) in enumerate(coords):
        raw, confidence = recognize(img[y:y2, x:x2], rec, keys)
        out.append(
            dict(
                v=v,
                t=t,
                slot=j,
                kind=TASKS[j],
                size=params[j][0],
                font=params[j][1],
                box=coords[j].tolist(),
                original=words[j],
                predictions=dict(known_crop=raw),
            )
        )
    ref = dict(src=np.repeat("controlled", 4), box=coords / [1280, 720, 1280, 720])
    for label, z in variants.items():
        pairs = map_targets(ref, np.arange(4), geometry(z["blocks"], z))
        for j in range(4):
            out[j]["predictions"][label] = z["blocks"][pairs[j]]["text"] if j in pairs else None
    return out


def assess(rows):
    d = {}
    for m in ("known_crop", "s960", "s1280", "dual", "wide"):
        edits = 0
        chars = 0
        exact = 0
        matched = 0
        for a in rows:
            y = a["original"]
            p = a["predictions"][m]
            matched += int(p is not None)
            p = (p or "").replace(" ", "").upper().replace("：", ":")
            edits += Levenshtein.distance(y, p)
            chars += len(y)
            exact += int(y == p)
        d[m] = dict(
            n=len(rows), matched=matched, exact=exact, cer=edits / chars, edits=edits, chars=chars
        )
    return d


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=9, initializer=setup) as pool:
        results = [
            r
            for group in pool.map(run, [(v, i) for v in VERS for i in range(N_CASE)])
            for r in group
        ]
    assert len(results) == 4 * N_CASE * len(VERS)
    assert len(set((a["v"], a["t"], a["slot"]) for a in results)) == len(results)
    d = dict(
        all=assess(results),
        groups={k: assess([r for r in results if r["kind"] == k]) for k in TASKS},
        sizes={k: assess([r for r in results if r["size"] == k]) for k in (18, 24, 32, 44)},
    )
    dump(ROOT / "controlled/rows.json", results)
    dump(ROOT / "controlled/summary.json", d, True)
    print(d["all"], flush=True)
