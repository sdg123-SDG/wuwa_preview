"""Build independent one-second audiovisual features and targets from source media."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import subprocess
import sys

import av
import cv2
import imageio_ffmpeg
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"
OUT = HERE / "prepared"
FF = imageio_ffmpeg.get_ffmpeg_exe()
VERSIONS = [f"3.{i}" for i in range(9)]
cv2.setNumThreads(1)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def metadata(path):
    with av.open(str(path)) as container:
        stream = container.streams[0]
        return {
            "duration": float(stream.duration * stream.time_base),
            "start": float((stream.start_time or 0) * stream.time_base),
            "codec": stream.codec_context.name,
        }


def decode(path, options):
    return subprocess.check_output(
        [
            FF,
            "-nostdin",
            "-v",
            "error",
            "-threads",
            "2",
            "-i",
            str(path),
            "-filter_threads",
            "1",
            *options,
            "pipe:1",
        ]
    )


def visual_features(path):
    buf = decode(
        path, ["-an", "-vf", "fps=1,scale=96:54:flags=area", "-f", "rawvideo", "-pix_fmt", "rgb24"]
    )
    frames = np.frombuffer(buf, np.uint8).reshape(-1, 54, 96, 3)
    features = []
    for frame in frames:
        color_grid = cv2.resize(frame, (8, 4), interpolation=cv2.INTER_AREA).ravel() / 255.0
        hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [12, 4], [0, 180, 0, 256]).ravel() / (54 * 96)
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
        dx = abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0))
        dy = abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1))
        edges = [cv2.resize(im, (6, 3), interpolation=cv2.INTER_AREA).ravel() for im in (dx, dy)]
        features.append(np.concatenate([color_grid, hist, *edges]))
    x = np.asarray(features, dtype=np.float32)
    return x


def acoustic_features(path):
    buf = decode(path, ["-vn", "-ac", "1", "-ar", "8000", "-f", "f32le"])
    pcm = np.frombuffer(buf, dtype="<f4")
    # Each row is a second; hold the last sample for a partial final second.
    seconds = (len(pcm) + 7999) // 8000
    pcm = np.pad(pcm, (0, seconds * 8000 - len(pcm)), mode="edge").reshape(-1, 8000)
    hz = np.fft.rfftfreq(256, 1 / 8000)
    anchors = 700 * (10 ** np.linspace(0, np.log10(1 + 4000 / 700), 26) - 1)
    bands = np.array(
        [
            np.maximum(0, np.minimum((hz - a) / (b - a), (c - hz) / (c - b)))
            for a, b, c in zip(anchors, anchors[1:], anchors[2:])
        ],
        dtype=np.float32,
    )
    bands /= bands.sum(1, keepdims=True).clip(1e-8)
    blocks = []
    for chunk in np.array_split(pcm, max(1, len(pcm) // 60)):
        wins = np.lib.stride_tricks.sliding_window_view(chunk, 256, axis=1)[:, ::128, :]
        power = np.abs(np.fft.rfft(wins * np.hanning(256), axis=-1)) ** 2
        mel = np.log1p(100 * (power @ bands.T))
        rms = np.sqrt(np.mean(wins**2, axis=-1))
        blocks.append(
            np.column_stack(
                [mel.mean(1), mel.std(1), rms.mean(1), rms.std(1), (rms < 0.008).mean(1)]
            )
        )
    return np.concatenate(blocks).astype(np.float32)


def fit_length(x, n):
    if abs(len(x) - n) > 2:
        raise ValueError(f"media length mismatch {len(x)} vs {n}")
    return np.pad(x, ((0, max(0, n - len(x))), (0, 0)), mode="edge")[:n]


def context(x):
    # Past/future means on disjoint windows expose layout, sound and scene changes.
    c = np.vstack([np.zeros((1, x.shape[1])), x.cumsum(axis=0, dtype=np.float64)])
    t = np.arange(len(x))
    differences = []
    for radius in (2, 8):
        lo, hi = np.maximum(0, t - radius), np.minimum(len(x), t + radius)
        previous = (c[t] - c[lo]) / np.maximum(1, t - lo)[:, None]
        previous[0] = x[0]
        following = (c[hi] - c[t]) / (hi - t)[:, None]
        differences.append((following - previous).astype(np.float32))
    return np.column_stack([x, *differences])


def prepare(ver):
    video = DATA / "raw" / f"wuwa_{ver}_video.mp4"
    (audio,) = sorted((DATA / "audio").glob(f"v{ver}_*.m4a"))
    (labels,) = sorted((DATA / "annotations/topics/edit").glob(f"v{ver}_*.json"))
    seg = json.loads(labels.read_text())["segs"]
    assert seg[0]["s"] == 0 and all(s["ok"] and s["e"] > s["s"] for s in seg)
    assert all(a["e"] == b["s"] for a, b in zip(seg, seg[1:]))
    vm, am = metadata(video), metadata(audio)
    n = round(vm["duration"])
    assert n == seg[-1]["e"] and abs(vm["duration"] - am["duration"]) < 2, (ver, vm, am, n)
    v = visual_features(video)
    a = acoustic_features(audio)
    xv = fit_length(v, n)
    xa = fit_length(a, n)
    x = np.column_stack([context(xv), context(xa)])
    assert np.isfinite(x).all()
    full_y = np.array([s["cat"] for s in seg for _ in range(s["s"], s["e"])])
    boundary = np.zeros(n, np.uint8)
    boundary[[s["s"] for s in seg[1:]]] = 1
    # Only supervised target construction uses annotations. No text or timestamp of
    # any annotated chapter is included among the input features.
    np.savez_compressed(OUT / f"v{ver}.npz", x=x, category=full_y, boundary=boundary)
    details = {
        "version": ver,
        "seconds": n,
        "video": vm,
        "audio": am,
        "visual_rows": len(v),
        "audio_rows": len(a),
        "chapters": len(seg),
        "features": x.shape[1],
        "visual_dims": 3 * xv.shape[1],
        "acoustic_dims": 3 * xa.shape[1],
        "category_seconds": dict(
            zip(*[arr.tolist() for arr in np.unique(full_y, return_counts=True)])
        ),
        "lengths": [s["e"] - s["s"] for s in seg],
        "same_category_boundaries": sum(i["cat"] == j["cat"] for i, j in zip(seg, seg[1:])),
        "sources": {str(p.relative_to(DATA)): sha(p) for p in (video, audio, labels)},
    }
    (OUT / f"v{ver}.json").write_text(json.dumps(details, ensure_ascii=False, indent=2))
    print(f"v{ver}: {x.shape}, {len(seg)} chapters", flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(prepare, sys.argv[1:] or VERSIONS))
