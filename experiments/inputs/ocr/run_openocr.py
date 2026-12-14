"""Recognize the fixed nine-episode pilot directly from pixels with the official mobile ONNX pair."""

import json
import math
import os
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from rapidocr.ch_ppocr_det.utils import DBPostProcess, DetPreProcess

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
WEIGHTS = PROJECT / "models/openocr_mobile"


def session(filename):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(WEIGHTS / filename), options, providers=["CPUExecutionProvider"]
    )


def crop_line(frame, points):
    tl, tr, br, bl = points.astype(np.float32)
    width = max(1, round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
    height = max(1, round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
    rect = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    warp = cv2.getPerspectiveTransform(points.astype(np.float32), rect)
    crop = cv2.warpPerspective(
        frame, warp, (width, height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
    return np.rot90(crop) if height >= 1.5 * width else crop


def recognize(crop, net, alphabet):
    tensor = net.get_inputs()[0]
    height = 48
    cols = math.ceil(crop.shape[1] * height / crop.shape[0])
    fixed_width = tensor.shape[-1] if isinstance(tensor.shape[-1], int) else None
    width = fixed_width or max(320, cols)
    cols = max(1, min(width, cols))
    crop = cv2.cvtColor(cv2.resize(crop, (cols, height)), cv2.COLOR_BGR2RGB)
    x = np.zeros((1, 3, height, width), dtype=np.float32)
    x[0, :, :, :cols] = crop.transpose(2, 0, 1).astype(np.float32) / 127.5 - 1
    scores = net.run(None, {tensor.name: x})[0][0]
    assert scores.shape[1] == len(alphabet)
    if not np.allclose(scores.sum(1), 1, atol=1e-3):
        scores = np.exp(scores - scores.max(1, keepdims=True))
        scores /= scores.sum(1, keepdims=True)
    ids = scores.argmax(1)
    keep = (ids != 0) & np.r_[True, ids[1:] != ids[:-1]]
    text = "".join(alphabet[i] for i in ids[keep])
    confidence = float(scores[np.flatnonzero(keep), ids[keep]].mean()) if keep.any() else 0.0
    return text, confidence


def make_reader():
    cv2.setNumThreads(1)
    det = session("openocr_det_model.onnx")
    rec = session("openocr_rec_model.onnx")
    alphabet = [""] + (WEIGHTS / "ppocr_keys_v1.txt").read_text().splitlines() + [" "]
    prep = DetPreProcess(960, "max", [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    post = DBPostProcess(thresh=0.3, box_thresh=0.6, unclip_ratio=1.5)
    return det, rec, alphabet, prep, post


def read_frame(row, reader):
    det, rec, alphabet, prep, post = reader
    frame = cv2.imread(str(PROJECT / row["frame"]))
    assert frame.shape[:2] == (row["height"], row["width"])
    began = time.perf_counter()
    x = prep(frame).astype(np.float32)
    scoremap = det.run(None, {det.get_inputs()[0].name: x})[0]
    boxes, detection_scores = post(scoremap, frame.shape[:2])
    items = []
    for box, det_score in zip(boxes, detection_scores):
        text, conf = recognize(crop_line(frame, box), rec, alphabet)
        items.append(
            dict(
                text=text,
                rec_confidence=conf,
                det_confidence=float(det_score),
                quad_px=np.asarray(box, dtype=int).tolist(),
            )
        )
    items.sort(key=lambda b: (min(p[1] for p in b["quad_px"]), min(p[0] for p in b["quad_px"])))
    return dict(**row, blocks=items, elapsed_s=time.perf_counter() - began)


def main():
    reader = make_reader()
    rows = json.loads((HERE / "pilot_frames.json").read_text())["frames"]
    outputs = [read_frame(row, reader) for row in rows]
    dest = HERE / "pilot_ocr.json"
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(outputs, ensure_ascii=False, indent=2))
    os.replace(temp, dest)
    print("frames", len(outputs), "detected", sum(len(r["blocks"]) for r in outputs), flush=True)


if __name__ == "__main__":
    main()
