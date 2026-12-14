"""Stream the standalone site from verified chapter records and JPEGs."""

from base64 import b64encode
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from .contracts import ROOT, SITE, VERSIONS, audit_episode, read, require

STATIC = ROOT / "site/static"


def static(name):
    return (STATIC / name).read_text(encoding="utf-8")


def serialize(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def script_json(value):
    return (
        serialize(value)
        .replace("<", r"\u003c")
        .replace("\u2028", r"\u2028")
        .replace("\u2029", r"\u2029")
    )


def shell():
    template = static("index.html").replace(
        '<link rel="stylesheet" href="/style.css">', "<style>" + static("style.css") + "</style>"
    )
    icon = b64encode((STATIC / "mark.svg").read_bytes()).decode()
    template = template.replace("/mark.svg", "data:image/svg+xml;base64," + icon)
    return re.sub(r"<script defer.*?</script>\s*", "", template).split("</body>")


def record(source, version):
    folder = source / version
    data = read(folder / "digest.json")
    edition = read(folder / "edition.json")
    trace = read(folder / "trace.json")
    # Integer crop keys were sorted numerically before conversion to JSON strings.
    original = (
        b"["
        + (folder / "digest.json").read_bytes()
        + b","
        + (folder / "edition.json").read_bytes()
        + b"]"
    )
    artifact = sha256(original).hexdigest()
    require(artifact == trace["artifact"], f"{version} 摘要或封面发生变化")
    frames = {t for q in data["chapters"] for t in q["frames"]}
    frames.update(f["t"] for q in data["chapters"] for f in q["facts"])
    require(set(map(str, frames)) == set(trace["pictures"]), f"{version} 原图索引不全")
    return dict(edition=edition, digest=data, seconds=sorted(frames), fingerprint=artifact), trace[
        "pictures"
    ]


def chunks(work, source, versions):
    start, end = shell()
    catalog, hashes = {}, {}
    for v in versions:
        audit_episode(work, v)
        catalog[v], hashes[v] = record(source, v)
    yield start.encode()
    yield ("<script>window.ARCHIVE=" + script_json(catalog) + ";</script>\n").encode()
    for v in reversed(versions):
        for second in catalog[v]["seconds"]:
            jpg = (work / "data/frames" / v / f"t_{second:06d}.jpg").read_bytes()
            require(
                jpg.startswith(b"\xff\xd8") and sha256(jpg).hexdigest() == hashes[v][str(second)],
                f"{v} 第 {second} 秒原图不符",
            )
            yield f'<script type="application/octet-stream" id="pic-{v}-{second}">'.encode()
            yield b64encode(jpg)
            yield b"</script>\n"
    app = static("app.js").replace("/* @include align.js */\n", static("align.js"))
    for code in (app, static("particles.js")):
        require("</script>" not in code.lower(), "内联脚本包含结束标签")
        yield ("<script>" + code + "</script>\n").encode()
    yield ("</body>" + end).encode()


def publish(work: Path, output: Path, versions=VERSIONS, source=None):
    """Publish only a complete build. Hard-link creation refuses existing targets."""
    require(output.suffix.lower() == ".html", "输出必须为 HTML 文件")
    require(tuple(versions) and all(v in VERSIONS for v in versions), "期号无效")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    source = source or work / "research" / SITE / "first"
    signature = sha256()
    temp = NamedTemporaryFile(dir=output.parent, delete=False)
    try:
        with temp:
            for chunk in chunks(work, source, versions):
                signature.update(chunk)
                temp.write(chunk)
        os.link(temp.name, output)
    finally:
        Path(temp.name).unlink(missing_ok=True)
    return signature.hexdigest()
