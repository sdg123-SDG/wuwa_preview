"""Single source of truth for episode splits, paths and the release data contract."""

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = tuple(f"3.{i}" for i in range(9))
TIMELINE = "progressive_20261212"
KEYFRAMES = "keyframes_20261212"
SITE = "shore_v2_20261212"
REPORT = "course_report_20261212"
AV = "asrf_from_raw_20261209"
OCR = "progressive_ocr_20261209"


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message: str):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class Fold:
    test: str
    valid: str
    train: tuple[str, ...]

    @classmethod
    def for_test(cls, version: str):
        i = VERSIONS.index(version)
        valid = VERSIONS[(i + 1) % len(VERSIONS)]
        return cls(version, valid, tuple(v for v in VERSIONS if v not in (version, valid)))

    def check(self, timeline, images):
        require(timeline["test"] == images["episode"] == self.test, f"{self.test} 测试期不符")
        require(timeline["valid"] == images["validation"] == self.valid, f"{self.test} 验证期不符")
        for row in (timeline, images):
            require(tuple(sorted(row["train"])) == self.train, f"{self.test} 训练期泄漏或缺失")


def check_chapters(seconds, labels, ranked, views):
    """Use integer seconds and half-open chapter intervals throughout."""
    next_start = 0
    count = 0
    for i, (a, b, c) in enumerate(zip(labels, ranked, views, strict=True), 1):
        start, end = a["start"], a["end_exclusive"]
        error = f"章节 {i} 时间或主题不一致"
        require(a["index"] == b["index"] == c["id"] == i, error)
        require(next_start == start == b["start"] == c["start"], error)
        require(start < end == b["end_exclusive"] == c["end"], error)
        require(a["topic"] == b["topic"] == c["topic"], error)
        frames = b["seconds"]
        require(frames == c["frames"] and len(set(frames)) == len(frames), f"章节 {i} 配图不符")
        require(
            1 <= len(frames) <= 3 and all(start <= t < end for t in frames), f"章节 {i} 配图越界"
        )
        require(all(start <= fact["t"] < end for fact in c["facts"]), f"章节 {i} 事实越界")
        next_start = end
        count += len(frames)
    require(next_start == seconds, "时间轴未覆盖节目")
    return count


def audit_episode(work: Path, version: str):
    r = work / "research"
    t = r / TIMELINE / "deliver" / ("v" + version)
    k = r / KEYFRAMES / "ordered" / ("v" + version)
    s = r / SITE / "first" / version
    a, b = read(t / "manifest.json"), read(k / "manifest.json")
    Fold.for_test(version).check(a, b)
    page = read(s / "digest.json")
    trace = read(s / "trace.json")
    require(page["version"] == trace["version"] == version, "速览期号不符")
    require(page["duration"] == b["seconds"] == a["n_seconds"], "节目时长不一致")
    for path in (
        t / "blocks.jsonl.gz",
        t / "manifest.json",
        t / "chapters.json",
        k / "manifest.json",
        k / "chapters.json",
    ):
        require(
            digest(path) == trace["inputs"][str(path.relative_to(work).as_posix())],
            f"上游文件变化 {path}",
        )
    count = check_chapters(
        page["duration"], read(t / "chapters.json"), read(k / "chapters.json"), page["chapters"]
    )
    require(len(page["chapters"]) == b["chapters"] == a["n_chapters"], "章节数量不符")
    require(count == b["selected"], "选图数量不符")
    return dict(
        version=version,
        seconds=page["duration"],
        blocks=a["n_blocks"],
        chapters=len(page["chapters"]),
        pictures=count,
        entries=len(page["summary"]),
        facts=sum(len(q["facts"]) for q in page["chapters"]),
    )
