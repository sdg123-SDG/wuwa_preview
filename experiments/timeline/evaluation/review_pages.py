"""Publish only new, read-only research pages. Never modify project annotations or existing reports."""

from common import *
import csv, re
from diagnostics import write_csv
from urllib.parse import quote
import urllib.request

DOCS = PROJECT / "docs"
MAIN = "20261212_九期递进实验复验.md"
INDEX = "20261212_九期预测章节与原帧.md"
BLIND = "20261212_画面文字独立复核抽样.md"
AUX = "20261212_模型与逐期指标.md"
CASES = "20261212_归类与漏切复核.md"


def publish(name, content):
    dst = DOCS / name
    assert name in {MAIN, INDEX, BLIND, AUX, CASES} and dst.parent == DOCS and "#" in content[:3]
    mirror = ROOT / "reports" / name
    mirror.parent.mkdir(exist_ok=True, parents=True)
    if dst.exists():
        assert mirror.exists() and sha(mirror) == sha(dst), (
            "A manual edit was found. Kept the existing file."
        )
    for path in (mirror, dst):
        with tempfile.NamedTemporaryFile(
            dir=path.parent, mode="w", encoding="utf-8", delete=False
        ) as f:
            f.write(content.strip() + "\n")
        os.replace(f.name, path)
    return str(dst.relative_to(PROJECT))


def tab(headers, rows):
    def line(r):
        return "| " + " | ".join(str(x).replace("|", "／").replace("\n", " ") for x in r) + " |"

    return "\n".join([line(headers), line(["---"] * len(headers)), *[line(r) for r in rows]])


def ft(t):
    return (
        f"{t // 3600:d}:{(t // 60) % 60:02d}:{t % 60:02d}"
        if t >= 3600
        else f"{t // 60:02d}:{t % 60:02d}"
    )


def link(v, t, name=None):
    return f"[{name or ft(t)}](/frame/{v}/{t}.jpg)"


def page(name, title):
    return f"[{title}](/docs/{name})"


def idx_page():
    rows = []
    s = [
        "# 九期前瞻预测章节与原帧",
        "每期由未见过该期人工标注的模型独立预测。以下均为机器结果，使用部署时的自动切分规则。主题相同的相邻章节照常保留。开始时间与中点时间可点击查看对应原帧。区间左闭右开，表末结束时刻为视频总时长。",
    ]
    for v in VERS:
        r = read(ROOT / "deliver" / ("v" + v) / "chapters.json")
        s.append(f"## 版本 {v}　共 {len(r)} 章")
        out = []
        for d in r:
            a, b = d["start"], d["end_exclusive"]
            out.append([d["index"], link(v, a), ft(b), d["topic"], b - a, link(v, (a + b) // 2)])
        rows.extend(out)
        s.append(tab(["序号", "起点", "终点", "预测主题", "秒数", "中点帧"], out))
    assert len(rows) == read(ROOT / "deliver/manifest.json")["counts"]["n_chapters"]
    publish(INDEX, "\n\n".join(s))
    print("chapters", len(rows))


def blind_review():
    g = gold()
    rng = np.random.default_rng(SEED + 730)
    rows = []
    s = [
        "# 九期画面文字独立复核抽样",
        "本页只列原始帧，不显示 OCR、分类或评分结果。队列尚未标注，未参与实验分数计算。每期沿时间轴均分十段，每一段随机抽一秒。排除本次用于文字块对齐的 737 张复核帧及其前后两秒。固定种子 20261942。抽样不使用模型置信度、类别或章界。",
        "复核时请记录画面中所有可读文字，包括没有文字的画面。每行写下原图中的框、转写、类别和是否可辨。标题与名称分开记录，同一行紧邻的字段和值按一块处理。可分歧的例子单独记录，保留原始答案。两个复核人可先分别记录再对齐。",
        "完成独立核验后，可在这批抽样帧上计算漏检、误检、字符错误率和文字与类别同时正确的比例。现有 2,204 个历史文字块以外的误报在本轮还没有人工真值。空白记录模板和评分脚本位于新研究目录的 review/blank.json 与 blind_scores.py，填写规范见同目录 README.md。",
    ]
    for v in VERS:
        n = read(PREP / f"v{v}.json")["seconds"]
        steps = np.linspace(0, n, 11).astype(int)
        omit = set(int(t) + a for t in g["t"][g["v"] == v] for a in range(-2, 3))
        choices = []
        for j, (a, b) in enumerate(zip(steps, steps[1:])):
            t = int(rng.choice([q for q in range(a, b) if q not in omit]))
            p = DATA / f"frames/{v}/t_{t:06d}.jpg"
            assert p.exists()
            choices.append(t)
            rows.append(
                dict(
                    episode=v,
                    bin=j + 1,
                    second=t,
                    frame=p.relative_to(PROJECT).as_posix(),
                    sha256=sha(p),
                )
            )
        s.append(f"## 版本 {v}")
        s.append(
            tab(
                ["样本", "原帧", "秒数"],
                [(f"{v}-{i + 1:02d}", link(v, t), t) for i, t in enumerate(choices)],
            )
        )
    assert len(rows) == 90 and len({r["frame"] for r in rows}) == 90
    write_csv(ROOT / "review/frame_sample.csv", rows)
    publish(BLIND, "\n\n".join(s))
    print("blind", len(rows))


def verify_http(names):
    base = "http://127.0.0.1:8791"
    out = {}
    for name in names:
        p = DOCS / name
        body = p.read_text()
        with urllib.request.urlopen(base + "/docs/" + quote(name), timeout=10) as h:
            text = h.read().decode()
            assert h.status == 200 and "<h1>" in text and "<table>" in text, (name, h.status)
            out[name] = dict(bytes=len(text.encode()), tables=text.count("<table>"), digest=sha(p))
        links = re.findall(r"\]\((/frame/[^)]+)\)", body)
        for ref in sorted(set(links[:: max(1, len(links) // 8)] + links[-1:])):
            with urllib.request.urlopen(base + ref, timeout=10) as h:
                assert h.status == 200 and h.read(2) == b"\xff\xd8", ref
        for v, t in re.findall(r"\]\(/frame/([0-9.]+)/([0-9]+)\.jpg\)", body):
            assert (DATA / f"frames/{v}/t_{int(t):06d}.jpg").exists()
        out[name]["frames"] = len(links)
    dump(ROOT / "verification/http.json", out, True)
    print("pages", [(k, v["tables"], v["frames"]) for k, v in out.items()])


if __name__ == "__main__":
    if "build" in sys.argv:
        idx_page()
        blind_review()
    if "check" in sys.argv:
        verify_http([q for q in [MAIN, AUX, INDEX, BLIND, CASES] if (DOCS / q).exists()])
