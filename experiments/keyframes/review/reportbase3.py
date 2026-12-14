"""Generate only the named Experiment 3 documents, protecting all earlier project pages."""

from base3 import *
import re, datetime, platform, subprocess, html

D = ROOT / "reports"
NAMES = dict(
    main="章节选图",
    methods="模型与逐期结果",
    chrono="按时间回测",
    gallery="速览与原图",
    error="误差复核",
    review="配图盲评",
    guide="复现说明",
)


def page(k):
    return "20261212_实验三_" + NAMES[k] + ".md"


def routes(exclude):
    return "　｜　".join(
        "[" + v + "](/docs/" + page(k) + ")" for k, v in NAMES.items() if k != exclude
    )


def doc(k, title, paragraphs):
    text = (
        "# "
        + title
        + "\n\n"
        + routes(k)
        + "\n\n"
        + "\n\n".join(s.strip() for s in paragraphs if s.strip())
        + "\n\n"
        + routes(k)
        + "\n"
    )
    D.mkdir(exist_ok=True)
    p = D / page(k)
    t = p.with_suffix(".md.new")
    t.write_text(text, encoding="utf-8")
    t.replace(p)
    print(k, p.name, p.stat().st_size)


def publish():
    folder = PROJECT / "docs"
    ledger = D / "mirror_sha256.json"
    known = read(ledger) if ledger.exists() else {}
    work = [(D / page(k), folder / page(k)) for k in NAMES]
    for src, dest in work:
        assert src.is_file() and dest.parent.resolve() == folder.resolve() and not dest.is_symlink()
        if dest.exists() and sha(src) != sha(dest) and known.get(dest.name) != sha(dest):
            raise RuntimeError(f"Externally edited or non-owned page: {dest}")
    for src, dest in work:
        if dest.exists() and sha(dest) == sha(src):
            continue
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as f:
            f.write(src.read_bytes())
        os.replace(f.name, dest)
    assert all(sha(src) == sha(dest) for src, dest in work)
    dump(ledger, {src.name: sha(src) for src, dest in work}, True)
    print("Mirrored", len(work), "pages")


def table(cols, body):
    line = lambda row: "| " + " | ".join(str(x) for x in row) + " |"
    values = [cols, ["---"] * len(cols)] + list(body)
    assert all(len(row) == len(cols) for row in values)
    assert all("\n" not in str(x) and "|" not in str(x) for row in values for x in row)
    return "\n".join(line(row) for row in values)


def t(name):
    return read(ROOT / "tables" / name)


def f(x):
    return f"{float(x):.4f}"


def pct(x):
    return f"{100 * float(x):.1f}%"


def ratio(num, den):
    return f"{int(num):,}/{int(den):,}"


def ci(x):
    return "～".join(f(z) for z in x["ci"])


def one(rows, **want):
    return next(r for r in rows if all(r[k] == v for k, v in want.items()))


def link(v, t, label=None):
    t = int(t)
    return "[" + (label or showtime(t)) + f"](/frame/{v}/{t}.jpg)"


def times(v, src):
    ts = src.split() if isinstance(src, str) else src
    return "　".join(link(v, t) for t in ts) or "—"


def clean(s, lim=44):
    tr = str.maketrans("|[]()*\x60<>#\\", "｜［］（）＊｀＜＞＃＼")
    y = " ".join(str(s).translate(tr).split())
    return y if len(y) <= lim else y[: lim - 1] + "…"


def codeblock(lines):
    return "\x60\x60\x60bash\n" + lines.strip() + "\n\x60\x60\x60"


def matchrow(v):
    return next(z for z in read(ROOT / "audit/survey.json")["episodes"] if z["v"] == v)


def vlist():
    return [r for v in VERS for r in read(ROOT / f"enhanced/v{v}/chapters.json")]
