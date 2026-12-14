"""项目文档的只读网页（由 boundary_server.py 挂载）：把 docs/*.md 渲染成网页，不用下载文件。
  GET /docs            文档列表
  GET /docs/<文件名>   渲染单个 .md（只读，不写任何文件）
"""
import html, os, re
from urllib.parse import unquote

C = {}
CSS = """<style>
body{font:15px/1.75 system-ui,"Microsoft YaHei",sans-serif;max-width:1000px;margin:24px auto;padding:0 18px;color:#1d2330;background:#fff}
h1,h2{border-bottom:1px solid #dde1e8;padding-bottom:4px}h1{font-size:26px}h2{font-size:21px;margin-top:34px}h3{font-size:17px;margin-top:22px}
table{border-collapse:collapse;margin:10px 0;font-size:13.5px}td,th{border:1px solid #ccd;padding:4px 9px;vertical-align:top}th{background:#f0f2f6}
code{background:#f2f3f5;padding:1px 5px;border-radius:3px;font-size:13px}pre{background:#f6f7f9;padding:10px 12px;overflow:auto;border-radius:6px}pre code{background:none;padding:0}
blockquote{border-left:4px solid #c8cdd8;margin:8px 0;padding:2px 12px;color:#4a5160;background:#f8f9fb}a{color:#2f6fdb}hr{border:0;border-top:1px solid #dde1e8}
@media (prefers-color-scheme:dark){body{background:#14171d;color:#e6e8ee}th{background:#232834}td,th{border-color:#3a4150}code,pre{background:#232834}blockquote{background:#1b1f27;color:#b8bfcc}h1,h2,hr{border-color:#3a4150}}
</style>"""


def init(root):
    C["dir"] = os.path.join(root, "docs")


def inline(s):
    s = html.escape(s)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', s)
    return s


def md_to_html(text):
    out, lines, i = [], text.split("\n"), 0
    while i < len(lines):
        ln = lines[i]
        if ln.strip().startswith("```"):
            i += 1; buf = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                buf.append(lines[i]); i += 1
            out.append("<pre><code>" + html.escape("\n".join(buf)) + "</code></pre>"); i += 1; continue
        m = re.match(r"^(#{1,4})\s+(.*)$", ln)
        if m:
            n = len(m.group(1)); out.append(f"<h{n}>{inline(m.group(2))}</h{n}>"); i += 1; continue
        if re.match(r"^\s*---+\s*$", ln):
            out.append("<hr>"); i += 1; continue
        if ln.lstrip().startswith("|") and i + 1 < len(lines) and re.match(r"^\s*\|[\s:|-]+\|\s*$", lines[i + 1]):
            cells = lambda r: [c.strip() for c in r.strip().strip("|").split("|")]
            head = cells(ln); i += 2; rows = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                rows.append(cells(lines[i])); i += 1
            out.append("<table><tr>" + "".join(f"<th>{inline(c)}</th>" for c in head) + "</tr>" +
                       "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in rows) + "</table>")
            continue
        if re.match(r"^\s*([-*]|\d+\.)\s+", ln):
            ordered = bool(re.match(r"^\s*\d+\.", ln)); items = []
            while i < len(lines) and re.match(r"^\s*([-*]|\d+\.)\s+", lines[i]):
                items.append(re.sub(r"^\s*([-*]|\d+\.)\s+", "", lines[i])); i += 1
            tag = "ol" if ordered else "ul"
            out.append(f"<{tag}>" + "".join(f"<li>{inline(x)}</li>" for x in items) + f"</{tag}>"); continue
        if ln.startswith(">"):
            buf = []
            while i < len(lines) and lines[i].startswith(">"):
                buf.append(lines[i].lstrip("> ").rstrip()); i += 1
            out.append("<blockquote>" + "<br>".join(inline(b) for b in buf) + "</blockquote>"); continue
        if not ln.strip():
            i += 1; continue
        buf = []
        while i < len(lines) and lines[i].strip() and not re.match(r"^(#{1,4}\s|```|\s*([-*]|\d+\.)\s+|>|\s*\|)", lines[i]):
            buf.append(lines[i]); i += 1
        if not buf:
            buf = [lines[i]]; i += 1
        out.append("<p>" + "<br>".join(inline(b) for b in buf) + "</p>")
    return "\n".join(out)


def page(title, body):
    return f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title>{CSS}</head><body>{body}</body></html>'.encode("utf-8")


def handle_get(h, path):
    p = unquote(path)
    if p in ("/docs", "/docs/"):
        names = sorted(f for f in os.listdir(C["dir"]) if f.endswith(".md"))
        body = "<h1>项目文档</h1><ul>" + "".join(f'<li><a href="/docs/{html.escape(n)}">{html.escape(n)}</a></li>' for n in names) + "</ul>"
        h._send(page("项目文档", body), "text/html; charset=utf-8")
        return True
    m = re.fullmatch(r"/docs/([^/\\]+\.md)", p)
    if m and ".." not in m.group(1):
        f = os.path.join(C["dir"], m.group(1))
        if not os.path.isfile(f):
            h.send_error(404)
            return True
        h._send(page(m.group(1), '<p><a href="/docs">← 文档列表</a></p>' + md_to_html(open(f, encoding="utf-8").read())), "text/html; charset=utf-8")
        return True
    return False
