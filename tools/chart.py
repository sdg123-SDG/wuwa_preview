"""Draw paired nine-fold scores as a self-contained GitHub-safe SVG."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS = {
    "ocr": ("文字归类", "Macro-F1"),
    "theme": ("主题分类", "Macro-F1"),
    "boundary": ("章节边界", "F1 @ 10s"),
    "ref": ("人工章选图", "nDCG @ 3"),
    "web": ("自动章速览", "nDCG @ 3"),
}


def render(data):
    shapes = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1110" height="494" viewBox="0 0 1110 494" role="img">',
        '<title>九期留一验证，每格为主方案减 FLAML 的分数差</title>',
        '<rect width="1110" height="494" rx="18" fill="#0d1929"/>',
        '<g font-family="Segoe UI, Noto Sans CJK SC, Microsoft YaHei, sans-serif">',
    ]

    def label(x,y,value,size=16,color="#eff6ff",anchor="middle"):
        shapes.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}">{value}</text>')

    label(36,39,"WUWA     /     EPISODE STUDY                                      3.0   —   3.8",14,"#d9c398","start")
    label(35,82,"与 AutoML 相比，各期分数变化有多大？",28,anchor="start")
    label(1072,78,"青色为提高，橙色为下降",15,"#adbdcd","end")
    for j,v in enumerate(data["raw"]):
        label(245+84*j,127,v,17,"#cbdce8")
    label(1025,127,"九期均值",15,"#d9c398")
    for i,(key,(title,subtitle)) in enumerate(METRICS.items()):
        y=145+59*i
        label(36,y+21,title,18,anchor="start")
        label(36,y+42,subtitle,13,"#9cafc5","start")
        for j,(v,row) in enumerate(data["raw"].items()):
            a,b=row[key]
            diff=a-b
            tint="#47cbbc" if diff >= 0 else "#fc9763"
            x=245+84*j
            opacity=0.12+0.61*min(abs(diff)/.24,1)
            shapes.append(f'<rect x="{x-39}" y="{y}" rx="6" width="79" height="53" fill="{tint}" fill-opacity="{opacity:.3f}"><title>{v} {title}  {a:.4f} − {b:.4f}</title></rect>')
            label(x,y+33,f"{diff:+.3f}",16)
        label(1025,y+33,format(data["rows"][key]["diff"],"+.4f"),18,"#eddbb4")
    label(36,470,"按期配对，分数按 0–1 计。人工章固定章界。自动章使用预测区间，两种方法均展示 1,014 张图。",15,"#adbdcd","start")
    return "\n".join(shapes+["</g></svg>",""])


if __name__ == "__main__":
    stats = json.loads((ROOT/"results/paired.json").read_text(encoding="utf-8"))
    (ROOT/"docs/paired.svg").write_text(render(stats),encoding="utf-8")
