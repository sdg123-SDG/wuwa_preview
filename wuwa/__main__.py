"""Run from a source checkout with python -m wuwa."""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import subprocess
import sys

from .audit import audit
from .contracts import ROOT, VERSIONS, TIMELINE, KEYFRAMES, REPORT, require
from .publish import publish
from .results import show
from .workspace import Study


def main():
    parser = ArgumentParser(description="《鸣潮》前瞻分析与图文速览")
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path(os.getenv("WUWA_HOME", ROOT.parent)),
        help="包含 data、models 和 research 的目录",
    )
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("results", help="用公开逐期表复算九期指标，不需要原始数据")
    sub.add_parser("audit", help="核对原始数据、预测、报告和前端重排")
    sub.add_parser("rescore", help="从存档预测重新评分，核对六项统计任务")
    sub.add_parser("smoke", help="检查训练计划、导入核心模型并重建候选集")
    build = sub.add_parser("site", help="打包离线网页，或从预测和原帧重算后打包")
    build.add_argument("output", type=Path)
    build.add_argument("--episode", choices=VERSIONS)
    build.add_argument("--rebuild", action="store_true")
    train = sub.add_parser("train", help="在新目录中复训指定实验")
    train.add_argument("target", choices=("timeline", "keyframes", "automl"))
    train.add_argument("directory", type=Path)
    train.add_argument("--slots", type=int, default=32)
    args = parser.parse_args()
    if args.action == "results":
        show()
        return
    work = args.workspace.resolve()
    require((work / "research").is_dir(), "缺少研究工作区。无数据时请使用 python -m wuwa results")
    if args.action == "audit":
        audit(work)
        return
    if args.action == "train":
        require(args.slots >= 26 or args.target != "keyframes", "实验三至少需要 26 个调度槽位")
        output = args.directory.resolve()
        require(
            not any(output.is_relative_to(work / d) for d in ("research", "data", "models")),
            "训练目录应独立于原始数据和归档",
        )
        output.mkdir(parents=True, exist_ok=False)
        study = Study(work, output)
        study.stage_models(fresh_keyframes=args.target == "keyframes")
        if args.target == "timeline":
            study.execute(study.research / TIMELINE / "reproduce.py", "train", "replay")
        elif args.target == "keyframes":
            study.execute(study.research / KEYFRAMES / "run3.py", "--slots", str(args.slots))
            study.execute(study.research / KEYFRAMES / "supplement3.py")
        else:
            path = study.research / REPORT / "bench/automl.py"
            for v in VERSIONS:
                for task in ("ocr", "topic", "boundary", "rank"):
                    study.execute(path, task, v, "--iters", "36", "--run", "A36")
            study.execute(path.with_name("aggregate.py"))
        return
    with TemporaryDirectory(prefix="wuwa-") as folder:
        if args.action == "site":
            if args.output.exists():
                raise FileExistsError(args.output)
            source = Study(work, Path(folder)).rebuild_site() if args.rebuild else None
            selected = [args.episode] if args.episode else VERSIONS
            print(publish(work, args.output, selected, source), args.output)
            return
        study = Study(work, Path(folder))
        if args.action == "rescore":
            study.rescore()
            print("预测复算和原始统计一致")
        elif args.action == "smoke":
            study.stage_models(fresh_keyframes=True)
            t, k = study.research / TIMELINE, study.research / KEYFRAMES
            study.execute(t / "reproduce.py", "plan")
            study.execute(t / "deep.py", "--help")
            study.execute(k / "run3.py", "--list")
            study.execute(k / "audit3.py")
            study.execute(k / "metrics3.py")
            print("训练入口与候选集核验通过")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        sys.exit(f"运行失败，{error}")
