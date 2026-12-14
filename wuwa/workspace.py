"""Materialize legacy on-disk interfaces inside isolated, disposable run directories."""

from pathlib import Path
import os
import shutil
import subprocess
import sys

from .contracts import (
    AV,
    KEYFRAMES,
    OCR,
    REPORT,
    ROOT,
    SITE,
    TIMELINE,
    VERSIONS,
    digest,
    read,
    require,
)


def mount(src: Path, dest: Path):
    if not src.exists():
        raise FileNotFoundError(src)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.symlink_to(src.absolute(), target_is_directory=src.is_dir())


def copy_code(src: Path, dest: Path):
    shutil.copytree(src, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))


def stage_experiment(src: Path, dest: Path):
    """Group modules by topic in Git, preserve the flat import namespace at run time."""
    dest.mkdir(parents=True, exist_ok=False)
    for path in sorted(src.rglob("*")):
        if not path.is_file() or path.suffix not in {".py", ".md", ".json", ".shell"}:
            continue
        output = dest / path.name
        require(not output.exists(), f"运行目录内模块重名 {path.name}")
        shutil.copyfile(path, output)


class Study:
    """Keep historical imports inside subprocesses and never run in the frozen research tree."""

    def __init__(self, work: Path, run: Path):
        self.work = work.resolve()
        self.frozen = self.work / "research"
        self.run = run.resolve()
        self.research = self.run / "research"
        self.research.mkdir(parents=True, exist_ok=False)
        mount(self.work / "data", self.run / "data")
        mount(self.work / "models", self.run / "models")
        mount(ROOT / "experiments/shared", self.run / "src")

    def execute(self, path: Path, *args):
        print("→", path.relative_to(self.run), *args, flush=True)
        env = dict(
            os.environ,
            PYTHONHASHSEED="2026",
            PYTHONDONTWRITEBYTECODE="1",
            WUWA_PURE="1",
            OMP_NUM_THREADS="2",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            NUMEXPR_NUM_THREADS="1",
        )
        for key in ("PYTHONOPTIMIZE", "WUWA_INFER_ONLY", "PYTHONPATH"):
            env.pop(key, None)
        subprocess.run([sys.executable, "-u", str(path), *args], cwd=self.run, env=env, check=True)

    def stage_models(self, fresh_keyframes=False):
        for src, name in [
            ("inputs/av", AV),
            ("inputs/ocr", OCR),
            ("timeline", TIMELINE),
            ("keyframes", KEYFRAMES),
            ("automl", REPORT + "/bench"),
        ]:
            stage = stage_experiment if name in (TIMELINE, KEYFRAMES) else copy_code
            stage(ROOT / "experiments" / src, self.research / name)
        for rel in (
            AV + "/prepared",
            OCR + "/pairing/seconds",
            OCR + "/pairing/asrf",
            OCR + "/refine/heldout_predictions.json",
        ):
            mount(self.frozen / rel, self.research / rel)
        # Keep feature caches available for replay. Never link a top-level output folder for training.
        for name in [TIMELINE] if fresh_keyframes else [TIMELINE, KEYFRAMES]:
            for src in (self.frozen / name).iterdir():
                dest = self.research / name / src.name
                if (
                    src.is_dir()
                    and src.name not in {"replications", "verification", "logs", "__pycache__"}
                    and not dest.exists()
                ):
                    mount(src, dest)
        deps = self.frozen / REPORT / "deps"
        if deps.exists():
            mount(deps, self.research / REPORT / "deps")

    def rescore(self):
        self.stage_models()
        bench = self.research / REPORT / "bench"
        source = self.frozen / REPORT / "bench"
        mount(source / "A36", bench / "A36")
        mount(self.frozen / SITE / "first", self.research / SITE / "first")
        for module in ("eda", "aggregate", "auto_images", "paired", "channels", "joins"):
            self.execute(bench / (module + ".py"))
        for name in (
            "paired.json",
            "joins.json",
            "channel_audit.json",
            "flaml.json",
            "flaml_images.json",
            "eda.json",
        ):
            require(read(bench / name) == read(source / name), f"复算不符 {name}")
        require(
            read(bench / "paired.json") == read(ROOT / "results/paired.json"), "仓库分数与复算不符"
        )
        for name in ("flaml_folds.csv", "flaml_configs.csv", "channel_audit.csv", "joins.csv"):
            require(digest(bench / name) == digest(source / name), f"明细不符 {name}")

    def rebuild_site(self):
        mount(self.work / "说明.md", self.run / "说明.md")
        for rel in (TIMELINE + "/deliver", KEYFRAMES + "/ordered"):
            mount(self.frozen / rel, self.research / rel)
        stage = self.research / SITE
        copy_code(ROOT / "site/engine", stage)
        cache = stage / "cache"
        cache.mkdir()
        # Numeric font-template matches are the only precomputed site features.
        source = self.frozen / SITE
        for name in ("font_votes", "gap_votes", "role_votes", "gap_topology", "topology"):
            shutil.copyfile(source / "cache" / (name + ".json"), cache / (name + ".json"))
        for module in ("shared", "lines", "motion", "reread", "isolate", "gifts"):
            self.execute(stage / (module + ".py"))
        self.execute(stage / "generate.py", "--out", "first", "--freeze")
        for v in VERSIONS:
            for filename in ("digest.json", "edition.json", "trace.json"):
                a = read(stage / "first" / v / filename)
                b = read(source / "first" / v / filename)
                if filename == "trace.json":
                    # Reformatting the Python sources changes the recorded engine hash.
                    a.pop("engine")
                    b.pop("engine")
                require(a == b, f"{v} {filename} 与原输出不同")
        return stage / "first"
