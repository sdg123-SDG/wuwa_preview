"""Public contract, reproducibility and failure-path checks. No model or media files needed."""

import ast
from graphlib import TopologicalSorter
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from wuwa.contracts import Fold, ROOT, VERSIONS, check_chapters
from wuwa.publish import publish, script_json
from wuwa.results import verify_results
from wuwa.workspace import stage_experiment
from experiments.shared.kf_api import candidates


class PipelineTests(TestCase):
    def test_all_folds(self):
        for v in VERSIONS:
            fold = Fold.for_test(v)
            self.assertEqual(len(fold.train), 7)
            self.assertTrue({fold.test, fold.valid}.isdisjoint(fold.train))
        self.assertEqual(Fold.for_test("3.8").valid, "3.0")

    def test_forbidden_training_episodes(self):
        fold = Fold.for_test("3.0")
        a = dict(train=fold.train, valid=fold.valid, test=fold.test)
        b = dict(train=fold.train, validation=fold.valid, episode=fold.test)
        fold.check(a, b)
        with self.assertRaises(ValueError):
            fold.check(a, dict(b, train=(*fold.train[1:], fold.test)))

    def test_chapter_intervals(self):
        a = dict(index=1, start=0, end_exclusive=5, topic="活动")
        b = dict(a, seconds=[0, 4])
        c = dict(id=1, start=0, end=5, topic=a["topic"], frames=[0, 4], facts=[{"t": 4}])
        self.assertEqual(check_chapters(5, [a], [b], [c]), 2)
        for frames in ([1, 1], [5], [-1], [], [0, 1, 2, 3]):
            with self.assertRaises(ValueError):
                check_chapters(5, [a], [dict(b, seconds=frames)], [dict(c, frames=frames)])
        with self.assertRaises(ValueError):
            check_chapters(5, [a], [b], [dict(c, facts=[{"t": 5}])])
        with self.assertRaises(ValueError):
            check_chapters(5, [a], [b], [])

    def test_sampling(self):
        ph = {t: "ffffffffffffffff" if t % 2 else "0000000000000000" for t in range(100)}
        sample = candidates(5, 100, 100, ph)
        self.assertEqual(len(sample), 36)
        self.assertEqual((sample[0][0], sample[-1][0]), (5, 99))
        self.assertEqual(candidates(5, 6, 8, {}), [(5, "均")])

    def test_script_injection(self):
        data = {"text": "</script>\u2028甲\u2029"}
        self.assertNotIn("<", script_json(data))
        self.assertEqual(json.loads(script_json(data)), data)

    def test_publish_keeps_previous_output(self):
        with TemporaryDirectory() as temp:
            home = Path(temp)
            dest = home / "archive.html"
            dest.write_bytes(b"original")
            with self.assertRaises(FileExistsError):
                publish(home, dest)
            self.assertEqual(dest.read_bytes(), b"original")
            with patch("wuwa.publish.chunks", side_effect=ValueError("corrupt")):
                with self.assertRaises(ValueError):
                    publish(home, home / "missing.html")
            self.assertEqual(list(home.iterdir()), [dest])

    def test_scores(self):
        summary = verify_results()
        self.assertEqual(summary["equal_both"], [232, 187])
        self.assertEqual(round(summary["web"]["main"], 4), 0.3493)

    def test_edited_scores(self):
        with TemporaryDirectory() as temp:
            target = Path(temp) / "results"
            shutil.copytree(ROOT / "results", target)
            path = target / "paired.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            data["raw"]["3.0"]["theme"][0] = -1
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_results(target)

    def test_stage_collisions(self):
        with TemporaryDirectory() as temp:
            home = Path(temp)
            for folder in ("a", "b"):
                d = home / "code" / folder
                d.mkdir(parents=True)
                (d / "same.py").touch()
            with self.assertRaises(ValueError):
                stage_experiment(home / "code", home / "target")

    def test_stage_graph(self):
        with TemporaryDirectory() as temp:
            target = Path(temp) / "models"
            stage_experiment(ROOT / "experiments/keyframes", target)
            tree = ast.parse((target / "run3.py").read_text(encoding="utf-8"))
            stages = next(
                ast.literal_eval(node.value)
                for node in tree.body
                if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "STAGES"
            )
            graph = {name: deps.split() for name, deps, _, _ in stages}
            self.assertEqual(len(stages), 45)
            self.assertEqual(len(graph), len(stages))
            self.assertEqual(set(TopologicalSorter(graph).static_order()), set(graph))
            for _, _, _, commands in stages:
                for command in commands:
                    self.assertTrue((target / command.split()[0]).is_file(), command)
