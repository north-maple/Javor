"""tests/test_eval.py — 自动评测模块单元测试。

不需要真实环境/渲染：用假环境与假策略覆盖解析、单回合抽取、聚合统计、
CSV/Markdown/JSON 产物、确定性校验与 GIF 录像。

运行方式::

    .venv\Scripts\python.exe tests/test_eval.py -v
    .venv\Scripts\python.exe -m unittest tests.test_eval -v
"""
from __future__ import annotations

import contextlib
import json
import random
import shutil
import sys
import unittest
import uuid
from pathlib import Path
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sweeper_rl.eval import evaluate as ev  # noqa: E402
from sweeper_rl.eval import metrics  # noqa: E402
from sweeper_rl.eval.metrics import EpisodeResult  # noqa: E402

MAPS_DIR = REPO_ROOT / "data" / "maps"
SELFTEST_ROOT = REPO_ROOT / "runs" / "_selftest"


@contextlib.contextmanager
def workspace_tmp():
    """在 runs/_selftest 下创建临时目录并在结束后清理。

    不用 tempfile.TemporaryDirectory：本机沙箱会拒绝写入 mkdtemp 创建的
    受限权限目录（PermissionError），而普通的 pathlib.mkdir 完全可用。
    """
    SELFTEST_ROOT.mkdir(parents=True, exist_ok=True)
    path = SELFTEST_ROOT / ("case_" + uuid.uuid4().hex[:10])
    path.mkdir(parents=True, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


# --------------------------------------------------------------------------
# 假环境 / 假策略
# --------------------------------------------------------------------------
class FakeState:
    """只提供评测需要的公开字段（模拟 EnvState）。"""

    def __init__(self) -> None:
        self.width = 8
        self.height = 6
        self.battery = 90.0
        self.battery_max = 100.0
        self.collisions = 2
        self.steps = 0
        self.returned_to_charger = False
        self.need_return = False
        self.total_dust = 10
        self.cleaned = 0
        self.charger = (1, 1)
        self.robot = (1, 1)
        self.obstacles = []
        self.walls = []

    @property
    def cleaned_ratio(self) -> float:
        return self.cleaned / float(self.total_dust) if self.total_dust else 0.0

    @property
    def dust_left(self) -> int:
        return self.total_dust - self.cleaned


class FakeEnv:
    """最小可用的 Gymnasium 风格环境，行为完全确定。"""

    def __init__(self, map_path=None, seed=None, render_mode=None, length=6):
        self.map_path = map_path
        self.render_mode = render_mode
        self.length = int(length)
        self.seed = seed
        self.t = 0
        self.closed = False
        self.state = FakeState()
        self.rng = random.Random(0 if seed is None else int(seed))

    def reset(self, seed=None):
        if seed is not None:
            self.seed = int(seed)
        self.rng = random.Random(0 if self.seed is None else int(self.seed))
        self.t = 0
        self.state = FakeState()
        return np.zeros(10, dtype=np.float32), {"policy_name": "fake"}

    def step(self, action):
        self.t += 1
        self.state.steps = self.t
        self.state.cleaned = min(self.state.total_dust, self.state.cleaned + 2)
        done = self.t >= self.length
        info = {
            "policy_name": "fake",
            "battery": self.state.battery,
            "battery_max": self.state.battery_max,
            "cleaned_ratio": self.state.cleaned_ratio,
            "dust_left": self.state.dust_left,
            "collisions": self.state.collisions,
            "steps": self.t,
            "need_return": False,
            "returned": False,
            "success": bool(done),
            "terminated_reason": "all_cleaned" if done else "",
        }
        reward = -0.5 - 0.1 * int(action)
        return np.zeros(10, dtype=np.float32), reward, done, False, info

    def render(self):
        value = (self.t * 17) % 256
        return np.full((48, 48, 3), value, dtype=np.uint8)

    def close(self):
        self.closed = True


class FakePolicy:
    """按种子确定动作的假策略。"""

    def __init__(self, name="fake", seed=0, n_actions=5):
        self.name = name
        self.seed = 0 if seed is None else int(seed)
        self.rng = random.Random(self.seed)
        self.n_actions = int(n_actions)
        self.calls = 0

    def reset(self):
        self.calls = 0
        self.rng = random.Random(self.seed)

    def act(self, obs, info=None):
        self.calls += 1
        return self.rng.randrange(self.n_actions)


def fake_env_factory(map_path, seed=None, render_mode=None):
    return FakeEnv(map_path, seed=seed, render_mode=render_mode, length=6)


def fake_policy_factory(name, env=None, seed=None, model_path=None):
    return FakePolicy(name=name, seed=0 if seed is None else int(seed))


def make_row(policy="random", map_name="practice_01", seed=0, ret=10.0,
             clean=0.8, collisions=1, steps=50, success=True,
             returned=False, battery=40.0, reason="max_steps"):
    return EpisodeResult(
        policy=policy,
        map=map_name,
        seed=seed,
        episode_return=ret,
        cleaned_ratio=clean,
        collisions=collisions,
        steps=steps,
        success=success,
        returned=returned,
        battery_left=battery,
        terminated_reason=reason,
    )


# --------------------------------------------------------------------------
# 参数解析
# --------------------------------------------------------------------------
class ParseTests(unittest.TestCase):
    def test_parse_seeds_range(self):
        self.assertEqual(ev.parse_seeds("0-2"), [0, 1, 2])
        self.assertEqual(ev.parse_seeds("3-1"), [3, 2, 1])

    def test_parse_seeds_list_and_dedup(self):
        self.assertEqual(ev.parse_seeds("0,3,7"), [0, 3, 7])
        self.assertEqual(ev.parse_seeds("0, 3,0,7"), [0, 3, 7])
        self.assertEqual(ev.parse_seeds("0-1,3"), [0, 1, 3])

    def test_parse_seeds_invalid(self):
        with self.assertRaises(ValueError):
            ev.parse_seeds("a-b")
        with self.assertRaises(ValueError):
            ev.parse_seeds("-1")

    def test_parse_policies(self):
        self.assertEqual(ev.parse_policies("random,rule"), ["random", "rule"])
        self.assertEqual(ev.parse_policies(" DQN , dqn "), ["dqn"])
        with self.assertRaises(ValueError):
            ev.parse_policies("bogus")
        with self.assertRaises(ValueError):
            ev.parse_policies("")

    def test_effective_seeds(self):
        self.assertEqual(ev.effective_seeds(None, 3), [0, 1, 2])
        self.assertEqual(ev.effective_seeds("0-4", 3), [0, 1, 2])
        self.assertEqual(ev.effective_seeds(None, None), list(range(20)))
        with self.assertRaises(ValueError):
            ev.effective_seeds(None, 0)

    def test_resolve_maps(self):
        maps = ev.resolve_maps("data/maps")
        names = [path.stem for path in maps]
        expected = sorted(path.stem for path in MAPS_DIR.glob("*.json"))
        self.assertEqual(names, expected)
        self.assertIn("practice_01", names)
        single = ev.resolve_maps(str(MAPS_DIR / "practice_02.json"))
        self.assertEqual([p.stem for p in single], ["practice_02"])
        with self.assertRaises(FileNotFoundError):
            ev.resolve_maps("data/maps/not_exists.json")


# --------------------------------------------------------------------------
# 统计与产物
# --------------------------------------------------------------------------
class MetricsTests(unittest.TestCase):
    def test_aggregate_mean_std(self):
        rows = [make_row(seed=0, ret=10.0), make_row(seed=1, ret=20.0)]
        entries = metrics.aggregate(rows, ("policy",))
        self.assertEqual(len(entries), 1)
        entry = entries[0]
        self.assertEqual(entry["count"], 2)
        self.assertAlmostEqual(entry["episode_return_mean"], 15.0)
        self.assertAlmostEqual(entry["episode_return_std"], 50 ** 0.5)
        self.assertEqual(entry["metrics"]["steps"]["mean"], 50.0)

    def test_markdown_contains_mean_pm_std(self):
        rows = [
            make_row(policy="random", ret=1.0),
            make_row(policy="random", ret=3.0, seed=1),
            make_row(policy="rule", ret=5.0),
        ]
        text = metrics.build_markdown_summary(rows, meta={"maps": ["practice_01"]})
        self.assertIn("±", text)
        self.assertIn("策略总体表现", text)
        self.assertIn("清洁率", text)
        self.assertIn("分地图表现", text)

    def test_csv_roundtrip(self):
        rows = [make_row(seed=1, ret=-12.5, clean=0.75), make_row(policy="rule")]
        with workspace_tmp() as tmp:
            path = Path(tmp) / "results.csv"
            written = metrics.write_csv(rows, path)
            self.assertTrue(written.exists())
            back = metrics.read_csv(written)
        self.assertEqual([row.to_row() for row in back], [row.to_row() for row in rows])

    def test_json_payload(self):
        rows = [make_row()]
        with workspace_tmp() as tmp:
            path = Path(tmp) / "summary.json"
            metrics.write_json(rows, path, meta={"maps": ["practice_01"]})
            data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(data["field_order"], list(metrics.CONTRACT_FIELDS))
        self.assertEqual(len(data["episodes"]), 1)
        self.assertEqual(data["meta"]["maps"], ["practice_01"])
        self.assertIn("by_policy", data["summary"])


# --------------------------------------------------------------------------
# 单回合与评测矩阵
# --------------------------------------------------------------------------
class EpisodeTests(unittest.TestCase):
    def test_run_episode_fields(self):
        env = FakeEnv(length=6)
        policy = FakePolicy(seed=3)
        row = ev.run_episode(env, policy, seed=3, policy_name="fake",
                             map_name="practice_01")
        self.assertEqual(row.policy, "fake")
        self.assertEqual(row.map, "practice_01")
        self.assertEqual(row.seed, 3)
        self.assertEqual(row.steps, 6)
        self.assertTrue(row.success)
        self.assertEqual(row.terminated_reason, "all_cleaned")
        self.assertAlmostEqual(row.battery_left, 90.0)
        self.assertEqual(row.collisions, 2)

    def test_run_episode_terminated_reason_fallback(self):
        env = FakeEnv(length=100)
        policy = FakePolicy(seed=0)
        row = ev.run_episode(env, policy, seed=0, policy_name="fake",
                             map_name="m", max_steps=3)
        self.assertEqual(row.steps, 3)
        self.assertEqual(row.terminated_reason, "step_limit")
        self.assertFalse(row.success)

    def test_run_matrix_row_count_and_files(self):
        maps = [MAPS_DIR / "practice_01.json", MAPS_DIR / "practice_02.json"]
        seeds = [0, 1]
        with workspace_tmp() as tmp:
            summary = ev.run_matrix(
                maps, ["random", "rule"], seeds,
                out_dir=Path(tmp) / "eval",
                env_factory=fake_env_factory,
                policy_factory=fake_policy_factory,
                check_determinism_flag=True,
                log=lambda message: None,
            )
            rows = summary["rows"]
            self.assertEqual(len(rows), 2 * 2 * 2)
            self.assertEqual(
                len({(r.policy, r.map, r.seed) for r in rows}), len(rows)
            )
            csv_path = Path(summary["csv"])
            md_path = Path(summary["markdown"])
            json_path = Path(summary["json"])
            self.assertTrue(csv_path.exists())
            self.assertTrue(md_path.exists())
            self.assertTrue(json_path.exists())
            lines = [line for line in csv_path.read_text(encoding="utf-8").splitlines() if line]
            self.assertEqual(len(lines), len(rows) + 1)
            markdown = md_path.read_text(encoding="utf-8")
            self.assertIn("±", markdown)
            self.assertIn("确定性校验", markdown)
            self.assertIn("通过", markdown)
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(len(payload["episodes"]), len(rows))
            det = summary["determinism"]
            self.assertTrue(det["identical"])
            self.assertTrue(det["matches_first_run"])

    def test_run_matrix_reproducible(self):
        maps = [MAPS_DIR / "practice_01.json"]
        with workspace_tmp() as tmp:
            first = ev.run_matrix(
                maps, ["random"], [0, 1],
                out_dir=Path(tmp) / "a",
                env_factory=fake_env_factory,
                policy_factory=fake_policy_factory,
                log=lambda message: None,
            )
            second = ev.run_matrix(
                maps, ["random"], [0, 1],
                out_dir=Path(tmp) / "b",
                env_factory=fake_env_factory,
                policy_factory=fake_policy_factory,
                log=lambda message: None,
            )
            left = [row.to_row() for row in metrics.read_csv(Path(first["csv"]))]
            right = [row.to_row() for row in metrics.read_csv(Path(second["csv"]))]
        self.assertEqual(left, right)
        self.assertEqual(len(left), 2)

    def test_run_matrix_skips_broken_policy(self):
        def broken_policy(name, env=None, seed=None, model_path=None):
            if name == "dqn":
                raise RuntimeError("模型缺失")
            return FakePolicy(name=name, seed=seed)

        with workspace_tmp() as tmp:
            summary = ev.run_matrix(
                [MAPS_DIR / "practice_01.json"], ["random", "dqn"], [0],
                out_dir=Path(tmp),
                env_factory=fake_env_factory,
                policy_factory=broken_policy,
                log=lambda message: None,
            )
        self.assertEqual(len(summary["rows"]), 1)
        self.assertIn("dqn", summary["skipped"])
        self.assertIn("模型缺失", summary["skipped"]["dqn"])

    def test_record_policy_gif(self):
        with workspace_tmp() as tmp:
            gif_path = Path(tmp) / "replays" / "fake.gif"
            info = ev.record_policy(
                "fake",
                fake_env_factory,
                fake_policy_factory,
                MAPS_DIR / "practice_01.json",
                "practice_01",
                0,
                gif_path,
                max_steps=6,
                fps=4,
                max_frames=8,
            )
            self.assertTrue(gif_path.exists())
            self.assertGreater(gif_path.stat().st_size, 0)
            self.assertGreaterEqual(info["frames"], 2)
            self.assertEqual(info["steps"], 6)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
class CliTests(unittest.TestCase):
    def test_main_with_fake_backends(self):
        with workspace_tmp() as tmp:
            with mock.patch.object(ev, "default_env_factory", fake_env_factory), \
                 mock.patch.object(ev, "default_policy_factory", fake_policy_factory):
                code = ev.main([
                    "--maps", "data/maps",
                    "--policies", "random,rule",
                    "--seeds", "0-1",
                    "--out", str(Path(tmp) / "eval"),
                    "--check-determinism",
                    "--quiet",
                ])
            self.assertEqual(code, 0)
            rows = metrics.read_csv(Path(tmp) / "eval" / "results.csv")
            n_maps = len(ev.resolve_maps("data/maps"))
            self.assertEqual(len(rows), 2 * n_maps * 2)
            payload = json.loads(
                (Path(tmp) / "eval" / "summary.json").read_text(encoding="utf-8")
            )
            self.assertTrue(payload["determinism"]["identical"])

    def test_main_invalid_args(self):
        with workspace_tmp() as tmp:
            code = ev.main(["--policies", "bogus", "--out", str(tmp), "--quiet"])
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
