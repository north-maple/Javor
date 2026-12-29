"""SweeperEnv / Grid / 地图解析的核心单元测试。

运行：
    .venv/Scripts/python.exe -m unittest tests.test_env -v
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sweeper_rl import config
from sweeper_rl.env import SweeperEnv
from sweeper_rl.maps import (
    MapSpec,
    MapValidationError,
    list_maps,
    load_map,
    make_random_map,
    save_map,
    validate_map,
)
from sweeper_rl.obs import decode_observation, encode_observation

REPO_ROOT = Path(__file__).resolve().parent.parent
TMP_DIR = REPO_ROOT / "_tmp"


def make_spec(rows, *, name="test", battery=100, max_steps=100, obstacles=None):
    """用字符行构造地图（默认 6 行图例）。"""
    return MapSpec.from_cells(name, rows, obstacles=obstacles,
                              battery=battery, max_steps=max_steps)


def make_env(rows, *, battery=100, max_steps=100, obstacles=None, seed=0,
             env_config=None, render_mode=None):
    spec = make_spec(rows, battery=battery, max_steps=max_steps, obstacles=obstacles)
    return SweeperEnv(map_spec=spec, config=env_config, seed=seed,
                      render_mode=render_mode)


# 常用测试地图
BASIC = [
    "#######",
    "#R....#",
    "#..D..#",
    "#....C#",
    "#######",
]

ONE_DUST = [
    "#####",
    "#RD.#",
    "#..C#",
    "#####",
]


class MapTests(unittest.TestCase):
    def test_valid_map_passes(self):
        spec = make_spec(BASIC)
        self.assertEqual(validate_map(spec), [])
        self.assertEqual(spec.robot_start(), (1, 1))
        self.assertEqual(spec.charger_pos(), (5, 3))
        layers = spec.layers()
        self.assertTrue(layers.walls[0, 0])
        self.assertTrue(layers.dust[2, 3])
        self.assertEqual(layers.robot, (1, 1))
        self.assertEqual(layers.charger, (5, 3))

    def test_dimension_mismatch(self):
        rows = [row for row in BASIC]
        rows[1] = rows[1][:-1]
        errors = validate_map(make_spec(rows))
        self.assertTrue(any("长度" in e for e in errors), errors)

    def test_row_count_mismatch(self):
        spec = make_spec(BASIC)
        spec.cells = spec.cells[:-1]
        errors = validate_map(spec)
        self.assertTrue(any("行数" in e for e in errors), errors)

    def test_missing_robot_and_charger(self):
        no_robot = [row.replace("R", ".") for row in BASIC]
        self.assertTrue(any("机器人" in e for e in validate_map(make_spec(no_robot))))
        no_charger = [row.replace("C", ".") for row in BASIC]
        self.assertTrue(any("充电座" in e for e in validate_map(make_spec(no_charger))))

    def test_duplicate_robot(self):
        rows = [row for row in BASIC]
        rows[1] = rows[1][:3] + "R" + rows[1][4:]
        errors = validate_map(make_spec(rows))
        self.assertTrue(any("恰好一个机器人" in e for e in errors), errors)

    def test_no_dust(self):
        rows = [row.replace("D", ".") for row in BASIC]
        errors = validate_map(make_spec(rows))
        self.assertTrue(any("灰尘" in e for e in errors), errors)

    def test_border_must_be_wall(self):
        rows = [row for row in BASIC]
        rows[0] = "." + rows[0][1:]
        errors = validate_map(make_spec(rows))
        self.assertTrue(any("最外圈" in e for e in errors), errors)

    def test_bad_legend_role(self):
        spec = make_spec(BASIC)
        spec.legend["#"] = "lava"
        errors = validate_map(spec)
        self.assertTrue(any("非法" in e for e in errors), errors)

    def test_obstacle_out_of_bounds_and_on_wall(self):
        spec = make_spec(BASIC, obstacles=[{"pos": [99, 1], "direction": [1, 0]}])
        self.assertTrue(any("越界" in e for e in validate_map(spec)))
        spec = make_spec(BASIC, obstacles=[{"pos": [0, 1], "direction": [1, 0]}])
        self.assertTrue(any("墙" in e for e in validate_map(spec)))

    def test_raise_on_error(self):
        rows = [row.replace("D", ".") for row in BASIC]
        spec = make_spec(rows)
        with self.assertRaises(MapValidationError):
            validate_map(spec, raise_on_error=True)
        with self.assertRaises(MapValidationError):
            SweeperEnv(map_spec=spec)

    def test_load_missing_and_invalid_json(self):
        with self.assertRaises(FileNotFoundError):
            load_map(TMP_DIR / "does_not_exist.json")
        TMP_DIR.mkdir(exist_ok=True)
        bad = TMP_DIR / "bad_map.json"
        bad.write_text("{not json", encoding="utf-8")
        with self.assertRaises(MapValidationError):
            load_map(bad)
        bad.unlink(missing_ok=True)

    def test_save_load_roundtrip(self):
        TMP_DIR.mkdir(exist_ok=True)
        spec = make_spec(BASIC, battery=77, max_steps=55,
                         obstacles=[{"pos": [4, 2], "direction": [0, 1],
                                     "speed": 2, "mode": "random"}])
        path = TMP_DIR / "roundtrip_map.json"
        try:
            save_map(spec, path)
            loaded = load_map(path)
            self.assertEqual(loaded.to_dict(), spec.to_dict())
            self.assertIn(path, list_maps(TMP_DIR))
            self.assertEqual(loaded.battery, 77)
            self.assertEqual(loaded.max_steps, 55)
            self.assertEqual(loaded.obstacles[0].mode, "random")
        finally:
            path.unlink(missing_ok=True)

    def test_make_random_map_deterministic(self):
        a = make_random_map(width=10, height=8, dust_density=0.2,
                            n_obstacles=3, seed=123)
        b = make_random_map(width=10, height=8, dust_density=0.2,
                            n_obstacles=3, seed=123)
        c = make_random_map(width=10, height=8, dust_density=0.2,
                            n_obstacles=3, seed=124)
        self.assertEqual(a.to_dict(), b.to_dict())
        self.assertNotEqual(a.to_dict(), c.to_dict())
        self.assertEqual(validate_map(a), [])
        self.assertEqual(len(a.obstacles), 3)
        self.assertTrue(any("D" in row for row in a.cells))

    def test_map_file_fields(self):
        path = REPO_ROOT / "data" / "maps" / "practice_01.json"
        if not path.is_file():
            self.skipTest("practice_01.json 不存在")
        spec = load_map(path)
        self.assertEqual((spec.width, spec.height), (14, 10))
        self.assertEqual(spec.battery, 100)
        self.assertEqual(spec.max_steps, 320)
        self.assertEqual(len(spec.obstacles), 2)


class GridAndObservationTests(unittest.TestCase):
    def test_observation_shape_and_range(self):
        env = make_env(BASIC)
        obs, info = env.reset(seed=0)
        self.assertEqual(obs.shape, (config.OBS_DIM,))
        self.assertEqual(obs.dtype, np.float32)
        self.assertTrue(np.isfinite(obs).all())
        self.assertGreaterEqual(float(obs.min()), -1.0)
        self.assertLessEqual(float(obs.max()), 1.0)
        self.assertEqual(env.observation_space.shape, (config.OBS_DIM,))
        self.assertEqual(env.action_space.n, 5)
        for key in ("policy_name", "battery", "battery_max", "cleaned_ratio",
                    "dust_left", "collisions", "steps", "need_return",
                    "returned", "success", "terminated_reason"):
            self.assertIn(key, info)

    def test_observation_semantics(self):
        rows = [
            "#######",
            "#R.C..#",
            "#.D...#",
            "#######",
        ]
        env = make_env(rows)
        obs, _ = env.reset(seed=0)
        decoded = decode_observation(obs)
        wall = decoded["channels"]["wall"]
        # 机器人 (1,1)，视野中心是机器人；上方 (1,0) 是墙，正中心不是墙
        self.assertEqual(int(wall[2, 2]), 0)
        self.assertEqual(int(wall[1, 2]), 1)
        self.assertGreater(int(decoded["channels"]["out_of_bounds"].sum()), 0)
        self.assertEqual(int(decoded["channels"]["dust"].sum()), 1)
        self.assertEqual(int(decoded["channels"]["charger"].sum()), 1)
        scalars = decoded["scalars"]
        self.assertAlmostEqual(scalars["battery_ratio"], 1.0)
        self.assertAlmostEqual(scalars["cleaned_ratio"], 0.0)
        self.assertAlmostEqual(scalars["dust_ratio"], 1.0)
        self.assertAlmostEqual(scalars["robot_x"], 1 / 6)
        self.assertAlmostEqual(scalars["robot_y"], 1 / 3)
        self.assertAlmostEqual(scalars["charger_dx"], 2 / 6)
        self.assertAlmostEqual(scalars["charger_dy"], 0.0)

    def test_encode_observation_matches_env(self):
        env = make_env(BASIC)
        env.reset(seed=3)
        self.assertTrue(np.array_equal(encode_observation(env),
                                       encode_observation(env.state)))

    def test_obstacles_never_overlap_robot_or_each_other(self):
        spec = make_spec(
            ["##########",
             "#R.......#",
             "#........#",
             "#...D...C#",
             "##########"],
            obstacles=[
                {"pos": [4, 1], "direction": [1, 0], "speed": 1, "mode": "patrol"},
                {"pos": [6, 2], "direction": [0, 1], "speed": 2, "mode": "random"},
            ],
        )
        env = SweeperEnv(map_spec=spec, seed=5)
        env.reset(seed=5)
        rng = np.random.default_rng(0)
        for _ in range(150):
            if env.state.done:
                break
            env.step(int(rng.integers(0, 5)))
            positions = env.state.obstacle_positions()
            self.assertNotIn(env.state.robot, positions)
            self.assertEqual(len(positions), len(set(positions)))


class EnvironmentDynamicsTests(unittest.TestCase):
    def test_reset_bitwise_deterministic(self):
        spec = make_spec(
            ["##########",
             "#R.......#",
             "#...D...C#",
             "##########"],
            obstacles=[{"pos": [5, 1], "direction": [1, 0],
                        "speed": 1, "mode": "random"}],
        )
        env1 = SweeperEnv(map_spec=spec, seed=11)
        env2 = SweeperEnv(map_spec=spec, seed=11)
        obs1, info1 = env1.reset(seed=11)
        obs2, info2 = env2.reset(seed=11)
        self.assertTrue(np.array_equal(obs1, obs2))
        self.assertEqual(info1, info2)
        self.assertTrue(np.array_equal(env1.state.walls, env2.state.walls))
        self.assertTrue(np.array_equal(env1.state.dust, env2.state.dust))
        self.assertEqual(env1.state.robot, env2.state.robot)
        self.assertEqual(env1.state.obstacle_positions(), env2.state.obstacle_positions())

        actions = [1, 3, 2, 0, 4, 3, 3, 1, 4, 2] * 8
        for action in actions:
            if env1.state.done or env2.state.done:
                break
            o1, r1, t1, tr1, i1 = env1.step(action)
            o2, r2, t2, tr2, i2 = env2.step(action)
            self.assertTrue(np.array_equal(o1, o2))
            self.assertEqual((r1, t1, tr1), (r2, t2, tr2))
            self.assertEqual(i1, i2)
            # 障碍轨迹也必须完全一致
            self.assertEqual(env1.state.obstacle_positions(),
                             env2.state.obstacle_positions())

    def test_wall_collision_penalty(self):
        env = make_env(BASIC)
        env.reset(seed=0)
        battery_before = env.state.battery
        obs, reward, terminated, truncated, info = env.step(config.ACTION_UP)
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info["collisions"], 1)
        self.assertEqual(env.state.robot, (1, 1))
        self.assertAlmostEqual(reward, -0.05 - 2.0)
        self.assertAlmostEqual(env.state.battery, battery_before - 1.0)

    def test_move_cost_and_clean_reward(self):
        env = make_env(ONE_DUST)
        env.reset(seed=0)
        _, r_move, _, _, _ = env.step(config.ACTION_RIGHT)
        self.assertAlmostEqual(r_move, -0.05)
        self.assertAlmostEqual(env.state.battery, 99.0)
        self.assertEqual(env.state.robot, (2, 1))
        _, r_clean, terminated, truncated, info = env.step(config.ACTION_CLEAN)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertTrue(info["success"])
        self.assertEqual(info["terminated_reason"], "all_cleaned")
        self.assertEqual(info["dust_left"], 0)
        self.assertAlmostEqual(env.state.battery, 98.0)
        self.assertAlmostEqual(r_clean, -0.05 + 10.0 + 20.0)

    def test_clean_empty_cell_penalty(self):
        env = make_env(BASIC)
        env.reset(seed=0)
        _, reward, _, _, info = env.step(config.ACTION_CLEAN)
        self.assertAlmostEqual(reward, -0.05 - 0.5)
        self.assertEqual(info["dust_left"], 1)
        self.assertAlmostEqual(env.state.battery, 99.0)

    def test_invalid_action_penalty(self):
        env = make_env(BASIC)
        env.reset(seed=0)
        _, reward, terminated, truncated, _ = env.step(99)
        self.assertAlmostEqual(reward, -1.0)
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertEqual(env.state.steps, 1)
        self.assertEqual(env.state.robot, (1, 1))

    def test_battery_depleted_terminates(self):
        env = make_env(["#######", "#R....#", "#..D.C#", "#######"],
                       battery=2, max_steps=50)
        env.reset(seed=0)
        env.step(config.ACTION_RIGHT)
        self.assertFalse(env.state.done)
        _, reward, terminated, truncated, info = env.step(config.ACTION_RIGHT)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info["terminated_reason"], "battery_depleted")
        self.assertLessEqual(env.state.battery, 0.0)
        self.assertAlmostEqual(reward, -0.05 - 20.0)

    def test_max_steps_truncates(self):
        env = make_env(BASIC, max_steps=3)
        env.reset(seed=0)
        env.step(config.ACTION_RIGHT)
        env.step(config.ACTION_RIGHT)
        _, _, terminated, truncated, info = env.step(config.ACTION_RIGHT)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info["terminated_reason"], "max_steps")
        self.assertTrue(env.state.done)

    def test_explicit_config_max_steps_overrides_map(self):
        # 地图 JSON 的 max_steps 是默认值，显式非默认 EnvConfig 应覆盖它。
        env = make_env(BASIC, max_steps=3, env_config=config.EnvConfig(max_steps=7))
        self.assertEqual(env.max_steps, 7)
        self.assertEqual(env.reset(seed=0)[1]["max_steps"], 7)

        # 未显式覆盖时仍以地图 max_steps 为准。
        env = make_env(BASIC, max_steps=3, env_config=config.EnvConfig())
        self.assertEqual(env.max_steps, 3)

    def test_charging_on_charger(self):
        env = make_env(["#####", "#R.C#", "#.D.#", "#####"], battery=100)
        env.reset(seed=0)
        env.step(config.ACTION_RIGHT)   # (2,1) 电池 99
        _, _, _, _, _ = env.step(config.ACTION_RIGHT)  # 进入充电座
        self.assertEqual(env.state.robot, (3, 1))
        self.assertEqual(env.state.charger, (3, 1))
        self.assertAlmostEqual(env.state.battery, 100.0)

    def test_low_battery_return_terminates(self):
        rows = [
            "############",
            "#R.......C.#",
            "#D.........#",
            "############",
        ]
        env = make_env(rows, battery=10, max_steps=30,
                       env_config={"charge_rate": 5.0,
                                   "low_battery_threshold": 0.35})
        env.reset(seed=0)
        for _ in range(7):
            env.step(config.ACTION_RIGHT)
        self.assertTrue(env.state.need_return)
        self.assertFalse(env.state.done)
        env.step(config.ACTION_RIGHT)  # 进入充电座
        _, reward, terminated, truncated, info = env.step(config.ACTION_CLEAN)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertTrue(info["returned"])
        self.assertFalse(info["success"])
        self.assertEqual(info["terminated_reason"], "returned_to_charger")
        self.assertAlmostEqual(env.state.battery, env.state.battery_max)
        self.assertGreater(reward, 0.0)

    def test_all_cleaned_success(self):
        env = make_env(["#####", "#RD.#", "#..C#", "#####"])
        env.reset(seed=0)
        env.step(config.ACTION_RIGHT)
        _, _, terminated, _, info = env.step(config.ACTION_CLEAN)
        self.assertTrue(terminated)
        self.assertTrue(info["success"])
        self.assertEqual(info["cleaned_ratio"], 1.0)
        # 终止后继续 step 不应改变状态
        robot = env.state.robot
        steps = env.state.steps
        _, reward, terminated2, _, info2 = env.step(config.ACTION_LEFT)
        self.assertEqual(reward, 0.0)
        self.assertTrue(terminated2)
        self.assertEqual(env.state.robot, robot)
        self.assertEqual(env.state.steps, steps)
        self.assertEqual(info2["terminated_reason"], "all_cleaned")

    def test_state_properties(self):
        env = make_env(BASIC)
        env.reset(seed=0)
        state = env.state
        self.assertEqual((state.width, state.height), (7, 5))
        self.assertEqual(state.total_dust, 1)
        self.assertAlmostEqual(state.cleaned_ratio, 0.0)
        self.assertAlmostEqual(state.battery_ratio, 1.0)
        self.assertEqual(state.dust_left, 1)
        self.assertEqual(state.policy_name, "manual")
        env.policy_name = "random"
        self.assertEqual(env.state.policy_name, "random")

    def test_render_rgb_array_and_close(self):
        env = make_env(BASIC, render_mode="rgb_array")
        env.reset(seed=0)
        frame = env.render()
        self.assertIsInstance(frame, np.ndarray)
        self.assertEqual(frame.ndim, 3)
        self.assertEqual(frame.shape[2], 3)
        self.assertGreater(frame.shape[0], 0)
        self.assertGreater(frame.shape[1], 0)
        self.assertEqual(frame.dtype, np.uint8)
        env.close()
        # 默认 render_mode=None 时 render 返回 None
        env2 = make_env(BASIC)
        env2.reset(seed=0)
        self.assertIsNone(env2.render())
        env2.close()


class RandomPolicySmokeTest(unittest.TestCase):
    def test_practice_01_random_actions_300_steps(self):
        path = REPO_ROOT / "data" / "maps" / "practice_01.json"
        if not path.is_file():
            self.skipTest("practice_01.json 不存在")
        env = SweeperEnv(json_path=path, seed=2024)
        obs, info = env.reset(seed=2024)
        rng = np.random.default_rng(2024)
        total_reward = 0.0
        for _ in range(300):
            if env.state.done:
                break
            obs, reward, terminated, truncated, info = env.step(int(rng.integers(0, 5)))
            total_reward += reward
            self.assertEqual(obs.shape, (config.OBS_DIM,))
            self.assertFalse(np.isnan(obs).any())
            if terminated or truncated:
                break
        self.assertGreater(env.state.steps, 0)
        self.assertIsInstance(total_reward, float)
        self.assertEqual(env.state.done, terminated or truncated)


if __name__ == "__main__":
    unittest.main()
