r"""逐项验证环境规则（T7 测试记录用）。

运行：SDL_VIDEODRIVER=dummy PYTHONPATH=. .venv\Scripts\python.exe runs/_selftest/verify_rules.py
输出：每条规则一行「PASS/FAIL + 实测值」，末尾打印汇总计数。
"""
from __future__ import annotations

import sys
import traceback
from typing import Callable, List, Tuple

import numpy as np

from sweeper_rl import config
from sweeper_rl.config import EnvConfig, RewardConfig
from sweeper_rl.env import SweeperEnv
from sweeper_rl.maps import MapSpec, MapValidationError, load_map, make_random_map, validate_map
from sweeper_rl.policies import make_policy

RESULTS: List[Tuple[str, bool, str]] = []


def check(name: str, fn: Callable[[], str]) -> None:
    try:
        detail = fn()
        RESULTS.append((name, True, detail))
        print(f"[PASS] {name}: {detail}")
    except AssertionError as exc:
        RESULTS.append((name, False, str(exc)))
        print(f"[FAIL] {name}: {exc}")
    except Exception as exc:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(exc).__name__}: {exc}"))
        print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
        traceback.print_exc()


UNIT_MAP = {
    "name": "unit_rules",
    "width": 6,
    "height": 5,
    "legend": {"#": "wall", ".": "floor", "D": "dust", "C": "charger", "R": "robot", "O": "obstacle"},
    "cells": ["######", "#R..D#", "#....#", "#C..D#", "######"],
    "obstacles": [],
    "battery": 100,
    "max_steps": 120,
}

ONE_DUST_MAP = {
    "name": "unit_one_dust",
    "width": 5,
    "height": 4,
    "legend": {"#": "wall", ".": "floor", "D": "dust", "C": "charger", "R": "robot", "O": "obstacle"},
    "cells": ["#####", "#RD.#", "#..C#", "#####"],
    "obstacles": [],
    "battery": 100,
    "max_steps": 50,
}


def make_env(json_map=None, spec=None, **kwargs) -> SweeperEnv:
    if json_map is not None:
        return SweeperEnv(map_spec=json_map, **kwargs)
    if spec is not None:
        return SweeperEnv(map_spec=spec, **kwargs)
    return SweeperEnv(json_path="data/maps/practice_01.json", **kwargs)


def approx(a, b, tol=1e-9):
    assert abs(float(a) - float(b)) <= tol, f"期望 {b}，实际 {a}"


# ---------------------------------------------------------------- 规则检查
def rule_observation_space() -> str:
    env = make_env(json_map=UNIT_MAP)
    obs, info = env.reset(seed=0)
    assert obs.shape == (config.OBS_DIM,), f"obs.shape={obs.shape}"
    assert obs.dtype == np.float32, f"dtype={obs.dtype}"
    assert env.observation_space.contains(obs), "observation_space 不包含 obs"
    assert isinstance(env.action_space, type(env.action_space)) and env.action_space.n == 5
    required = {"policy_name", "battery", "battery_max", "cleaned_ratio", "dust_left",
                "collisions", "steps", "need_return", "returned", "success", "terminated_reason"}
    missing = required - set(info)
    assert not missing, f"info 缺字段 {missing}"
    return f"obs {obs.shape} {obs.dtype}，action_space Discrete(5)，info 字段齐全({len(info)})"


def rule_wall_collision() -> str:
    env = make_env(json_map=UNIT_MAP)
    env.reset(seed=0)
    start = env.state.robot
    _, reward, term, trunc, info = env.step(config.ACTION_UP)  # (1,0) 是墙
    assert env.state.robot == start, f"机器人移动到了 {env.state.robot}"
    assert info["collisions"] == 1, info["collisions"]
    assert not term and not trunc
    approx(reward, RewardConfig.step + RewardConfig.collision, 1e-9)
    approx(info["battery"], 99.0, 1e-9)
    return f"撞墙：位置不变 {start}，collisions=1，reward={reward:.2f}，battery=99"


def rule_move_cost() -> str:
    env = make_env(json_map=UNIT_MAP)
    env.reset(seed=0)
    _, reward, _, _, info = env.step(config.ACTION_RIGHT)
    assert env.state.robot == (2, 1), env.state.robot
    approx(reward, RewardConfig.step, 1e-9)
    approx(info["battery"], 99.0, 1e-9)
    return f"移动耗电：robot->(2,1)，reward={reward:.2f}，battery=99"


def rule_clean_dust() -> str:
    env = make_env(json_map=UNIT_MAP)
    env.reset(seed=0)
    env.step(config.ACTION_RIGHT)
    env.step(config.ACTION_RIGHT)
    assert env.state.robot == (3, 1), env.state.robot
    env.step(config.ACTION_RIGHT)  # 站到灰尘格 (4,1)
    dust_before = env.state.dust_left
    assert dust_before == 2, dust_before
    _, reward, _, _, info = env.step(config.ACTION_CLEAN)
    assert info["dust_left"] == 1, info["dust_left"]
    assert info["cleaned"] == 1
    approx(reward, RewardConfig.step + RewardConfig.dust, 1e-9)
    return f"清扫：dust_left {dust_before}->1，reward={reward:.2f}"


def rule_clean_empty() -> str:
    env = make_env(json_map=UNIT_MAP)
    env.reset(seed=0)
    _, reward, _, _, info = env.step(config.ACTION_CLEAN)  # 机器人脚下无灰尘
    approx(reward, RewardConfig.step + RewardConfig.clean_empty, 1e-9)
    assert info["cleaned"] == 0
    return f"无效清扫：reward={reward:.2f}（step+clean_empty），cleaned=0"


def rule_invalid_action() -> str:
    env = make_env(json_map=UNIT_MAP)
    env.reset(seed=0)
    before = env.state.battery
    obs, reward, term, trunc, info = env.step(9)
    approx(reward, RewardConfig.invalid_action, 1e-9)
    assert env.state.battery == before, "非法动作不应耗电"
    assert info["collisions"] == 0 and info["steps"] == 1
    return f"非法动作 9：reward={reward:.2f}，电量不变，steps=1"


def rule_all_cleaned() -> str:
    env = make_env(json_map=ONE_DUST_MAP)
    env.reset(seed=0)
    env.step(config.ACTION_RIGHT)  # 站到唯一灰尘格 (2,1)
    _, reward, term, trunc, info = env.step(config.ACTION_CLEAN)
    assert term and not trunc, f"terminated={term} truncated={trunc}"
    assert info["success"] is True
    assert info["terminated_reason"] == "all_cleaned", info["terminated_reason"]
    assert info["dust_left"] == 0
    approx(reward, RewardConfig.step + RewardConfig.dust + RewardConfig.all_cleaned, 1e-9)
    return f"全清终止：success=True，reason=all_cleaned，reward={reward:.2f}"


def rule_battery_depleted() -> str:
    env = make_env(json_map=UNIT_MAP)
    env.reset(seed=0)
    env.state.battery = 0.4
    _, reward, term, trunc, info = env.step(config.ACTION_RIGHT)
    assert term and not trunc
    assert info["terminated_reason"] == "battery_depleted", info["terminated_reason"]
    approx(info["battery"], 0.0, 1e-9)
    approx(reward, RewardConfig.step + RewardConfig.battery_depleted, 1e-9)
    return f"电量耗尽：reason=battery_depleted，reward={reward:.2f}"


def rule_max_steps_truncated() -> str:
    env = SweeperEnv(map_spec=UNIT_MAP, config=EnvConfig(max_steps=3))
    env.reset(seed=0)
    truncated = False
    for _ in range(3):
        _, _, term, truncated, info = env.step(config.ACTION_RIGHT)
    assert truncated and not term, f"truncated={truncated} terminated={term}"
    assert info["terminated_reason"] == "max_steps", info["terminated_reason"]
    assert info["steps"] == 3
    return "步数上限：truncated=True，reason=max_steps，steps=3"


def rule_low_battery_flag() -> str:
    env = make_env(json_map=UNIT_MAP)
    env.reset(seed=0)
    env.state.battery = 35.5
    env.step(config.ACTION_RIGHT)  # 34.5/100 = 0.345 <= 0.35
    assert env.state.need_return is True
    assert env.state.battery_ratio <= EnvConfig().low_battery_threshold
    return f"低电量返航：battery=34.5 -> need_return=True（阈值 {EnvConfig().low_battery_threshold}）"


def rule_charger_refill_and_return() -> str:
    env = make_env(json_map=UNIT_MAP)
    env.reset(seed=0)
    env.state.robot = (1, 2)          # 充电座 (1,3) 上方
    env.state.battery = 96.0
    env.state.need_return = True
    _, reward, term, trunc, info = env.step(config.ACTION_DOWN)
    assert env.state.robot == (1, 3)
    assert term and not trunc
    assert info["terminated_reason"] == "returned_to_charger", info["terminated_reason"]
    assert info["returned"] is True

    approx(info["battery"], 100.0, 1e-9)
    approx(reward, RewardConfig.step + RewardConfig.low_battery_return, 1e-9)
    return f"返航充电：到达充电座并充满 -> returned=True，reward={reward:.2f}"

def rule_charger_charging_rate() -> str:
    env = make_env(json_map=UNIT_MAP)
    env.reset(seed=0)
    env.state.robot = (1, 3)
    env.state.battery = 50.0
    env.step(config.ACTION_CLEAN)  # 原地清扫并充电
    approx(env.state.battery, 54.0, 1e-9)  # -1 清扫 +5 充电
    return "充电速率：站充电座每步 +5（清扫 -1 后净 +4，50->54）"


def rule_obstacle_moves_and_collision() -> str:
    spec = load_map("data/maps/practice_02.json")
    env = make_env(spec=spec)
    env.reset(seed=0)
    start = [(o.x, o.y) for o in env.state.obstacles]
    env.step(config.ACTION_UP)
    after = [(o.x, o.y) for o in env.state.obstacles]
    assert start and after
    # 至少一个障碍发生移动或撞墙掉头
    moved = any(a != b for a, b in zip(start, after))
    assert moved, f"障碍未移动：{start} -> {after}"
    assert env.state.obstacles, "障碍丢失"
    return f"动态障碍：{start} -> {after}（每步移动/掉头）"


def rule_determinism_same_seed() -> str:
    actions = [config.ACTION_UP, config.ACTION_RIGHT, config.ACTION_CLEAN,
               config.ACTION_DOWN, config.ACTION_UP, config.ACTION_CLEAN]
    spec = load_map("data/maps/practice_02.json")
    traces = []
    for _ in range(2):
        env = make_env(spec=spec)
        obs, info = env.reset(seed=7)
        seq = [obs.copy()]
        total = 0.0
        for a in actions:
            obs, reward, term, trunc, info = env.step(a)
            seq.append(obs.copy())
            total += reward
            if term or trunc:
                break
        traces.append((seq, total, [(o.x, o.y) for o in env.state.obstacles],
                       env.state.cumulative_reward))
    seq_a, total_a, obs_a, cum_a = traces[0]
    seq_b, total_b, obs_b, cum_b = traces[1]
    assert len(seq_a) == len(seq_b)
    for i, (a, b) in enumerate(zip(seq_a, seq_b)):
        assert np.array_equal(a, b), f"第 {i} 步观测不一致"
    approx(total_a, total_b, 1e-12)
    assert obs_a == obs_b, f"障碍轨迹不一致：{obs_a} vs {obs_b}"
    return f"确定性：seed=7 两次完整轨迹逐位一致（{len(seq_a)} 步观测、障碍位置、累计回报 {cum_a:.2f}）"


def rule_random_map_determinism() -> str:
    a = make_random_map(width=12, height=10, dust_density=0.12, n_obstacles=2, seed=2024)
    b = make_random_map(width=12, height=10, dust_density=0.12, n_obstacles=2, seed=2024)
    c = make_random_map(width=12, height=10, dust_density=0.12, n_obstacles=2, seed=2025)
    assert a.cells == b.cells, "同 seed 地图 cells 不同"
    assert [o.to_dict() for o in a.obstacles] == [o.to_dict() for o in b.obstacles]
    assert a.cells != c.cells, "不同 seed 生成了相同地图"
    return f"随机地图：seed=2024 两次一致（{a.width}x{a.height}，灰尘 {sum(r.count('D') for r in a.cells)} 格），seed=2025 不同"


def rule_map_validation() -> str:
    bad_dup = dict(UNIT_MAP, cells=["######", "#RR.D#", "#....#", "#C...#", "######"])
    bad_border = dict(UNIT_MAP, cells=["######", "#R..D#", "#....#", "#C..D#", "######"][:4] + [".....#"])
    bad_dust = dict(UNIT_MAP, cells=["######", "#R...#", "#....#", "#C...#", "######"])
    errs = validate_map(bad_dup)
    assert any("机器人" in e for e in errs), errs
    errs = validate_map(bad_border)
    assert any("外圈" in e or "长度" in e for e in errs), errs
    errs = validate_map(bad_dust)
    assert any("灰尘" in e for e in errs), errs
    return "地图校验：重复 R / 外圈非墙 / 缺灰尘 均报错"


def rule_render_rgb() -> str:
    env = SweeperEnv(json_path="data/maps/practice_01.json", render_mode="rgb_array", seed=0)
    env.reset(seed=0)
    frame = env.render()
    assert frame is not None
    assert frame.dtype == np.uint8, frame.dtype
    assert frame.ndim == 3 and frame.shape[2] == 3, frame.shape
    assert frame.shape[0] >= config.WINDOW_MIN_SIZE[1] and frame.shape[1] >= config.WINDOW_MIN_SIZE[0], frame.shape
    frame2 = env.render()
    assert frame2 is not None and frame2.shape == frame.shape
    env.close()
    return f"渲染：rgb_array 帧 {frame.shape} dtype={frame.dtype}（>= 窗口最小尺寸 {config.WINDOW_MIN_SIZE}）"


def rule_policy_interface() -> str:
    env = SweeperEnv(json_path="data/maps/practice_01.json", seed=0)
    obs, info = env.reset(seed=0)
    details = []
    for name in ("random", "rule"):
        policy = make_policy(name, env=env, seed=0)
        policy.reset()
        action = policy.act(obs, info)
        assert isinstance(int(action), int) and 0 <= int(action) < 5, f"{name} 动作 {action}"
        details.append(f"{name}->{config.ACTION_NAMES[int(action)]}")
    return "策略接口：make_policy/ reset / act 正常，" + "，".join(details)


def rule_obs_channels() -> str:
    env = make_env(json_map=UNIT_MAP)
    obs, info = env.reset(seed=0)
    grid = obs[: config.VIEW_SIZE * config.VIEW_SIZE * config.N_OBS_CHANNELS].reshape(
        config.N_OBS_CHANNELS, config.VIEW_SIZE, config.VIEW_SIZE)
    center = (config.VIEW_SIZE // 2, config.VIEW_SIZE // 2)
    # 机器人位于 (1,1)，其正下方 (1,2) 是地板，左边是墙
    assert grid[0][center] == 0, "中心不应是墙"
    assert grid[0][center[0] - 1][center[1]] == 1, "左侧应为墙"
    assert grid[4].sum() > 0, "越界通道应标记边界"
    extras = obs[-len(config.OBS_EXTRA):]
    assert 0.0 <= extras[0] <= 1.0, extras
    return f"观察编码：5x5x5 局部视野 + {len(config.OBS_EXTRA)} 标量，边界/墙体标志正确"


def rule_reward_summary() -> str:
    rc = RewardConfig()
    return (f"奖励表：step={rc.step} dust={rc.dust} collision={rc.collision} "
            f"clean_empty={rc.clean_empty} all_cleaned={rc.all_cleaned} "
            f"battery_depleted={rc.battery_depleted} low_battery_return={rc.low_battery_return}")


def main() -> int:
    check("观察/动作空间与 info 字段", rule_observation_space)
    check("撞墙惩罚与不移动", rule_wall_collision)
    check("移动耗电", rule_move_cost)
    check("清扫灰尘正回报", rule_clean_dust)
    check("无效清扫惩罚", rule_clean_empty)
    check("非法动作惩罚", rule_invalid_action)
    check("全清终止与成功标记", rule_all_cleaned)
    check("电量耗尽终止", rule_battery_depleted)
    check("最大步数截断", rule_max_steps_truncated)
    check("低电量返航标记", rule_low_battery_flag)
    check("返航充电与提前终止", rule_charger_refill_and_return)
    check("充电速率", rule_charger_charging_rate)
    check("动态障碍移动", rule_obstacle_moves_and_collision)
    check("同 seed 轨迹确定性", rule_determinism_same_seed)
    check("随机地图确定性", rule_random_map_determinism)
    check("地图校验规则", rule_map_validation)
    check("rgb_array 渲染", rule_render_rgb)
    check("策略注册表接口", rule_policy_interface)
    check("观察通道编码", rule_obs_channels)
    check("奖励配置", rule_reward_summary)

    passed = sum(1 for _, ok, _ in RESULTS if ok)
    failed = len(RESULTS) - passed
    print(f"\n汇总：{passed}/{len(RESULTS)} 项通过" + (f"，{failed} 项失败" if failed else ""))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
