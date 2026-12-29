"""离线检查 random / rule 策略行为（不依赖 sweeper_rl.env）。

用法::

    .venv\\Scripts\\python.exe runs\\smoke\\_policies_check.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from sweeper_rl import config as cfg                      # noqa: E402
from sweeper_rl.policies import KNOWN_POLICIES, make_policy  # noqa: E402
from sweeper_rl.state import EnvState, ObstacleState      # noqa: E402

DELTAS = {
    cfg.ACTION_UP: (0, -1),
    cfg.ACTION_DOWN: (0, 1),
    cfg.ACTION_LEFT: (-1, 0),
    cfg.ACTION_RIGHT: (1, 0),
}


class StubEnv:
    """只提供 .state 的最小环境替身。"""

    def __init__(self, state: EnvState) -> None:
        self.state = state

    def close(self) -> None:
        pass


def make_state(cells, charger, robot, obstacles=(), battery=100.0, need_return=False):
    rows = [row.strip() for row in cells.strip().splitlines()]
    height = len(rows)
    width = len(rows[0])
    walls = np.zeros((height, width), dtype=bool)
    dust = np.zeros((height, width), dtype=bool)
    for y, row in enumerate(rows):
        assert len(row) == width, (row, width)
        for x, ch in enumerate(row):
            if ch == "#":
                walls[y, x] = True
            elif ch == "D":
                dust[y, x] = True
    total = int(dust.sum())
    return EnvState(
        width=width, height=height, walls=walls, dust=dust,
        charger=(int(charger[0]), int(charger[1])),
        robot=(int(robot[0]), int(robot[1])),
        obstacles=list(obstacles), battery=float(battery), battery_max=100.0,
        steps=0, max_steps=200, collisions=0, total_dust=total, cleaned=0,
        cumulative_reward=0.0, need_return=bool(need_return),
    )


def simulate(policy, state, steps, forbidden=()):
    """按动作手工推进状态；动作撞墙视为策略 bug。"""
    obs = np.zeros(cfg.OBS_DIM, dtype=np.float32)
    actions = []
    for _ in range(int(steps)):
        state.cleaned = state.total_dust - int(state.dust.sum())
        action = int(policy.act(obs, {}))
        assert 0 <= action < cfg.N_ACTIONS, action
        actions.append(action)
        if action == cfg.ACTION_CLEAN:
            state.dust[state.robot[1], state.robot[0]] = False
            continue
        dx, dy = DELTAS[action]
        x, y = state.robot
        nx, ny = x + dx, y + dy
        inside = 0 <= nx < state.width and 0 <= ny < state.height
        assert inside and not state.walls[ny, nx], (
            "策略撞墙: action=%d robot=(%d,%d)" % (action, x, y))
        state.robot = (nx, ny)
        assert state.robot not in set(forbidden), (
            "策略踩到障碍: robot=%r forbidden=%r" % (state.robot, forbidden))
    return actions


def test_random():
    policy = make_policy("random", seed=0)
    obs = np.zeros(cfg.OBS_DIM, dtype=np.float32)
    actions = [int(policy.act(obs, {})) for _ in range(400)]
    assert set(actions) <= set(range(cfg.N_ACTIONS)), set(actions)
    assert len(set(actions)) >= 4, sorted(set(actions))
    policy.reset()
    print("[ok] random: 400 次动作全部合法，覆盖", sorted(set(actions)))


def test_import_when_no_model():
    for name in ("random", "rule", "dqn", "ppo"):
        assert name in KNOWN_POLICIES
    for name in ("random", "rule"):
        policy = make_policy(name, seed=1)
        assert policy.name == name, policy.name
    print("[ok] 无模型时 policies 可导入，random/rule 可构造:", KNOWN_POLICIES)
    try:
        make_policy("dqn")
    except FileNotFoundError as exc:
        text = str(exc)
        assert "dqn" in text.lower(), text
        print("[ok] 缺模型时 make_policy('dqn') 抛出 FileNotFoundError:",
              text.splitlines()[0])
    else:
        raise AssertionError("缺模型时 make_policy('dqn') 未报错")


def test_reach_dust():
    cells = """
.#.....
.#.D.D.
.#.#..#
.......
    """
    state = make_state(cells, charger=(0, 0), robot=(0, 2))
    policy = make_policy("rule", env=StubEnv(state), seed=0)
    path_len = 0
    for _ in range(40):
        state.cleaned = state.total_dust - int(state.dust.sum())
        if int(state.dust.sum()) == 0:
            break
        simulate(policy, state, 1)
        path_len += 1
    assert int(state.dust.sum()) == 0, ("未清完灰尘", state.robot, int(state.dust.sum()))
    print("[ok] rule: 沿 BFS 穿越走廊清完 2 处灰尘，步数", path_len)


def test_return_charger():
    cells = """
.....
.D.D.
.....
"""
    state = make_state(cells, charger=(0, 0), robot=(4, 1), battery=20.0,
                       need_return=True)
    policy = make_policy("rule", env=StubEnv(state), seed=0)
    obs = np.zeros(cfg.OBS_DIM, dtype=np.float32)
    for step in range(30):
        action = int(policy.act(obs, {}))
        if tuple(state.robot) == tuple(state.charger):
            assert action == cfg.ACTION_CLEAN, ("在充电座应保持清洁", action)
            print("[ok] rule: 低电量返航，", step, "步到达充电座并停在 CLEAN")
            return
        simulate(policy, state, 1)
    raise AssertionError("低电量未返回充电座: " + str(state.robot))


def test_avoid_obstacle():
    cells = """
.....
.....
.....
"""
    obstacle = ObstacleState(x=2, y=1, dx=1, dy=0, speed=1, mode="patrol")
    state = make_state(cells, charger=(0, 1), robot=(0, 1), obstacles=[obstacle])
    policy = make_policy("rule", env=StubEnv(state), seed=0)
    forbidden = {(2, 1), (3, 1)}
    simulate(policy, state, 8, forbidden=forbidden)
    print("[ok] rule: 8 步内未穿过障碍所在格，轨迹终点", state.robot)


def main() -> int:
    test_import_when_no_model()
    test_random()
    test_reach_dust()
    test_return_charger()
    test_avoid_obstacle()
    print("[done] 策略离线检查全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
