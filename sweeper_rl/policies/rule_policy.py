"""规则策略：基于全局网格 BFS 的启发式基线。

优先级（与 CONTRACT.md 第 9 节一致）：

1. 机器人当前格有灰尘时先原地清扫（clean 动作）；
2. 低电量（state.need_return 为真）时先回充电座，到站后停留充电；
3. 否则前往最近的灰尘格，到达后再用 clean 清扫；
4. 否则探索最近的未访问可通行格；
5. 全部可达格都访问过时，走向访问次数最少的相邻格。

本策略读取环境全局状态（墙壁 / 灰尘 / 充电座 / 动态障碍），
只作为对照基线使用，不参与强化学习训练。动态障碍的当前格与
预测的下一格都视为不可通行；若因此找不到路径会自动退化为
只避墙的搜索，保证永远能给出合法动作。
"""
from __future__ import annotations

import sys
from collections import deque
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np

from ..config import (
    ACTION_CLEAN,
    ACTION_DELTAS,
    ACTION_DOWN,
    ACTION_LEFT,
    ACTION_RIGHT,
    ACTION_UP,
    N_ACTIONS,
)
from .base import Policy

Coord = Tuple[int, int]

# 固定的扩展顺序：保证同一种子下 BFS 走出的路径完全一致。
_NEIGHBOR_ORDER: Tuple[int, ...] = (ACTION_UP, ACTION_DOWN, ACTION_LEFT, ACTION_RIGHT)


def _step(cell: Coord, action: int) -> Coord:
    dx, dy = ACTION_DELTAS[action]
    return (cell[0] + dx, cell[1] + dy)


def _passable(cell: Coord, blocked: Set[Coord], width: int, height: int) -> bool:
    x, y = cell
    if x < 0 or y < 0 or x >= width or y >= height:
        return False
    return cell not in blocked


def _bfs_first_action(
    start: Coord,
    accept: Callable[[Coord], bool],
    blocked: Set[Coord],
    width: int,
    height: int,
) -> Optional[int]:
    """从 start 做 BFS，返回走向最近的 accept 格子的第一个动作。

    accept(cell) 为 True 的格子算作目标；找不到目标时返回 None。
    邻居按固定的“上、下、左、右”顺序扩展，保证结果确定。
    """
    if accept(start):
        return None
    first: Dict[Coord, int] = {}
    seen: Set[Coord] = {start}
    queue: deque = deque()

    for action in _NEIGHBOR_ORDER:
        nxt = _step(start, action)
        if not _passable(nxt, blocked, width, height) or nxt in seen:
            continue
        seen.add(nxt)
        first[nxt] = action
        if accept(nxt):
            return action
        queue.append(nxt)

    while queue:
        cur = queue.popleft()
        for action in _NEIGHBOR_ORDER:
            nxt = _step(cur, action)
            if not _passable(nxt, blocked, width, height) or nxt in seen:
                continue
            seen.add(nxt)
            first[nxt] = first[cur]
            if accept(nxt):
                return first[nxt]
            queue.append(nxt)
    return None


def _obstacle_field(obstacle: Any, name: str, default: int = 0) -> int:
    """兼容 dataclass 形式的 ObstacleState 与 dict 形式。"""
    value = getattr(obstacle, name, None)
    if value is None and isinstance(obstacle, dict):
        value = obstacle.get(name, None)
    if value is None:
        return int(default)
    try:
        return int(value)
    except (TypeError, ValueError):  # pragma: no cover - 防御性分支
        return int(default)


class RulePolicy(Policy):
    """BFS 规则策略（近灰尘优先，电量低先返航）。"""

    name = "rule"

    def __init__(self, seed: Optional[int] = None, env: Any = None,
                 avoid_obstacles: bool = True) -> None:
        super().__init__(seed=seed)
        self.env: Any = None
        self.avoid_obstacles = bool(avoid_obstacles)
        self._visit_counts: Dict[Coord, int] = {}
        self._state_error_reported = False
        if env is not None:
            self.attach_env(env)

    # ------------------------------------------------------------------ 生命周期
    def attach_env(self, env: Any) -> None:
        """绑定环境；规则策略需要全局地图信息（墙壁 / 灰尘 / 充电座）。"""
        self.env = env
        self._visit_counts = {}

    def reset(self) -> None:
        """回合开始时清空访问计数。"""
        self._visit_counts = {}

    # ------------------------------------------------------------------ 动作
    def act(self, obs: np.ndarray, info: dict) -> int:
        state = self._read_state()
        if state is None:
            if not self._state_error_reported:
                print(
                    "[RulePolicy] 警告：没有绑定可读环境（state 不可用），规则策略退化为随机动作；"
                    "请用 make_policy('rule', env=env) 或在评测循环里调用 attach_env(env)。",
                    file=sys.stderr,
                )
                self._state_error_reported = True
            return int(self.rng.integers(0, N_ACTIONS))
        return self._act_from_state(state, info or {})

    def _act_from_state(self, state: Any, info: dict) -> int:
        walls = np.asarray(state.walls, dtype=bool)
        dust = np.asarray(state.dust, dtype=bool)
        height, width = walls.shape
        robot = self._coord(getattr(state, "robot", (0, 0)))
        charger = self._coord(getattr(state, "charger", (-1, -1)))
        rx, ry = robot
        self._visit_counts[robot] = self._visit_counts.get(robot, 0) + 1

        blocked_now = self._wall_cells(walls, width, height)
        blocked_next = set(blocked_now)
        if self.avoid_obstacles:
            for cell in self._obstacle_cells(state, predicted=True):
                if 0 <= cell[0] < width and 0 <= cell[1] < height:
                    blocked_next.add(cell)

        battery = float(getattr(state, "battery", 0.0) or 0.0)
        battery_max = float(getattr(state, "battery_max", 0.0) or 0.0)
        need_return = bool(getattr(state, "need_return", False)) or bool(info.get("need_return", False))

        # 1) 脚下有灰尘：先清扫干净再规划下一步。
        if 0 <= ry < height and 0 <= rx < width and dust[ry, rx]:
            return ACTION_CLEAN

        # 2) 低电量优先返航，站上充电座后停留充电。
        if need_return:
            if robot == charger and battery < battery_max:
                return ACTION_CLEAN
            action = self._first_action(robot, lambda cell: cell == charger,
                                        blocked_next, blocked_now, width, height)
            if action is not None:
                return action

        # 3) 最近的灰尘格。
        if dust.any():
            action = self._first_action(
                robot,
                lambda cell: bool(dust[cell[1], cell[0]]),
                blocked_next,
                blocked_now,
                width,
                height,
            )
            if action is not None:
                return action

        # 4) 最近的未访问可通行格（探索）。
        action = self._first_action(
            robot,
            lambda cell: self._visit_counts.get(cell, 0) == 0,
            blocked_next,
            blocked_now,
            width,
            height,
        )
        if action is not None:
            return action

        # 5) 兜底：去访问次数最少的相邻格，避免原地打转。
        return self._least_visited_neighbor(robot, blocked_now, width, height)

    # ------------------------------------------------------------------ 内部工具
    def _read_state(self) -> Any:
        env = self.env
        if env is None:
            return None
        for obj in (env, getattr(env, "unwrapped", None)):
            if obj is None:
                continue
            state = getattr(obj, "state", None)
            if state is None:
                continue
            if callable(state):
                state = state()
            if state is not None:
                return state
        for obj in (env, getattr(env, "unwrapped", None)):
            getter = getattr(obj, "get_state", None) if obj is not None else None
            if callable(getter):
                return getter()
        return None

    @staticmethod
    def _coord(value: Any) -> Coord:
        try:
            x, y = value
            return (int(x), int(y))
        except (TypeError, ValueError):  # pragma: no cover - 防御性分支
            return (0, 0)

    @staticmethod
    def _wall_cells(walls: np.ndarray, width: int, height: int) -> Set[Coord]:
        ys, xs = np.nonzero(walls)
        return {(int(x), int(y)) for x, y in zip(xs.tolist(), ys.tolist())}

    @staticmethod
    def _obstacle_cells(state: Any, predicted: bool) -> List[Coord]:
        cells: List[Coord] = []
        obstacles: Iterable[Any] = getattr(state, "obstacles", None) or []
        for obstacle in obstacles:
            x = _obstacle_field(obstacle, "x", 0)
            y = _obstacle_field(obstacle, "y", 0)
            cells.append((x, y))
            if not predicted:
                continue
            dx = _obstacle_field(obstacle, "dx", 0)
            dy = _obstacle_field(obstacle, "dy", 0)
            speed = max(1, _obstacle_field(obstacle, "speed", 1))
            if dx or dy:
                cells.append((x + dx * speed, y + dy * speed))
        return cells

    def _first_action(self, start: Coord, accept: Callable[[Coord], bool],
                      blocked_next: Set[Coord], blocked_now: Set[Coord],
                      width: int, height: int) -> Optional[int]:
        """先按避动态障碍的阻挡集搜索，失败后只避墙再搜一次。"""
        action = _bfs_first_action(start, accept, blocked_next, width, height)
        if action is not None:
            return action
        if blocked_next != blocked_now:
            return _bfs_first_action(start, accept, blocked_now, width, height)
        return None

    def _least_visited_neighbor(self, robot: Coord, blocked: Set[Coord],
                                width: int, height: int) -> int:
        best_action: Optional[int] = None
        best_key: Optional[Tuple[int, int]] = None
        for index, action in enumerate(_NEIGHBOR_ORDER):
            nxt = _step(robot, action)
            if not _passable(nxt, blocked, width, height):
                continue
            key = (self._visit_counts.get(nxt, 0), index)
            if best_key is None or key < best_key:
                best_key, best_action = key, action
        if best_action is not None:
            return int(best_action)
        return int(self.rng.integers(0, N_ACTIONS))

    def __repr__(self) -> str:  # pragma: no cover - 调试用
        return "<RulePolicy seed=" + repr(self.seed) + ">"
