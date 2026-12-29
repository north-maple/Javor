"""静态墙体网格与动态障碍的运动逻辑。

Grid 负责：
- 由 MapSpec 构建墙壁/灰尘/充电座/机器人初始位置的静态网格；
- 维护动态障碍（patrol 往返巡逻、random 随机转向）；
- 提供通行性判断，供 SweeperEnv 做移动、观察和渲染。

动态障碍的移动规则（与 CONTRACT 一致）：
- 每个环境 step 机器先动，障碍后动；
- 障碍沿着 (dx, dy) 每次最多移动 speed 格；
- 前方是墙、越界、机器人或其他障碍时停止，本 tick 不移动；
- patrol 撞到障碍后反向（下一 tick 沿反方向走）；
- random 撞到障碍后随机选择一个可行方向（下一 tick 生效）；
- 任何时刻障碍都不会与机器人重叠，也不会与另一个障碍重叠或穿越。
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

from .config import EnvConfig
from .maps import MapSpec, ObstacleSpec, StaticLayers
from .state import ObstacleState

Coord = Tuple[int, int]

DIRECTIONS: Tuple[Coord, ...] = ((0, -1), (0, 1), (-1, 0), (1, 0))


class Grid:
    """静态网格 + 动态障碍。

    Parameters
    ----------
    map_spec : MapSpec
        已经校验过的地图。
    config : EnvConfig, optional
        仅在生成随机地图或需要 obstacle_speed 缺省值时使用。
    """

    def __init__(self, map_spec: MapSpec, config: Optional[EnvConfig] = None) -> None:
        self.map_spec = map_spec
        self.config = config or EnvConfig()
        layers: StaticLayers = map_spec.layers()
        self.width: int = int(map_spec.width)
        self.height: int = int(map_spec.height)
        self.walls: np.ndarray = layers.walls.copy()
        #: True 表示该格仍有灰尘；env.reset 会恢复为地图初始灰尘。
        self.dust: np.ndarray = layers.dust.copy()
        self.charger: Coord = layers.charger
        self.robot_start: Coord = layers.robot
        #: 初始灰尘总数（不随清扫变化）。
        self.initial_dust: int = int(self.dust.sum())
        self.obstacles: List[ObstacleState] = []
        self._obstacle_specs: List[ObstacleSpec] = list(map_spec.obstacles)
        self.reset_obstacles()

    # ------------------------------------------------------------------ 基础
    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= int(x) < self.width and 0 <= int(y) < self.height

    def is_wall(self, x: int, y: int) -> bool:
        if not self.in_bounds(x, y):
            return True
        return bool(self.walls[int(y), int(x)])

    def is_dust(self, x: int, y: int) -> bool:
        if not self.in_bounds(x, y):
            return False
        return bool(self.dust[int(y), int(x)])

    def clear_dust(self, x: int, y: int) -> bool:
        """清扫 (x, y) 的灰尘，返回是否真的扫到。"""
        if not self.in_bounds(x, y):
            return False
        if not self.dust[int(y), int(x)]:
            return False
        self.dust[int(y), int(x)] = False
        return True

    def obstacle_positions(self) -> List[Coord]:
        return [(int(o.x), int(o.y)) for o in self.obstacles]

    def obstacle_at(self, x: int, y: int) -> Optional[ObstacleState]:
        for obs in self.obstacles:
            if obs.x == x and obs.y == y:
                return obs
        return None

    def is_blocked(self, x: int, y: int, *, include_obstacles: bool = True,
                   ignore: Optional[Coord] = None) -> bool:
        """(x, y) 是否不可通行（墙/越界/动态障碍）。"""
        if not self.in_bounds(x, y):
            return True
        if self.walls[int(y), int(x)]:
            return True
        if include_obstacles:
            for obs in self.obstacles:
                if (int(obs.x), int(obs.y)) == (int(x), int(y)):
                    if ignore is not None and (obs.x, obs.y) == ignore:
                        continue
                    return True
        return False

    def cell_type(self, x: int, y: int) -> int:
        """渲染/调试用的格子编码（config.WALL/DUST/CHARGER/OBSTACLE/EMPTY）。"""
        from . import config

        if self.is_wall(x, y):
            return config.WALL
        if self.obstacle_at(x, y) is not None:
            return config.OBSTACLE
        if (x, y) == self.charger:
            return config.CHARGER
        if self.is_dust(x, y):
            return config.DUST
        return config.EMPTY

    def reset_dust(self) -> None:
        """恢复地图初始灰尘分布。"""
        self.dust = self.map_spec.layers().dust.copy()
        self.initial_dust = int(self.dust.sum())

    # -------------------------------------------------------------- 动态障碍
    def reset_obstacles(self) -> None:
        """把动态障碍恢复到地图 JSON 中定义的位置和方向。"""
        self.obstacles = []
        for spec in self._obstacle_specs:
            self.obstacles.append(
                ObstacleState(
                    x=int(spec.x),
                    y=int(spec.y),
                    dx=int(spec.dx),
                    dy=int(spec.dy),
                    speed=max(1, int(spec.speed)),
                    mode=str(spec.mode),
                    trail=[(int(spec.x), int(spec.y))],
                )
            )

    def _blocked_for_obstacle(self, x: int, y: int, robot: Coord,
                              blocked: set) -> bool:
        if not self.in_bounds(x, y) or self.walls[int(y), int(x)]:
            return True
        if (int(x), int(y)) == (int(robot[0]), int(robot[1])):
            return True
        return (int(x), int(y)) in blocked

    def _choose_random_direction(self, obs: ObstacleState, robot: Coord,
                                 blocked: set, rng: np.random.Generator) -> Coord:
        """优先从可行方向随机挑一个；没有可行方向时退化为任意方向。"""
        options: List[Coord] = []
        for dx, dy in DIRECTIONS:
            nx, ny = obs.x + dx, obs.y + dy
            if not self._blocked_for_obstacle(nx, ny, robot, blocked):
                options.append((dx, dy))
        if not options:
            options = list(DIRECTIONS)
        dx, dy = options[int(rng.integers(0, len(options)))]
        return int(dx), int(dy)

    def move_obstacles(self, robot: Coord, rng: Optional[np.random.Generator] = None) -> None:
        """推进所有动态障碍一个环境 step。

        每个障碍依次处理，已处理障碍的新位置会加入 blocked 集合，
        因此多个障碍不会重叠，也不会互相穿越（交换位置）。
        """
        if rng is None:
            rng = np.random.default_rng(0)
        robot = (int(robot[0]), int(robot[1]))
        blocked = set(self.obstacle_positions())

        for obs in self.obstacles:
            blocked.discard((obs.x, obs.y))
            moved = False
            for _ in range(max(1, int(obs.speed))):
                # random 模式有一定概率主动转向，模拟无规则游走
                if obs.mode == "random" and float(rng.random()) < 0.30:
                    ndx, ndy = self._choose_random_direction(obs, robot, blocked, rng)
                    if (ndx, ndy) != (obs.dx, obs.dy):
                        obs.dx, obs.dy = ndx, ndy
                nx, ny = obs.x + int(obs.dx), obs.y + int(obs.dy)
                if self._blocked_for_obstacle(nx, ny, robot, blocked):
                    if obs.mode == "patrol":
                        # 往返巡逻：撞到障碍后掉头，本 tick 停止
                        obs.dx, obs.dy = -int(obs.dx), -int(obs.dy)
                    else:
                        obs.dx, obs.dy = self._choose_random_direction(
                            obs, robot, blocked, rng
                        )
                    break
                obs.x, obs.y = int(nx), int(ny)
                moved = True
                if not obs.trail or obs.trail[-1] != (obs.x, obs.y):
                    obs.trail.append((obs.x, obs.y))
                    if len(obs.trail) > 64:
                        del obs.trail[:-64]
                blocked.add((obs.x, obs.y))
            if not moved:
                blocked.add((obs.x, obs.y))

    # ------------------------------------------------------------------ 其他
    def clone(self) -> "Grid":
        """深拷贝一份网格，供仿真/搜索使用。"""
        import copy

        return copy.deepcopy(self)

    def to_ascii(self, robot: Optional[Coord] = None) -> str:
        """调试用文本地图。"""
        robot = robot or self.robot_start
        rows = []
        for y in range(self.height):
            row = []
            for x in range(self.width):
                if (x, y) == robot:
                    row.append("R")
                elif self.is_wall(x, y):
                    row.append("#")
                elif self.obstacle_at(x, y) is not None:
                    row.append("O")
                elif (x, y) == self.charger:
                    row.append("C")
                elif self.is_dust(x, y):
                    row.append("D")
                else:
                    row.append(".")
            rows.append("".join(row))
        return "\n".join(rows)

    def __repr__(self) -> str:  # pragma: no cover - 调试用
        return (f"Grid({self.width}x{self.height}, dust={int(self.dust.sum())}, "
                f"obstacles={len(self.obstacles)})")


__all__ = ["Grid", "DIRECTIONS"]
