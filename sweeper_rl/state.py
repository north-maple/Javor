"""环境运行时状态（供渲染、评测和策略共享的只读视图）。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np


@dataclass
class ObstacleState:
    """动态障碍的状态。dx, dy 为单位方向，speed 表示每步移动格数。"""
    x: int
    y: int
    dx: int
    dy: int
    speed: int = 1
    mode: str = "patrol"      # patrol: 往返巡逻；random: 随机转向
    trail: List[Tuple[int, int]] = field(default_factory=list)


@dataclass
class EnvState:
    """某一时刻环境的完整状态快照，由 env.state 返回（引用，非拷贝）。"""
    width: int
    height: int
    walls: np.ndarray                  # bool[H, W]
    dust: np.ndarray                   # bool[H, W]，True 表示该格仍有灰尘
    charger: Tuple[int, int]           # (x, y)
    robot: Tuple[int, int]             # (x, y)
    obstacles: List[ObstacleState]
    battery: float
    battery_max: float
    steps: int
    max_steps: int
    collisions: int
    total_dust: int
    cleaned: int
    cumulative_reward: float
    last_reward: float = 0.0
    need_return: bool = False
    returned_to_charger: bool = False
    done: bool = False
    policy_name: str = "manual"

    # ---------------------------------------------------------------- 便捷属性
    @property
    def cleaned_ratio(self) -> float:
        return 0.0 if self.total_dust == 0 else self.cleaned / self.total_dust

    @property
    def battery_ratio(self) -> float:
        return 0.0 if self.battery_max <= 0 else max(0.0, self.battery) / self.battery_max

    @property
    def dust_left(self) -> int:
        return self.total_dust - self.cleaned

    def obstacle_positions(self) -> List[Tuple[int, int]]:
        return [(o.x, o.y) for o in self.obstacles]
