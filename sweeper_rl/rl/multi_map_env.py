"""多张练习地图轮换训练环境（practice-map curriculum）。

随机地图（`--map random`）是开放房间，而练习地图是带走廊/隔断的迷宫；
只在随机地图上训练的模型容易"只会朝灰尘直线走"，在迷宫里卡住。
本环境让每个训练回合从 data/maps/practice_*.json 中轮换一张地图，
既能覆盖真实评测分布，又避免死记某一张图的固定路线。

用法（train.py 已接好）::

    python -m sweeper_rl.rl.train --algo dqn --map practice --timesteps 600000

设计要点：
- 地图文件在构造时一次性加载并校验，训练中不再读盘；
- reset(seed) 按 seed 轮换地图（seed % 地图数），保证可复现；
- 其余逻辑完全继承 SweeperEnv，观察/奖励/终止规则与评测环境一致。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional, Sequence

import numpy as np

from sweeper_rl.env import SweeperEnv
from sweeper_rl.maps import MapSpec, load_map

#: 仓库根目录（sweeper_rl/rl/multi_map_env.py -> 上三级）
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MAP_GLOB = "data/maps/practice_*.json"


def default_practice_maps() -> List[Path]:
    """返回 data/maps 下所有 practice_*.json（按名称排序）。"""
    return sorted((REPO_ROOT / "data/maps").glob("practice_*.json"))


class MultiMapEnv(SweeperEnv):
    """每个 reset() 从多张固定地图中轮换一张的 SweeperEnv。"""

    def __init__(self,
                 map_paths: Optional[Sequence[Any]] = None,
                 config: Any = None,
                 seed: Optional[int] = None) -> None:
        paths = [Path(p) for p in (map_paths or default_practice_maps())]
        if not paths:
            raise FileNotFoundError(
                "没有找到练习地图：%s；请检查 data/maps/ 目录。" % DEFAULT_MAP_GLOB)
        self.map_paths = paths
        self._specs: List[MapSpec] = [load_map(path) for path in paths]
        first_seed = int(seed) if seed is not None else 0
        super().__init__(map_spec=self._specs[first_seed % len(self._specs)],
                         config=config, seed=first_seed)

    # ------------------------------------------------------------------ 内部
    def _adopt_spec(self, spec: MapSpec) -> None:
        """把新的 MapSpec 换进环境（Grid / 尺寸 / 电量 / 最大步数一起更新）。"""
        from sweeper_rl.grid import Grid

        self.map_spec = spec
        self.grid = Grid(spec, self.config)
        self.width = int(spec.width)
        self.height = int(spec.height)
        self.map_name = str(spec.name)
        self.battery_max = float(spec.battery) if spec.battery else float(self.config.battery_max)
        if spec.max_steps:
            self.max_steps = int(spec.max_steps)

    # --------------------------------------------------------- Gymnasium API
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is None:
            # 首次 reset 用构造 seed（可复现），之后从 np_random 派生（每回合换图）。
            if getattr(self, "_first_reset", True):
                seed = int(self._default_seed)
            elif getattr(self, "np_random", None) is not None:
                seed = int(self.np_random.integers(0, 2 ** 31 - 1))
            else:
                seed = int(self._default_seed)
        seed = int(seed)
        self._adopt_spec(self._specs[seed % len(self._specs)])
        return super().reset(seed=seed)

    def clone(self) -> "MultiMapEnv":  # type: ignore[override]
        return MultiMapEnv(map_paths=list(self.map_paths), config=self.config,
                           seed=self._episode_seed if self._episode_seed is not None
                           else self._default_seed)


def make_multi_map_env(config: Any = None, seed: Optional[int] = None,
                       map_paths: Optional[Sequence[Any]] = None) -> MultiMapEnv:
    """便捷构造函数（供 train.py 使用）。"""
    return MultiMapEnv(map_paths=map_paths, config=config, seed=seed)


__all__ = ["MultiMapEnv", "make_multi_map_env", "default_practice_maps", "DEFAULT_MAP_GLOB"]
