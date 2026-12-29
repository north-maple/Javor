"""随机地图训练环境（域随机化 / domain randomization）。

训练时每个回合都换一张新地图，模型才不会记住某一张图的固定路线
（CONTRACT.md 第 4 节明确禁止"为某张地图写死路线"），也更容易泛化到
验收用的隐藏地图。

用法（train.py 已经接好）::

    python -m sweeper_rl.rl.train --algo dqn --map random --timesteps 400000

设计要点：
- 每回合用 np.random.default_rng(seed) 抽取尺寸/灰尘密度/墙密度/障碍数量；
- 生成的 MapSpec 一定通过 validate_map（失败时回退到默认尺寸重试）；
- 其余逻辑完全继承 SweeperEnv，观察/奖励/终止规则与评测环境一致。
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from sweeper_rl.env import SweeperEnv
from sweeper_rl.maps import MapSpec, make_random_map, validate_map


class RandomMapEnv(SweeperEnv):
    """每个 reset() 都换一张随机地图的 SweeperEnv。"""

    def __init__(self,
                 size_range: Tuple[int, int, int, int] = (10, 8, 16, 12),
                 dust_range: Tuple[float, float] = (0.08, 0.22),
                 obstacle_range: Tuple[int, int] = (0, 4),
                 config: Any = None,
                 seed: Optional[int] = None,
                 fixed_size: Optional[Sequence[int]] = None) -> None:
        # size_range = (min_w, min_h, max_w, max_h)
        self.min_w, self.min_h, self.max_w, self.max_h = (int(v) for v in size_range)
        self.dust_lo, self.dust_hi = (float(v) for v in dust_range)
        self.obs_lo, self.obs_hi = (int(v) for v in obstacle_range)
        self.fixed_size = tuple(int(v) for v in fixed_size) if fixed_size else None
        first_seed = int(seed) if seed is not None else 0
        spec = self._sample_spec(first_seed)
        super().__init__(map_spec=spec, config=config, seed=first_seed)

    # ------------------------------------------------------------------ 内部
    def _sample_spec(self, seed: int) -> MapSpec:
        rng = np.random.default_rng(int(seed) + 7919)
        if self.fixed_size is not None:
            width, height = self.fixed_size
        else:
            width = int(rng.integers(self.min_w, self.max_w + 1))
            height = int(rng.integers(self.min_h, self.max_h + 1))
        dust = float(rng.uniform(self.dust_lo, self.dust_hi))
        n_obs = int(rng.integers(self.obs_lo, self.obs_hi + 1))
        name = f"random_{width}x{height}_d{dust:.2f}_o{n_obs}_s{int(seed)}"
        for attempt in range(6):
            spec = make_random_map(width=width, height=height, dust_density=dust,
                                   n_obstacles=n_obs, seed=int(seed) + attempt, name=name)
            if not validate_map(spec):
                return spec
        # 极端参数下随机生成失败：退回到一张最稳妥的 12x10 地图
        return make_random_map(width=12, height=10, dust_density=0.12,
                               n_obstacles=1, seed=int(seed), name=name)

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
            # 首次 reset 用构造时给的 seed，保证 env(seed=s).reset() 可复现；
            # 之后的隐式 reset 再从 np_random 派生，保证每回合换图。
            if getattr(self, "_first_reset", True):
                seed = int(self._default_seed)
            elif getattr(self, "np_random", None) is not None:
                seed = int(self.np_random.integers(0, 2 ** 31 - 1))
            else:
                seed = int(self._default_seed)
        seed = int(seed)
        self._adopt_spec(self._sample_spec(seed))
        return super().reset(seed=seed)

    # 训练脚本有时会先用 clone() 复制环境
    def clone(self) -> "RandomMapEnv":  # type: ignore[override]
        return RandomMapEnv(
            size_range=(self.min_w, self.min_h, self.max_w, self.max_h),
            dust_range=(self.dust_lo, self.dust_hi),
            obstacle_range=(self.obs_lo, self.obs_hi),
            config=self.config,
            seed=self._episode_seed if self._episode_seed is not None else self._default_seed,
            fixed_size=self.fixed_size,
        )


def make_random_map_env(config: Any = None, seed: Optional[int] = None,
                        fixed_size: Optional[Sequence[int]] = None) -> RandomMapEnv:
    """便捷构造函数（供 train.py 使用）。"""
    return RandomMapEnv(config=config, seed=seed, fixed_size=fixed_size)


__all__ = ["RandomMapEnv", "make_random_map_env"]
