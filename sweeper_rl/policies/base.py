"""策略接口。

三种策略（随机 / 规则 / 强化学习）都必须实现同一个接口，
由评测程序用同一套环境接口调用，保证比较公平。
"""
from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np


class Policy:
    """策略基类。

    - act(obs, info) 返回 0..4 的动作编号；
    - reset() 在每个回合开始时调用；
    - 需要全局地图信息的规则策略可以重写 attach_env(env)。
    """

    name: str = "base"

    def __init__(self, seed: Optional[int] = None) -> None:
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def attach_env(self, env: Any) -> None:
        """可选：把环境引用交给需要全局信息的策略（规则策略）。"""
        return None

    def reset(self) -> None:
        return None

    def act(self, obs: np.ndarray, info: dict) -> int:
        raise NotImplementedError

    def __repr__(self) -> str:  # pragma: no cover - 调试用
        return f"<Policy {self.name}>"
