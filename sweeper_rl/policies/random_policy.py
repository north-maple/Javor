"""随机策略：在动作空间上均匀采样，作为最弱基线。"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np

from ..config import N_ACTIONS
from .base import Policy


class RandomPolicy(Policy):
    """均匀随机动作策略。

    每个回合内不会重新播种，保证整条轨迹由构造时的 seed 唯一决定
    （CONTRACT.md 第 11 节：所有随机性走 numpy 的 Generator）。
    """

    name = "random"

    def __init__(self, seed: Optional[int] = None, n_actions: int = N_ACTIONS) -> None:
        super().__init__(seed=seed)
        self.n_actions = int(n_actions)
        if self.n_actions <= 0:
            raise ValueError("n_actions 必须是正整数，收到 " + repr(n_actions))
        self._last_action: Optional[int] = None

    def reset(self) -> None:
        """回合开始时调用；不重新播种，保持随机流连续。"""
        self._last_action = None

    def act(self, obs: np.ndarray, info: dict) -> int:
        """在 0..n_actions-1 上均匀采样一个动作。"""
        action = int(self.rng.integers(0, self.n_actions))
        self._last_action = action
        return action

    def __repr__(self) -> str:  # pragma: no cover - 调试用
        return "<RandomPolicy seed=" + repr(self.seed) + ">"
