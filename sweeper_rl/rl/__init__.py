"""DQN / PPO 训练子包。

为避免 import 时加载 torch / stable-baselines3（CONTRACT.md 第 11 节），
这里只暴露轻量的名字；真正的训练逻辑放在 .train / .dqn / .ppo 中按需导入。
"""
from __future__ import annotations

ALGOS = ("dqn", "ppo")


def train(*args, **kwargs):
    """延迟导入 sweeper_rl.rl.train.main，供脚本或其他模块调用。"""
    from .train import main as _main
    return _main(*args, **kwargs)


__all__ = ["ALGOS", "train"]
