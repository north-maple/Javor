"""策略注册表：所有模块统一通过 make_policy() 获取策略。"""
from __future__ import annotations

from typing import Any, Optional

from .base import Policy

KNOWN_POLICIES = ("random", "rule", "dqn", "ppo")


def make_policy(name: str, env: Any = None, seed: Optional[int] = None,
                model_path: Optional[str] = None, **kwargs: Any) -> Policy:
    """按名字创建策略。

    Parameters
    ----------
    name : "random" | "rule" | "dqn" | "ppo"
    env : 可选，规则策略用来做全局 BFS 规划
    seed : 策略内部随机种子
    model_path : RL 策略的模型文件路径
    """
    key = (name or "").strip().lower()
    if key == "random":
        from .random_policy import RandomPolicy
        policy = RandomPolicy(seed=seed)
    elif key == "rule":
        from .rule_policy import RulePolicy
        policy = RulePolicy(seed=seed, env=env)
    elif key in ("dqn", "ppo"):
        from .rl_policy import RLPolicy
        policy = RLPolicy(algo=key, model_path=model_path, seed=seed, env=env)
    else:
        raise ValueError("未知策略: " + repr(name) + "，可选 " + repr(KNOWN_POLICIES))
    if env is not None:
        policy.attach_env(env)
    return policy
