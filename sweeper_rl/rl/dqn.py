"""DQN 超参数与模型构建。"""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

#: DQN 默认超参数（小地图 + 5x5 视野，64~128 的 MLP 足够）
DEFAULT_HYPERPARAMS: Dict[str, Any] = {
    "learning_rate": 1e-3,
    "buffer_size": 50_000,
    "learning_starts": 500,
    "batch_size": 64,
    "gamma": 0.99,
    "train_freq": 4,
    "gradient_steps": 1,
    "target_update_interval": 500,
    "exploration_fraction": 0.3,
    "exploration_initial_eps": 1.0,
    "exploration_final_eps": 0.05,
    "max_grad_norm": 10.0,
}


def build_model(env: Any, seed: int = 0, device: str = "cpu",
                verbose: int = 1, tensorboard_log: Optional[str] = None,
                policy_kwargs: Optional[Dict[str, Any]] = None,
                **overrides: Any) -> Any:
    """构造一个 DQN 模型（MlpPolicy，单线程 CPU 训练）。

    Parameters
    ----------
    env : 训练环境（通常已包成 DummyVecEnv + VecMonitor）
    seed : 随机种子，用于 torch / numpy / 探索
    overrides : 覆盖 DEFAULT_HYPERPARAMS 中的任意项
    """
    from stable_baselines3 import DQN

    params = dict(DEFAULT_HYPERPARAMS)
    params.update(overrides)
    kwargs = dict(policy_kwargs or {"net_arch": [128, 128]})
    kwargs.update(params.pop("policy_kwargs", {}) or {})
    if seed is not None:
        params.setdefault("seed", int(seed))
    return DQN(
        "MlpPolicy",
        env,
        policy_kwargs=kwargs,
        device=device,
        verbose=verbose,
        tensorboard_log=tensorboard_log,
        **params,
    )


def load_model(path: str, device: str = "cpu") -> Any:
    """加载已保存的 DQN 模型。"""
    from stable_baselines3 import DQN
    return DQN.load(str(path), device=device)
