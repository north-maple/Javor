"""PPO 超参数与模型构建。"""
from __future__ import annotations

from typing import Any, Dict, Optional

#: PPO 默认超参数；n_steps=512 能整除 batch_size=64
DEFAULT_HYPERPARAMS: Dict[str, Any] = {
    "learning_rate": 3e-4,
    "n_steps": 512,
    "batch_size": 64,
    "n_epochs": 10,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "clip_range_vf": None,
    "ent_coef": 0.01,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
    "target_kl": 0.03,
}


def build_model(env: Any, seed: int = 0, device: str = "cpu",
                verbose: int = 1, tensorboard_log: Optional[str] = None,
                policy_kwargs: Optional[Dict[str, Any]] = None,
                **overrides: Any) -> Any:
    """构造一个 PPO 模型（MlpPolicy，单线程 CPU 训练）。"""
    from stable_baselines3 import PPO

    params = dict(DEFAULT_HYPERPARAMS)
    params.update(overrides)
    kwargs = dict(policy_kwargs or {"net_arch": [128, 128]})
    kwargs.update(params.pop("policy_kwargs", {}) or {})
    if seed is not None:
        params.setdefault("seed", int(seed))
    return PPO(
        "MlpPolicy",
        env,
        policy_kwargs=kwargs,
        device=device,
        verbose=verbose,
        tensorboard_log=tensorboard_log,
        **params,
    )


def load_model(path: str, device: str = "cpu") -> Any:
    """加载已保存的 PPO 模型。"""
    from stable_baselines3 import PPO
    return PPO.load(str(path), device=device)
