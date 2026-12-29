"""强化学习策略：包装 stable-baselines3 训练出的 .zip 模型。

模型路径的解析顺序：

1. 显式参数 model_path：可以是 .zip 文件，也可以是包含
   best_model.zip / final_model.zip / model.zip 的目录；
2. 环境变量 SWEEPER_DQN_MODEL / SWEEPER_PPO_MODEL / SWEEPER_MODEL；
3. 默认目录 runs/dqn、runs/ppo 下的标准文件名。

以上都找不到时抛出 FileNotFoundError，并在消息里列出尝试过的路径与
训练命令，避免“静默失败”。模块本身不在 import 时加载 torch / SB3，
因此模型未就绪时 sweeper_rl.policies 仍可正常导入、random/rule 仍可用。
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ..config import N_ACTIONS
from .base import Policy

#: 仓库根目录：默认模型目录相对它解析，避免从别的 cwd 启动时找不到 runs/。
REPO_ROOT = Path(__file__).resolve().parents[2]

#: 每种算法对应的环境变量名
ENV_VAR_BY_ALGO = {
    "dqn": "SWEEPER_DQN_MODEL",
    "ppo": "SWEEPER_PPO_MODEL",
}
#: 未显式指定时的默认搜索目录（相对仓库根目录）
DEFAULT_DIRS = {
    "dqn": ("runs/dqn", "runs/dqn_train", "runs"),
    "ppo": ("runs/ppo", "runs/ppo_train", "runs"),
}
#: 目录模式下依次尝试的模型文件名
DEFAULT_FILENAMES = ("best_model.zip", "final_model.zip", "model.zip")


class RLPolicy(Policy):
    """把 SB3 模型包装成统一策略接口：act(obs, info) -> int。"""

    def __init__(self, algo: str = "dqn", model_path: Optional[str] = None,
                 seed: Optional[int] = None, env: Any = None,
                 deterministic: bool = True, device: str = "cpu") -> None:
        super().__init__(seed=seed)
        self.algo = str(algo).strip().lower()
        if self.algo not in ENV_VAR_BY_ALGO:
            raise ValueError("RLPolicy 只支持 dqn / ppo，收到 " + repr(algo))
        self.name = self.algo
        self.env = env
        self.deterministic = bool(deterministic)
        self.device = device
        self.model_path = self._resolve_model_path(model_path)
        self.model = self._load_model(self.model_path)

    # ------------------------------------------------------------------ 模型路径
    @staticmethod
    def _existing_file(path: Path) -> Optional[Path]:
        """把 .zip 与无后缀两种写法都试一遍。"""
        candidates = [path]
        if path.suffix.lower() != ".zip":
            candidates.append(path.with_name(path.name + ".zip"))
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        return None

    def _resolve_from(self, raw: str) -> Optional[Path]:
        path = Path(raw).expanduser()
        if path.is_dir():
            for filename in DEFAULT_FILENAMES:
                found = self._existing_file(path / filename)
                if found is not None:
                    return found
            return None
        return self._existing_file(path)

    def _resolve_model_path(self, model_path: Optional[str]) -> Path:
        tried = []
        if model_path:
            found = self._resolve_from(str(model_path))
            if found is None:
                raise FileNotFoundError(self._missing_message([str(model_path)]))
            return found
        tried.append("<参数 model_path 未提供>")

        for var in (ENV_VAR_BY_ALGO[self.algo], "SWEEPER_MODEL"):
            raw = os.environ.get(var)
            if not raw:
                continue
            found = self._resolve_from(raw)
            if found is not None:
                return found
            tried.append(var + "=" + raw)

        for directory in DEFAULT_DIRS[self.algo]:
            for filename in DEFAULT_FILENAMES:
                candidate = REPO_ROOT / directory / filename
                tried.append(str(candidate))
                found = self._existing_file(candidate)
                if found is not None:
                    return found
        raise FileNotFoundError(self._missing_message(tried))

    def _missing_message(self, tried) -> str:
        lines = [
            "未找到 " + self.algo.upper() + " 模型文件，无法创建 RLPolicy。",
            "尝试过的路径：",
        ]
        lines.extend("  - " + str(item) for item in tried)
        lines.extend([
            "请先训练模型，例如：",
            "  python -m sweeper_rl.rl.train --algo " + self.algo
            + " --map data/maps/practice_01.json --timesteps 20000 --seed 0 --out runs/"
            + self.algo,
            "然后用 make_policy('" + self.algo + "', model_path='runs/" + self.algo
            + "/final_model.zip') 加载，",
            "或设置环境变量 " + ENV_VAR_BY_ALGO[self.algo] + "=模型路径。",
        ])
        return "\n".join(lines)

    def _load_model(self, path: Path) -> Any:
        """延迟导入 SB3（import 时不做重活）。"""
        try:
            from stable_baselines3 import DQN, PPO
        except ImportError as exc:  # pragma: no cover - 依赖缺失时的提示
            raise ImportError(
                "加载 RL 模型需要 stable-baselines3，请确认 .venv 中已安装："
                "stable-baselines3 2.9.0"
            ) from exc
        model_cls = {"dqn": DQN, "ppo": PPO}[self.algo]
        try:
            model = model_cls.load(str(path), device=self.device)
        except Exception as exc:  # noqa: BLE001 - 转成可读错误
            raise RuntimeError(
                "加载 " + self.algo.upper() + " 模型失败：" + str(path)
                + "；原始错误：" + repr(exc)
            ) from exc
        return model

    # ------------------------------------------------------------------ 策略接口
    def attach_env(self, env: Any) -> None:
        """SB3 模型在加载后预测不需要环境，这里只记录引用。"""
        self.env = env

    def act(self, obs: np.ndarray, info: dict) -> int:
        """用模型预测一个离散动作，返回值裁剪到 0..N_ACTIONS-1。"""
        observation = np.asarray(obs, dtype=np.float32)
        action, _ = self.model.predict(observation, deterministic=self.deterministic)
        value = int(np.asarray(action).reshape(-1)[0])
        return int(min(max(value, 0), N_ACTIONS - 1))

    def __repr__(self) -> str:  # pragma: no cover - 调试用
        return "<RLPolicy " + self.algo + " model=" + str(self.model_path) + ">"
