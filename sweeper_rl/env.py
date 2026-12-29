"""Gymnasium 扫地机器人环境。

动作空间 Discrete(5)：0 上、1 下、2 左、3 右、4 原地清扫。
观察由 obs.encode_observation 生成，形状 (config.OBS_DIM,)。
"""
from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple, Union

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from . import config
from .config import EnvConfig, N_ACTIONS, RewardConfig
from .grid import Grid
from .maps import (
    DEFAULT_MAPS_DIR,
    MapSpec,
    MapValidationError,
    load_map,
    make_random_map,
    validate_map,
)
from .obs import (
    encode_observation,
    observation_space_high,
    observation_space_low,
)
from .state import EnvState

DEFAULT_MAP_PATH = DEFAULT_MAPS_DIR / "practice_01.json"


class SweeperEnv(gym.Env):
    """二维网格清扫环境。

    Parameters
    ----------
    map_spec : MapSpec | dict | str | Path, optional
        地图对象、地图 JSON 字典，或地图文件路径。
    json_path : str | Path, optional
        地图 JSON 文件路径（优先级高于 map_spec）。
    config : EnvConfig | dict, optional
        环境参数；None 时使用 EnvConfig 默认值。
    render_mode : {"human", "rgb_array"}, optional
        渲染模式；None 时不渲染。
    seed : int, optional
        初始随机种子。
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(self, map_spec: Optional[Union[MapSpec, Mapping[str, Any], str, Path]] = None,
                 json_path: Optional[Union[str, Path]] = None,
                 config: Optional[Union[EnvConfig, Mapping[str, Any]]] = None,
                 render_mode: Optional[str] = None,
                 seed: Optional[int] = None) -> None:
        super().__init__()
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"render_mode 必须是 {self.metadata['render_modes']} 之一，实际 {render_mode!r}"
            )
        self.render_mode = render_mode
        self.config = self._coerce_config(config)
        self.reward_config = getattr(self.config, "reward", None) or RewardConfig()
        if isinstance(self.reward_config, Mapping):
            self.reward_config = RewardConfig(**dict(self.reward_config))
        self.metadata = dict(self.metadata)
        self.metadata["render_fps"] = int(self.config.render_fps)

        self.map_spec = self._resolve_map(map_spec, json_path)
        errors = validate_map(self.map_spec)
        if errors:
            raise MapValidationError(errors, self.map_spec.name)

        self.grid = Grid(self.map_spec, self.config)
        self.width: int = int(self.map_spec.width)
        self.height: int = int(self.map_spec.height)
        self.map_name: str = str(self.map_spec.name)
        self.json_path: Optional[str] = str(json_path) if json_path is not None else None
        self.battery_max: float = float(self.map_spec.battery) if self.map_spec.battery else float(self.config.battery_max)
        # 地图 JSON 的 max_steps 是默认值；调用方显式传入非默认 EnvConfig(max_steps=...)
        # 时（UI 的 --max-steps、训练脚本）允许覆盖，方便做短回合调试/训练。
        default_max_steps = int(EnvConfig().max_steps)
        explicit_override = (config is not None
                             and int(self.config.max_steps) != default_max_steps)
        if explicit_override:
            self.max_steps = int(self.config.max_steps)
        else:
            self.max_steps = int(self.map_spec.max_steps) if self.map_spec.max_steps else default_max_steps

        self.action_space = spaces.Discrete(N_ACTIONS)
        self.observation_space = spaces.Box(
            low=observation_space_low(),
            high=observation_space_high(),
            dtype=np.float32,
        )

        self._default_seed: int = int(seed if seed is not None else self.config.seed)
        self._first_reset: bool = True
        self._episode_seed: Optional[int] = None
        self._state: Optional[EnvState] = None
        self._terminated_reason: str = ""
        self._success: bool = False
        self._renderer: Any = None
        self._renderer_checked: bool = False

    # ------------------------------------------------------------------ 初始化辅助
    @staticmethod
    def _coerce_config(value: Optional[Union[EnvConfig, Mapping[str, Any]]]) -> EnvConfig:
        if value is None:
            return EnvConfig()
        if isinstance(value, EnvConfig):
            return value
        if isinstance(value, Mapping):
            return EnvConfig(**dict(value))
        raise TypeError(f"config 必须是 EnvConfig 或 dict，实际 {type(value).__name__}")

    def _resolve_map(self, map_spec: Any, json_path: Any) -> MapSpec:
        if json_path is not None:
            return load_map(json_path)
        if isinstance(map_spec, MapSpec):
            return map_spec
        if isinstance(map_spec, Mapping):
            spec = MapSpec.from_dict(map_spec)
            validate_map(spec, raise_on_error=True, source=spec.name)
            return spec
        if isinstance(map_spec, (str, Path)):
            path = Path(map_spec)
            if path.suffix.lower() == ".json" or path.is_file():
                return load_map(path)
            raise FileNotFoundError(f"地图文件不存在: {path}")
        if map_spec is not None:
            raise TypeError(f"不支持的 map_spec 类型: {type(map_spec).__name__}")
        # 默认地图：优先 practice_01，缺失时生成一张确定性随机地图
        if DEFAULT_MAP_PATH.is_file():
            return load_map(DEFAULT_MAP_PATH)
        return make_random_map(seed=self.config.seed)

    # --------------------------------------------------------------- Gymnasium API
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        """重置环境，返回 (observation, info)。"""
        if seed is None and isinstance(options, Mapping) and "seed" in options:
            seed = int(options["seed"])
        if seed is None:
            if self._first_reset:
                seed = self._default_seed
            elif self.np_random is not None:
                seed = int(self.np_random.integers(0, 2 ** 31 - 1))
            else:  # pragma: no cover - 兜底
                seed = self._default_seed
        self._first_reset = False
        self._episode_seed = int(seed)
        super().reset(seed=self._episode_seed)

        self.grid.reset_dust()
        self.grid.reset_obstacles()
        robot = self.grid.robot_start
        self._success = False
        self._terminated_reason = ""
        self._state = EnvState(
            width=self.width,
            height=self.height,
            walls=self.grid.walls,
            dust=self.grid.dust,
            charger=self.grid.charger,
            robot=robot,
            obstacles=self.grid.obstacles,
            battery=self.battery_max,
            battery_max=self.battery_max,
            steps=0,
            max_steps=self.max_steps,
            collisions=0,
            total_dust=self.grid.initial_dust,
            cleaned=0,
            cumulative_reward=0.0,
            last_reward=0.0,
            need_return=False,
            returned_to_charger=False,
            done=False,
            policy_name=self.policy_name,
        )
        return self._observation(), self._build_info()

    def step(self, action: int):
        """执行一个动作，返回 (observation, reward, terminated, truncated, info)。"""
        if self._state is None:
            raise RuntimeError("step 之前必须先调用 reset()")
        if self._state.done:
            return self._observation(), 0.0, True, False, self._build_info()

        state = self._state
        cfg = self.config
        rc = self.reward_config
        state.steps += 1
        reward = 0.0
        terminated = False
        truncated = False
        reason = ""

        act = int(action) if isinstance(action, (int, np.integer)) and not isinstance(action, bool) else None
        if act is None or not 0 <= act < config.N_ACTIONS:
            reward += float(rc.invalid_action)
            self._terminated_reason = "invalid_action"
        else:
            reward += float(rc.step)
            robot = state.robot
            moved = False
            if act in config.ACTION_DELTAS:
                dx, dy = config.ACTION_DELTAS[act]
                nx, ny = robot[0] + dx, robot[1] + dy
                state.battery = max(0.0, state.battery - float(cfg.move_cost))
                if self.grid.is_blocked(nx, ny, include_obstacles=True):
                    state.collisions += 1
                    reward += float(rc.collision)
                else:
                    state.robot = (int(nx), int(ny))
                    moved = True
            else:  # ACTION_CLEAN
                state.battery = max(0.0, state.battery - float(cfg.clean_cost))
                if self.grid.clear_dust(*state.robot):
                    state.cleaned += 1
                    reward += float(rc.dust)
                else:
                    reward += float(rc.clean_empty)

            # 停在充电座上补充电量（无论本步是移动回来还是原地清扫）
            if state.robot == state.charger:
                state.battery = min(state.battery_max,
                                    state.battery + float(cfg.charge_rate))

            # 低电量返航标记（一旦触发就保持）
            if not state.need_return and state.battery_ratio <= float(cfg.low_battery_threshold):
                state.need_return = True

            if state.dust_left <= 0:
                self._success = True
                terminated = True
                reason = "all_cleaned"
                reward += float(rc.all_cleaned)
            elif state.battery <= 0.0:
                terminated = True
                reason = "battery_depleted"
                reward += float(rc.battery_depleted)
            elif (state.need_return and state.robot == state.charger
                  and state.battery >= state.battery_max):
                terminated = True
                reason = "returned_to_charger"
                state.returned_to_charger = True
                reward += float(rc.low_battery_return)

            if not terminated:
                self.grid.move_obstacles(state.robot, self.np_random)

            if not terminated and state.steps >= state.max_steps:
                truncated = True
                reason = "max_steps"
        if not terminated and not truncated:
            # 非法动作不推进障碍，但仍在步数上限时截断
            if act is None or not 0 <= act < config.N_ACTIONS:
                if state.steps >= state.max_steps:
                    truncated = True
                    reason = "max_steps"

        state.last_reward = float(reward)
        state.cumulative_reward += float(reward)
        state.done = bool(terminated or truncated)
        if terminated or truncated:
            self._terminated_reason = reason or self._terminated_reason
        return self._observation(), float(reward), bool(terminated), bool(truncated), self._build_info()

    # ------------------------------------------------------------------ 状态与 info
    @property
    def state(self) -> EnvState:
        if self._state is None:
            self.reset()
        assert self._state is not None
        return self._state

    @property
    def policy_name(self) -> str:
        return str(getattr(self, "_policy_name", "manual"))

    @policy_name.setter
    def policy_name(self, value: str) -> None:
        self._policy_name = str(value)
        if getattr(self, "_state", None) is not None:
            self._state.policy_name = self._policy_name

    def _observation(self) -> np.ndarray:
        return encode_observation(self)

    def action_masks(self) -> np.ndarray:
        """返回合法动作掩码（当前实现所有动作都合法）。"""
        return np.ones(config.N_ACTIONS, dtype=bool)

    def _build_info(self) -> Dict[str, Any]:
        state = self._state
        if state is None:  # pragma: no cover - reset 后才会调用
            raise RuntimeError("环境尚未 reset")
        return {
            "policy_name": state.policy_name,
            "battery": float(state.battery),
            "battery_max": float(state.battery_max),
            "battery_ratio": float(state.battery_ratio),
            "cleaned_ratio": float(state.cleaned_ratio),
            "dust_left": int(state.dust_left),
            "dust_ratio": float(state.dust_left) / float(max(1, state.total_dust)),
            "collisions": int(state.collisions),
            "steps": int(state.steps),
            "max_steps": int(state.max_steps),
            "total_dust": int(state.total_dust),
            "cleaned": int(state.cleaned),
            "need_return": bool(state.need_return),
            "returned": bool(state.returned_to_charger),
            "success": bool(self._success),
            "terminated_reason": str(self._terminated_reason),
            "robot": tuple(state.robot),
            "charger": tuple(state.charger),
            "obstacles": [(int(o.x), int(o.y)) for o in state.obstacles],
        }

    # --------------------------------------------------------------------- 渲染
    def render(self) -> Optional[np.ndarray]:
        if self.render_mode is None:
            return None
        if self._state is None:
            self.reset()
        if self._renderer is None and not self._renderer_checked:
            self._renderer = self._create_renderer()
            self._renderer_checked = True
        if self._renderer is None:
            return None
        frame = self._renderer.render()
        if self.render_mode == "rgb_array":
            return frame
        return None

    def _create_renderer(self) -> Any:
        try:
            module = importlib.import_module("sweeper_rl.render")
        except Exception:
            module = None
        if module is not None:
            for factory_name in ("create_renderer", "make_renderer"):
                factory = getattr(module, factory_name, None)
                if callable(factory):
                    try:
                        renderer = factory(self, self.render_mode)
                    except TypeError:
                        renderer = factory(self)
                    if renderer is not None and hasattr(renderer, "render"):
                        return renderer
            renderer_cls = getattr(module, "Renderer", None)
            if isinstance(renderer_cls, type):
                try:
                    renderer = renderer_cls(self, self.render_mode)
                except TypeError:
                    renderer = renderer_cls(self)
                if hasattr(renderer, "render"):
                    return renderer
        return _SimpleRenderer(self, self.render_mode)

    def close(self) -> None:
        if self._renderer is not None:
            closer = getattr(self._renderer, "close", None)
            if callable(closer):
                try:
                    closer()
                except Exception:
                    pass
            self._renderer = None

    # ------------------------------------------------------------------ 其他便捷
    def set_policy_name(self, name: str) -> None:
        self.policy_name = name

    def clone(self) -> "SweeperEnv":
        """复制环境配置并重置为相同种子（用于评测/调试）。"""
        env = SweeperEnv(map_spec=self.map_spec, config=self.config,
                         render_mode=None, seed=self._episode_seed)
        return env

    def __repr__(self) -> str:  # pragma: no cover - 调试用
        return (f"SweeperEnv(map={self.map_name!r}, size={self.width}x{self.height}, "
                f"battery={self.battery_max:g}, max_steps={self.max_steps})")


class _SimpleRenderer:
    """在 sweeper_rl/render.py 不可用时的最小 pygame 渲染器（懒加载）。"""

    def __init__(self, env: SweeperEnv, mode: str) -> None:
        try:
            import pygame
        except Exception as exc:  # pragma: no cover - pygame 已安装
            raise RuntimeError("渲染需要 pygame") from exc
        self.pygame = pygame
        self.env = env
        self.mode = mode
        self.cell = int(config.CELL_SIZE)
        self.width = env.width * self.cell
        self.height = env.height * self.cell
        pygame.init()
        if mode == "human":
            self.screen = pygame.display.set_mode((self.width, self.height))
            pygame.display.set_caption(f"Sweeper RL - {env.map_name}")
            self.surface = self.screen
        else:
            self.surface = pygame.Surface((self.width, self.height))
        self.clock = pygame.time.Clock()

    def _rect(self, x: int, y: int):
        return self.pygame.Rect(x * self.cell, y * self.cell, self.cell, self.cell)

    def render(self) -> Optional[np.ndarray]:
        pygame = self.pygame
        state = self.env.state
        colors = config.COLORS
        self.surface.fill(colors["floor"])
        for y in range(self.env.height):
            for x in range(self.env.width):
                rect = self._rect(x, y)
                if bool(state.walls[y, x]):
                    pygame.draw.rect(self.surface, colors["wall"], rect)
                    pygame.draw.rect(self.surface, colors["wall_edge"], rect, 1)
                elif (x, y) == state.charger:
                    pygame.draw.rect(self.surface, colors["charger"], rect.inflate(-6, -6))
                elif bool(state.dust[y, x]):
                    pygame.draw.circle(self.surface, colors["dust"], rect.center,
                                       max(2, self.cell // 5))
                pygame.draw.rect(self.surface, colors["grid"], rect, 1)
        for obs in state.obstacles:
            rect = self._rect(int(obs.x), int(obs.y))
            pygame.draw.circle(self.surface, colors["obstacle"], rect.center,
                               max(3, self.cell // 2 - 5))
        rect = self._rect(int(state.robot[0]), int(state.robot[1]))
        pygame.draw.circle(self.surface, colors["robot"], rect.center,
                           max(3, self.cell // 2 - 6))
        if self.mode == "human":
            pygame.event.pump()
            pygame.display.flip()
            self.clock.tick(int(self.env.metadata.get("render_fps", 10)))
            return None
        array = pygame.surfarray.array3d(self.surface)
        return np.transpose(array, (1, 0, 2)).astype(np.uint8, copy=True)

    def close(self) -> None:
        try:
            self.pygame.display.quit()
        except Exception:
            pass


__all__ = ["SweeperEnv", "DEFAULT_MAP_PATH"]
