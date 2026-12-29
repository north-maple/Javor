"""观察编码：5x5 多通道局部视野 + 7 个全局标量。

布局（按 config.OBS_CHANNELS / OBS_EXTRA 的顺序，展平为一维）：

    通道 0 wall          当前格是墙
    通道 1 dust          当前格有灰尘
    通道 2 charger       当前格是充电座
    通道 3 obstacle      当前格有动态障碍
    通道 4 out_of_bounds 当前格在地图外
    （每个通道 5x5=25 个 0/1 值，通道优先展平）

    标量 battery_ratio   剩余电量 / 最大电量          [0, 1]
    标量 cleaned_ratio   已清扫比例                    [0, 1]
    标量 dust_ratio      剩余灰尘 / 初始灰尘           [0, 1]
    标量 charger_dx      充电座相对机器人的 x 方向      [-1, 1]
    标量 charger_dy      充电座相对机器人的 y 方向      [-1, 1]
    标量 robot_x         机器人 x 坐标归一化            [0, 1]
    标量 robot_y         机器人 y 坐标归一化            [0, 1]
"""
from __future__ import annotations

from typing import Any, Optional, Tuple, Union

import numpy as np

from .config import N_OBS_CHANNELS, OBS_CHANNELS, OBS_DIM, OBS_EXTRA, VIEW_SIZE
from .state import EnvState

Coord = Tuple[int, int]


def _resolve_state(env_or_state: Any) -> Tuple[EnvState, Any]:
    """同时接受 SweeperEnv 与 EnvState，返回 (state, grid)。"""
    if isinstance(env_or_state, EnvState):
        state = env_or_state
        grid = getattr(env_or_state, "grid", None)
        return state, grid
    state = getattr(env_or_state, "state", None)
    if state is None:
        raise TypeError("encode_observation 需要 SweeperEnv 或 EnvState")
    return state, getattr(env_or_state, "grid", None)


def encode_observation(env: Any) -> np.ndarray:
    """把环境状态编码为 float32 的 (OBS_DIM,) 向量。"""
    state, grid = _resolve_state(env)
    obs = np.zeros(int(OBS_DIM), dtype=np.float32)

    half = VIEW_SIZE // 2
    rx, ry = int(state.robot[0]), int(state.robot[1])
    arena = np.zeros((VIEW_SIZE, VIEW_SIZE, N_OBS_CHANNELS), dtype=np.float32)
    walls = state.walls
    height, width = state.height, state.width

    obstacle_positions = {(int(o.x), int(o.y)) for o in state.obstacles}
    charger = (int(state.charger[0]), int(state.charger[1]))

    for vy in range(VIEW_SIZE):
        for vx in range(VIEW_SIZE):
            x = rx + vx - half
            y = ry + vy - half
            if x < 0 or y < 0 or x >= width or y >= height:
                arena[vy, vx, OBS_CHANNELS.index("out_of_bounds")] = 1.0
                continue
            if bool(walls[y, x]):
                arena[vy, vx, 0] = 1.0
            if bool(state.dust[y, x]):
                arena[vy, vx, 1] = 1.0
            if (x, y) == charger:
                arena[vy, vx, 2] = 1.0
            if (x, y) in obstacle_positions:
                arena[vy, vx, 3] = 1.0

    # (H, W, C) -> (C, H, W) -> 通道优先展平
    obs[: VIEW_SIZE * VIEW_SIZE * N_OBS_CHANNELS] = arena.transpose(2, 0, 1).reshape(-1)

    total_dust = max(1, int(state.total_dust))
    denom_x = max(1, int(width) - 1)
    denom_y = max(1, int(height) - 1)
    extras = (
        float(state.battery_ratio),
        float(state.cleaned_ratio),
        float(state.dust_left) / float(total_dust),
        float(charger[0] - rx) / float(denom_x),
        float(charger[1] - ry) / float(denom_y),
        float(rx) / float(denom_x),
        float(ry) / float(denom_y),
    )
    obs[VIEW_SIZE * VIEW_SIZE * N_OBS_CHANNELS:] = np.asarray(extras, dtype=np.float32)
    return np.clip(obs, -1.0, 1.0).astype(np.float32, copy=False)


def decode_observation(obs: np.ndarray) -> dict:
    """把观察向量拆回便于测试/调试的字典（不含 out_of_bounds 以外的语义）。"""
    obs = np.asarray(obs, dtype=np.float32).reshape(-1)
    grid_size = VIEW_SIZE * VIEW_SIZE
    channels = {}
    for i, name in enumerate(OBS_CHANNELS):
        channels[name] = obs[i * grid_size:(i + 1) * grid_size].reshape(
            VIEW_SIZE, VIEW_SIZE
        )
    extras = obs[grid_size * N_OBS_CHANNELS:]
    scalars = {name: float(extras[i]) for i, name in enumerate(OBS_EXTRA)}
    return {"channels": channels, "scalars": scalars}


def observation_space_low() -> np.ndarray:
    """观察空间下界：标量含负方向，其余为 0。"""
    low = np.zeros(int(OBS_DIM), dtype=np.float32)
    offset = VIEW_SIZE * VIEW_SIZE * N_OBS_CHANNELS
    low[offset + OBS_EXTRA.index("charger_dx")] = -1.0
    low[offset + OBS_EXTRA.index("charger_dy")] = -1.0
    return low


def observation_space_high() -> np.ndarray:
    return np.ones(int(OBS_DIM), dtype=np.float32)


__all__ = [
    "decode_observation",
    "encode_observation",
    "observation_space_high",
    "observation_space_low",
]
