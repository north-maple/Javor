"""全局常量与配置。

动作编号、格子编码、观察维度、奖励与默认参数在此统一定义。
其余模块必须从这里导入，不得自行硬编码，以保证手动模式、训练和测试使用同一套规则。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

# --------------------------------------------------------------------------
# 格子编码（静态地图与观察共用）
# --------------------------------------------------------------------------
EMPTY = 0      # 可通行地面
WALL = 1       # 墙壁
DUST = 2       # 灰尘
CHARGER = 3    # 充电座
OBSTACLE = 4   # 动态障碍所在格子（仅观察/渲染时使用）

CELL_NAMES: Dict[int, str] = {
    EMPTY: "empty", WALL: "wall", DUST: "dust", CHARGER: "charger", OBSTACLE: "obstacle",
}

# --------------------------------------------------------------------------
# 动作空间（Discrete(5)）：上下左右移动 + 原地清扫
# --------------------------------------------------------------------------
ACTION_UP, ACTION_DOWN, ACTION_LEFT, ACTION_RIGHT, ACTION_CLEAN = range(5)
N_ACTIONS = 5
ACTION_NAMES: Tuple[str, ...] = ("up", "down", "left", "right", "clean")
ACTION_DELTAS: Dict[int, Tuple[int, int]] = {
    ACTION_UP: (0, -1),
    ACTION_DOWN: (0, 1),
    ACTION_LEFT: (-1, 0),
    ACTION_RIGHT: (1, 0),
}
# 键盘映射（手动模式）
KEY_ACTIONS: Dict[str, int] = {
    "up": ACTION_UP, "w": ACTION_UP,
    "down": ACTION_DOWN, "s": ACTION_DOWN,
    "left": ACTION_LEFT, "a": ACTION_LEFT,
    "right": ACTION_RIGHT, "d": ACTION_RIGHT,
    "space": ACTION_CLEAN, "e": ACTION_CLEAN,
}

# --------------------------------------------------------------------------
# 观察空间：5x5 局部视野的多通道平面 + 全局标量特征
# --------------------------------------------------------------------------
VIEW_SIZE = 5
OBS_CHANNELS: Tuple[str, ...] = ("wall", "dust", "charger", "obstacle", "out_of_bounds")
N_OBS_CHANNELS = len(OBS_CHANNELS)
OBS_EXTRA: Tuple[str, ...] = (
    "battery_ratio",      # 剩余电量 / 最大电量
    "cleaned_ratio",      # 已清扫比例
    "dust_ratio",         # 剩余灰尘比例
    "charger_dx",         # 充电座相对方向（归一化到 [-1,1]）
    "charger_dy",
    "robot_x",            # 机器人位置归一化到 [0,1]
    "robot_y",
)
OBS_DIM = VIEW_SIZE * VIEW_SIZE * N_OBS_CHANNELS + len(OBS_EXTRA)

# --------------------------------------------------------------------------
# 奖励配置
# --------------------------------------------------------------------------
@dataclass
class RewardConfig:
    step: float = -0.05            # 每步固定代价
    dust: float = 10.0             # 清扫一格灰尘奖励
    collision: float = -2.0        # 撞墙 / 撞动态障碍
    clean_empty: float = -0.5      # 在无灰尘处清扫（无效动作）
    low_battery_return: float = 10.0   # 低电量后成功回到充电座
    battery_depleted: float = -20.0    # 电量耗尽
    all_cleaned: float = 20.0      # 全部清扫完成
    invalid_action: float = -1.0   # 动作编号非法


# --------------------------------------------------------------------------
# 环境参数
# --------------------------------------------------------------------------
@dataclass
class EnvConfig:
    battery_max: float = 100.0
    move_cost: float = 1.0         # 普通移动耗电
    clean_cost: float = 1.0        # 清扫耗电
    charge_rate: float = 5.0       # 停在充电座上每步补充电量
    max_steps: int = 400
    low_battery_threshold: float = 0.35   # 电量低于该比例进入返航模式
    dust_density: float = 0.12     # 随机生成地图时的灰尘比例
    obstacle_speed: int = 1        # 动态障碍每步移动的格数
    seed: int = 0
    render_fps: int = 10


# --------------------------------------------------------------------------
# 渲染配色（pygame）
# --------------------------------------------------------------------------
COLORS: Dict[str, Tuple[int, int, int]] = {
    "bg": (24, 26, 32),
    "panel_bg": (33, 36, 46),
    "panel_line": (58, 62, 78),
    "text": (235, 235, 240),
    "text_dim": (160, 165, 180),
    "accent": (90, 200, 255),
    "good": (80, 200, 120),
    "warn": (235, 180, 70),
    "bad": (220, 80, 80),
    "wall": (52, 55, 68),
    "wall_edge": (72, 76, 92),
    "floor": (245, 245, 248),
    "floor_alt": (236, 238, 242),
    "dust": (196, 148, 74),
    "dust_light": (222, 186, 120),
    "charger": (60, 180, 130),
    "obstacle": (205, 70, 70),
    "obstacle_edge": (240, 120, 120),
    "robot": (48, 116, 232),
    "robot_light": (120, 176, 255),
    "grid": (214, 217, 224),
    "trail": (170, 200, 240),
}

CELL_SIZE = 42        # 单格像素
PANEL_WIDTH = 360     # 右侧信息面板宽度
WINDOW_MIN_SIZE = (900, 620)
