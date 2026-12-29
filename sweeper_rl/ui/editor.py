"""地图编辑器（T6 提高项）。

可视化编辑扫地机器人地图：不改代码即可调整地图尺寸、灰尘密度、墙密度、
动态障碍数量/速度、电池容量与步数上限；用鼠标绘制墙/地面/灰尘/充电座/
机器人/障碍，保存为 CONTRACT.md 第 7 节约定的 JSON，并立即用 SweeperEnv
载入跑 1 回合随机策略做自检。

窗口模式::

    python -m sweeper_rl.ui.editor --map data/maps/practice_01.json
    python -m sweeper_rl.ui.editor --out data/maps/my_map.json --width 16 --height 12

无窗口自检（CI / 无桌面）::

    SDL_VIDEODRIVER=dummy python -m sweeper_rl.ui.editor --selftest \
        --out runs/editor/selftest.json --screenshot runs/editor/selftest.png

快捷键：1-6 选工具，左键绘制、右键擦除，G 生成随机地图，S 保存并自检，
L 载入下一张地图，C 清空，T 重新自检，F2 截屏，ESC 退出。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame

from sweeper_rl.config import COLORS
from sweeper_rl.env import SweeperEnv
from sweeper_rl.maps import (
    DEFAULT_LEGEND,
    MapSpec,
    MapValidationError,
    ObstacleSpec,
    list_maps,
    load_map,
    make_random_map,
    save_map,
    validate_map,
)
from sweeper_rl.render import FontBook

WINDOW_SIZE: Tuple[int, int] = (1280, 840)
MIN_SIZE: Tuple[int, int] = (1080, 720)
PANEL_WIDTH: int = 420
HEADER_H: int = 62
CELL_MIN: int = 6

#: (工具键, 中文名, 英文名)
TOOLS: Tuple[Tuple[str, str, str], ...] = (
    ("wall", "墙", "Wall"),
    ("floor", "地面", "Floor"),
    ("dust", "灰尘", "Dust"),
    ("charger", "充电座", "Charger"),
    ("robot", "机器人", "Robot"),
    ("obstacle", "障碍", "Obstacle"),
)
TOOL_KEYS: Dict[int, str] = {
    pygame.K_1: "wall",
    pygame.K_2: "floor",
    pygame.K_3: "dust",
    pygame.K_4: "charger",
    pygame.K_5: "robot",
    pygame.K_6: "obstacle",
}
DIRECTIONS: Tuple[Tuple[int, int], ...] = ((1, 0), (0, 1), (-1, 0), (0, -1))
DEFAULT_OUT = "data/maps/editor_custom.json"
MAX_OBSTACLES = 8


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------
def _clamp(value: float, lo: float, hi: float) -> float:
    return lo if value < lo else hi if value > hi else value


def _mix(c1: Sequence[int], c2: Sequence[int], t: float) -> Tuple[int, int, int]:
    t = _clamp(float(t), 0.0, 1.0)
    return tuple(int(round(a + (b - a) * t)) for a, b in zip(c1[:3], c2[:3]))


def _find_free(walls: np.ndarray, preferred: Tuple[int, int],
               avoid: Sequence[Tuple[int, int]]) -> Tuple[int, int]:
    """离 preferred 最近的空闲格（不是墙、不在 avoid 中）。"""
    h, w = walls.shape
    best: Optional[Tuple[int, Tuple[int, int]]] = None
    blocked = set(avoid)
    for y in range(h):
        for x in range(w):
            if walls[y, x] or (x, y) in blocked:
                continue
            dist = abs(x - preferred[0]) + abs(y - preferred[1])
            if best is None or dist < best[0]:
                best = (dist, (x, y))
    if best is None:
        for y in range(1, h - 1):
            for x in range(1, w - 1):
                if not walls[y, x]:
                    return x, y
        return 1, 1
    return best[1]


# ---------------------------------------------------------------------------
# 地图数据模型
# ---------------------------------------------------------------------------
@dataclass
class EditorState:
    """编辑器内存中的地图（与 MapSpec 一一对应，另有生成参数）。"""

    name: str = "editor_map"
    width: int = 14
    height: int = 10
    walls: np.ndarray = field(default_factory=lambda: np.zeros((10, 14), dtype=bool))
    dust: np.ndarray = field(default_factory=lambda: np.zeros((10, 14), dtype=bool))
    charger: Tuple[int, int] = (1, 1)
    robot: Tuple[int, int] = (2, 1)
    obstacles: List[Dict[str, int]] = field(default_factory=list)
    battery: int = 100
    max_steps: int = 320
    dust_density: float = 0.15
    wall_density: float = 0.10
    n_obstacles: int = 2
    obstacle_speed: int = 1

    # ------------------------------------------------------------------ 构造
    @classmethod
    def blank(cls, width: int = 14, height: int = 10) -> "EditorState":
        width = max(5, int(width))
        height = max(5, int(height))
        walls = np.ones((height, width), dtype=bool)
        walls[1:-1, 1:-1] = False
        charger = (1, 1)
        robot = (2, 1) if width > 4 else (1, 2)
        if robot == charger:
            robot = (1, 2)
        return cls(width=width, height=height, walls=walls,
                   dust=np.zeros((height, width), dtype=bool),
                   charger=charger, robot=robot)

    @classmethod
    def from_spec(cls, spec: MapSpec) -> "EditorState":
        layers = spec.layers()
        state = cls(
            name=spec.name,
            width=int(spec.width),
            height=int(spec.height),
            walls=layers.walls.copy(),
            dust=layers.dust.copy(),
            charger=(int(layers.charger[0]), int(layers.charger[1])),
            robot=(int(layers.robot[0]), int(layers.robot[1])),
            obstacles=[dict(o.to_dict(), x=int(o.x), y=int(o.y)) for o in spec.obstacles],
            battery=int(spec.battery),
            max_steps=int(spec.max_steps),
        )
        free = max(1, state.free_count())
        state.dust_density = round(state.dust_count() / free, 3)
        interior = max(1, (state.width - 2) * (state.height - 2))
        state.wall_density = round(state.wall_count() / interior, 3)
        state.n_obstacles = min(MAX_OBSTACLES, len(state.obstacles))
        speeds = [int(o.get("speed", 1)) for o in state.obstacles]
        state.obstacle_speed = max(speeds) if speeds else 1
        return state

    @classmethod
    def generate(cls, *, width: int = 14, height: int = 10,
                 dust_density: float = 0.15, wall_density: float = 0.10,
                 n_obstacles: int = 2, obstacle_speed: int = 1,
                 battery: int = 100, max_steps: int = 320,
                 seed: int = 0, name: str = "editor_map") -> "EditorState":
        width = max(5, int(width))
        height = max(5, int(height))
        spec = make_random_map(width, height, dust_density=float(dust_density),
                               n_obstacles=int(n_obstacles), seed=int(seed), name=name)
        spec.battery = int(battery)
        spec.max_steps = int(max_steps)
        state = cls.from_spec(spec)
        state.dust_density = float(dust_density)
        state.wall_density = float(wall_density)
        state.n_obstacles = int(n_obstacles)
        state.obstacle_speed = int(obstacle_speed)
        state.apply_wall_density(int(seed))
        state.apply_obstacle_speed()
        return state

    # ------------------------------------------------------------------ 查询
    def dust_count(self) -> int:
        return int(self.dust.sum())

    def wall_count(self) -> int:
        return int(self.walls.sum())

    def free_count(self) -> int:
        return int((~self.walls).sum())

    def obstacle_at(self, x: int, y: int) -> Optional[Dict[str, int]]:
        for obs in self.obstacles:
            if int(obs["x"]) == x and int(obs["y"]) == y:
                return obs
        return None

    def remove_obstacle(self, x: int, y: int) -> None:
        self.obstacles = [o for o in self.obstacles if not (int(o["x"]) == x and int(o["y"]) == y)]

    # ------------------------------------------------------------------ 编辑
    def paint(self, tool: str, x: int, y: int) -> bool:
        if not (0 <= x < self.width and 0 <= y < self.height):
            return False
        border = x in (0, self.width - 1) or y in (0, self.height - 1)
        if tool == "wall":
            if border or (x, y) in (self.robot, self.charger):
                return False
            self.walls[y, x] = True
            self.dust[y, x] = False
            self.remove_obstacle(x, y)
            return True
        if border:
            return False
        if tool == "floor":
            self.walls[y, x] = False
            self.dust[y, x] = False
            self.remove_obstacle(x, y)
            return True
        if tool == "dust":
            if self.walls[y, x] or (x, y) in (self.robot, self.charger):
                return False
            self.dust[y, x] = True
            return True
        if tool in ("robot", "charger"):
            if self.walls[y, x]:
                return False
            self.place_actor(tool, x, y)
            return True
        if tool == "obstacle":
            if self.walls[y, x] or (x, y) in (self.robot, self.charger):
                return False
            if self.obstacle_at(x, y) is not None or len(self.obstacles) >= MAX_OBSTACLES:
                return False
            dx, dy = DIRECTIONS[len(self.obstacles) % len(DIRECTIONS)]
            self.obstacles.append({"x": x, "y": y, "dx": dx, "dy": dy,
                                   "speed": int(self.obstacle_speed), "mode": "patrol"})
            self.dust[y, x] = False
            return True
        return False

    def erase(self, x: int, y: int) -> bool:
        if not (0 <= x < self.width and 0 <= y < self.height):
            return False
        if x in (0, self.width - 1) or y in (0, self.height - 1):
            return False
        self.walls[y, x] = False
        self.dust[y, x] = False
        self.remove_obstacle(x, y)
        return True

    def place_actor(self, which: str, x: int, y: int) -> None:
        here = (int(x), int(y))
        if which == "robot":
            old = self.robot
            if here == self.charger:
                self.charger = old if old != here else self.charger
            self.robot = here
        else:
            old = self.charger
            if here == self.robot:
                self.robot = old if old != here else self.robot
            self.charger = here
        self.dust[y, x] = False
        self.remove_obstacle(x, y)
        if self.robot == self.charger:  # 兜底：两角色绝不能重叠
            self.robot = _find_free(self.walls, self.robot, [self.charger])

    def resized(self, new_w: int, new_h: int) -> "EditorState":
        new_w = max(5, min(30, int(new_w)))
        new_h = max(5, min(24, int(new_h)))
        new = EditorState.blank(new_w, new_h)
        new.name = self.name
        new.battery = self.battery
        new.max_steps = self.max_steps
        new.dust_density = self.dust_density
        new.wall_density = self.wall_density
        new.n_obstacles = self.n_obstacles
        new.obstacle_speed = self.obstacle_speed
        mw, mh = min(new_w, self.width), min(new_h, self.height)
        new.walls[0:mh, 0:mw] = self.walls[0:mh, 0:mw]
        new.dust[0:mh, 0:mw] = self.dust[0:mh, 0:mw]
        new.walls[0, :] = new.walls[-1, :] = True
        new.walls[:, 0] = new.walls[:, -1] = True
        new.dust[new.walls] = False
        new.charger = _find_free(new.walls, self.charger, [])
        new.robot = _find_free(new.walls, self.robot, [new.charger])
        seen = set()
        for obs in self.obstacles:
            pos = (int(obs["x"]), int(obs["y"]))
            if not (0 <= pos[0] < new_w and 0 <= pos[1] < new_h):
                continue
            if new.walls[pos[1], pos[0]] or pos in (new.charger, new.robot) or pos in seen:
                continue
            seen.add(pos)
            new.obstacles.append(dict(obs))
        return new

    # ------------------------------------------------------------------ 生成
    def apply_obstacle_speed(self) -> None:
        for obs in self.obstacles:
            obs["speed"] = int(self.obstacle_speed)

    def apply_wall_density(self, seed: int = 0) -> None:
        """在 make_random_map 的结果上追加墙，保持机器人/灰尘/充电座/障碍连通。"""
        target = int(round((self.width - 2) * (self.height - 2) * float(self.wall_density)))
        need = max(0, target - int(self.walls[1:-1, 1:-1].sum()))
        if need <= 0:
            return
        rng = np.random.default_rng(int(seed) * 7919 + 13)
        blocked = {self.robot, self.charger}
        candidates = [
            (x, y)
            for y in range(1, self.height - 1)
            for x in range(1, self.width - 1)
            if not self.walls[y, x] and (x, y) not in blocked
            and self.obstacle_at(x, y) is None
        ]
        rng.shuffle(candidates)
        added = 0
        for x, y in candidates:
            if added >= need:
                break
            had_dust = bool(self.dust[y, x])
            self.walls[y, x] = True
            self.dust[y, x] = False
            if self.connected():
                added += 1
            else:
                self.walls[y, x] = False
                self.dust[y, x] = had_dust

    def connected(self) -> bool:
        h, w = self.height, self.width
        sx, sy = self.robot
        if self.walls[sy, sx]:
            return False
        seen = np.zeros((h, w), dtype=bool)
        seen[sy, sx] = True
        queue = deque([(sx, sy)])
        while queue:
            x, y = queue.popleft()
            for dx, dy in DIRECTIONS:
                nx, ny = x + dx, y + dy
                if 0 <= nx < w and 0 <= ny < h and not seen[ny, nx] and not self.walls[ny, nx]:
                    seen[ny, nx] = True
                    queue.append((nx, ny))
        cx, cy = self.charger
        if not seen[cy, cx]:
            return False
        ys, xs = np.nonzero(self.dust)
        for y, x in zip(ys, xs):
            if not seen[y, x]:
                return False
        for obs in self.obstacles:
            if not seen[int(obs["y"]), int(obs["x"])]:
                return False
        return True

    # ------------------------------------------------------------------ 导出
    def to_spec(self) -> MapSpec:
        rows: List[str] = []
        for y in range(self.height):
            chars: List[str] = []
            for x in range(self.width):
                if self.walls[y, x]:
                    chars.append("#")
                elif (x, y) == self.charger:
                    chars.append("C")
                elif (x, y) == self.robot:
                    chars.append("R")
                elif self.dust[y, x]:
                    chars.append("D")
                else:
                    chars.append(".")
            rows.append("".join(chars))
        obstacles = [
            ObstacleSpec(int(o["x"]), int(o["y"]), int(o.get("dx", 1)), int(o.get("dy", 0)),
                         int(o.get("speed", 1)), str(o.get("mode", "patrol")))
            for o in self.obstacles
        ]
        return MapSpec.from_cells(self.name, rows, obstacles,
                                  battery=int(self.battery), max_steps=int(self.max_steps))


# ---------------------------------------------------------------------------
# 自检：保存 → 用 SweeperEnv 载入 → 随机策略跑 1 回合
# ---------------------------------------------------------------------------
def run_selftest(path: os.PathLike, seed: int = 0, max_steps: Optional[int] = None) -> Dict[str, Any]:
    """载入地图并用随机策略跑 1 回合，返回统计字典。失败抛异常。"""
    spec = load_map(path)
    env = SweeperEnv(json_path=path, seed=int(seed))
    try:
        obs, info = env.reset(seed=int(seed))
        env.action_space.seed(int(seed))
        limit = int(max_steps if max_steps is not None else spec.max_steps)
        steps = 0
        total = 0.0
        terminated = truncated = False
        while steps < limit:
            action = int(env.action_space.sample())
            obs, reward, terminated, truncated, info = env.step(action)
            steps += 1
            total += float(reward)
            if terminated or truncated:
                break
        state = env.state
        return {
            "ok": True,
            "path": str(path),
            "map": spec.name,
            "width": int(spec.width),
            "height": int(spec.height),
            "dust": int(spec.layers().dust.sum()),
            "obstacles": len(spec.obstacles),
            "battery": int(spec.battery),
            "max_steps": int(spec.max_steps),
            "steps": int(steps),
            "episode_return": round(float(total), 2),
            "cleaned": int(state.cleaned),
            "cleaned_ratio": round(float(state.cleaned_ratio), 4),
            "collisions": int(state.collisions),
            "battery_left": round(float(state.battery), 1),
            "need_return": bool(state.need_return),
            "returned": bool(state.returned_to_charger),
            "success": bool(info.get("success", False)),
            "terminated_reason": str(info.get("terminated_reason", "")),
        }
    finally:
        env.close()


# ---------------------------------------------------------------------------
# 编辑器界面
# ---------------------------------------------------------------------------
@dataclass
class Slider:
    key: str
    zh: str
    en: str
    lo: float
    hi: float
    step: float
    value: float
    integer: bool = False
    percent: bool = False

    def set_from_x(self, x: float, left: float, width: float) -> bool:
        t = _clamp((x - left) / max(1.0, width), 0.0, 1.0)
        raw = self.lo + t * (self.hi - self.lo)
        snapped = self.lo + round((raw - self.lo) / self.step) * self.step
        snapped = _clamp(snapped, self.lo, self.hi)
        new_value = float(int(round(snapped))) if self.integer else round(float(snapped), 4)
        changed = new_value != self.value
        self.value = new_value
        return changed

    def bump(self, direction: int) -> bool:
        new_value = self.value + direction * self.step
        new_value = _clamp(new_value, self.lo, self.hi)
        new_value = float(int(round(new_value))) if self.integer else round(float(new_value), 4)
        if new_value == self.value:
            return False
        self.value = new_value
        return True

    def display(self) -> str:
        if self.percent:
            return "%d%%" % int(round(self.value * 100))
        if self.integer:
            return str(int(round(self.value)))
        return "%.2f" % self.value


class EditorApp:
    """pygame 地图编辑器窗口。"""

    def __init__(self, args: argparse.Namespace, *, state: Optional[EditorState] = None,
                 headless: bool = False) -> None:
        self.args = args
        self.headless = bool(headless)
        self.out_path = Path(args.out or DEFAULT_OUT)
        self.loaded_path: Optional[Path] = Path(args.map) if args.map else None
        pygame.init()
        pygame.display.set_caption("Sweeper-RL 地图编辑器")
        self.size = WINDOW_SIZE
        flags = 0 if headless else pygame.RESIZABLE
        self.screen = pygame.display.set_mode(self.size, flags)
        self.fonts = FontBook()
        self.clock = pygame.time.Clock()
        self.running = True
        self.tool = "wall"
        self.seed = int(getattr(args, "seed", 0) or 0)
        self.log: Deque[str] = deque(maxlen=3)
        self.state = state if state is not None else self._initial_state()
        self.painting = False
        self.erasing = False
        self.drag_slider: Optional[str] = None
        self.last_cell: Optional[Tuple[int, int]] = None
        self.hover_cell: Optional[Tuple[int, int]] = None
        self.errors: List[str] = []
        self.last_result: Optional[Dict[str, Any]] = None
        self.last_saved: Optional[Path] = None
        self.load_index = -1
        self._tool_rects: List[Tuple[str, pygame.Rect]] = []
        self._slider_rects: Dict[str, pygame.Rect] = {}
        self._button_rects: List[Tuple[str, pygame.Rect]] = []
        self._canvas_rect = pygame.Rect(0, 0, 1, 1)
        self._cell_size = CELL_MIN
        self.sliders: Dict[str, Slider] = self._build_sliders()
        self.log.append(self.t("左键绘制，右键擦除；G 生成，S 保存并自检",
                               "left draw / right erase; G generate, S save"))

    # ------------------------------------------------------------------ 初始化
    def _initial_state(self) -> EditorState:
        args = self.args
        if getattr(args, "map", None):
            try:
                return EditorState.from_spec(load_map(args.map))
            except Exception as exc:  # 文件坏了也要能打开空地图
                self.log.append(self.t("载入失败: %s", "load failed: %s") % (exc,))
        return EditorState.generate(
            width=getattr(args, "width", None) or 14,
            height=getattr(args, "height", None) or 10,
            dust_density=getattr(args, "dust", 0.15),
            wall_density=getattr(args, "walls", 0.10),
            n_obstacles=getattr(args, "obstacles", 2),
            obstacle_speed=getattr(args, "speed", 1),
            battery=getattr(args, "battery", 100),
            max_steps=getattr(args, "max_steps", 320),
            seed=self.seed,
            name=self.out_path.stem,
        )

    def _build_sliders(self) -> Dict[str, Slider]:
        st = self.state
        return {
            "width": Slider("width", "宽度", "Width", 5, 30, 1, st.width, True),
            "height": Slider("height", "高度", "Height", 5, 24, 1, st.height, True),
            "dust_density": Slider("dust_density", "灰尘密度", "Dust density", 0.02, 0.45, 0.01,
                                   st.dust_density, False, True),
            "wall_density": Slider("wall_density", "墙密度", "Wall density", 0.0, 0.35, 0.01,
                                   st.wall_density, False, True),
            "obstacles": Slider("obstacles", "障碍数量", "Obstacles", 0, MAX_OBSTACLES, 1,
                                min(MAX_OBSTACLES, len(st.obstacles)), True),
            "speed": Slider("speed", "障碍速度", "Obstacle speed", 1, 4, 1, st.obstacle_speed, True),
            "battery": Slider("battery", "电池容量", "Battery", 30, 300, 5, st.battery, True),
            "max_steps": Slider("max_steps", "步数上限", "Max steps", 100, 1000, 20, st.max_steps, True),
        }

    def _sync_sliders_from_state(self) -> None:
        st = self.state
        self.sliders["width"].value = float(st.width)
        self.sliders["height"].value = float(st.height)
        self.sliders["battery"].value = float(st.battery)
        self.sliders["max_steps"].value = float(st.max_steps)
        self.sliders["speed"].value = float(st.obstacle_speed)
        self.sliders["obstacles"].value = float(min(MAX_OBSTACLES, len(st.obstacles)))

    # ------------------------------------------------------------------ 文案
    def t(self, zh: str, en: str) -> str:
        return zh if self.fonts.cjk else en

    # ------------------------------------------------------------------ 操作
    def generate(self) -> None:
        try:
            self.state = EditorState.generate(
                width=int(self.sliders["width"].value),
                height=int(self.sliders["height"].value),
                dust_density=float(self.sliders["dust_density"].value),
                wall_density=float(self.sliders["wall_density"].value),
                n_obstacles=int(self.sliders["obstacles"].value),
                obstacle_speed=int(self.sliders["speed"].value),
                battery=int(self.sliders["battery"].value),
                max_steps=int(self.sliders["max_steps"].value),
                seed=self.seed,
                name=self.out_path.stem,
            )
        except (ValueError, MapValidationError) as exc:
            self.log.append(self.t("生成失败: %s", "generate failed: %s")
                            % (str(exc).splitlines()[0],))
            return
        self.seed += 1
        self._sync_sliders_from_state()
        self.errors = validate_map(self.state.to_spec())
        self.log.append(self.t("已生成 %dx%d 随机地图（seed=%d）",
                               "generated %dx%d random map (seed=%d)")
                        % (self.state.width, self.state.height, self.seed - 1))

    def save(self) -> bool:
        path = self.out_path
        spec = self.state.to_spec()
        spec.name = path.stem
        errors = validate_map(spec, source=path)
        if errors:
            self.errors = errors
            self.log.append(self.t("校验失败：%s", "validation failed: %s") % (errors[0],))
            return False
        try:
            save_map(spec, path)
        except Exception as exc:
            self.errors = [str(exc)]
            self.log.append(self.t("保存失败：%s", "save failed: %s") % (exc,))
            return False
        self.state.name = spec.name
        self.errors = []
        self.last_saved = path
        self.log.append(self.t("已保存 %s（%d 灰尘，%d 障碍）",
                               "saved %s (%d dust, %d obstacles)")
                        % (path, self.state.dust_count(), len(self.state.obstacles)))
        self.selftest(path)
        return True

    def selftest(self, path: Optional[os.PathLike] = None) -> None:
        target = Path(path) if path is not None else self.last_saved
        if target is None or not Path(target).is_file():
            self.log.append(self.t("自检跳过：尚未保存地图", "self-test skipped: map not saved"))
            return
        try:
            result = run_selftest(target, seed=0)
        except Exception as exc:
            self.last_result = None
            self.log.append(self.t("自检失败：%s", "self-test failed: %s")
                                % (str(exc).splitlines()[0],))
            return
        self.last_result = result
        self.log.append(self.t("自检通过：steps=%d return=%.2f cleaned=%.1f%%",
                               "self-test ok: steps=%d return=%.2f cleaned=%.1f%%")
                        % (result["steps"], result["episode_return"],
                           result["cleaned_ratio"] * 100))
        print("[selftest] %s steps=%d return=%.2f cleaned=%.1f%% success=%s"
              % (target, result["steps"], result["episode_return"],
                 result["cleaned_ratio"] * 100, result["success"]))

    def load_next(self) -> None:
        files = list_maps()
        if not files:
            self.log.append(self.t("data/maps 下没有地图文件", "no maps found in data/maps"))
            return
        self.load_index = (self.load_index + 1) % len(files)
        try:
            self.state = EditorState.from_spec(load_map(files[self.load_index]))
        except Exception as exc:
            self.log.append(self.t("载入失败：%s", "load failed: %s")
                                % (str(exc).splitlines()[0],))
            return
        self._sync_sliders_from_state()
        self.errors = validate_map(self.state.to_spec())
        self.log.append(self.t("已载入 %s", "loaded %s") % (files[self.load_index].name,))

    def clear(self) -> None:
        w = int(self.sliders["width"].value)
        h = int(self.sliders["height"].value)
        battery = int(self.sliders["battery"].value)
        max_steps = int(self.sliders["max_steps"].value)
        self.state = EditorState.blank(w, h)
        self.state.name = self.out_path.stem
        self.state.battery = battery
        self.state.max_steps = max_steps
        self.state.obstacle_speed = int(self.sliders["speed"].value)
        self.errors = validate_map(self.state.to_spec())
        self.log.append(self.t("已清空地图（边框保留为墙）", "cleared (border kept as walls)"))

    def screenshot(self, path: Optional[os.PathLike] = None) -> Path:
        target = Path(path or self.args.screenshot or "runs/editor/editor.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        pygame.image.save(self.screen, str(target))
        self.log.append(self.t("截图已保存 %s", "screenshot saved %s") % (target,))
        return target

    def _on_slider(self, key: str) -> None:
        value = self.sliders[key].value
        if key in ("width", "height"):
            w = int(self.sliders["width"].value)
            h = int(self.sliders["height"].value)
            if (w, h) != (self.state.width, self.state.height):
                self.state = self.state.resized(w, h)
        elif key == "battery":
            self.state.battery = int(value)
        elif key == "max_steps":
            self.state.max_steps = int(value)
        elif key == "speed":
            self.state.obstacle_speed = int(value)
            self.state.apply_obstacle_speed()
        elif key == "obstacles":
            self.state.n_obstacles = int(value)
        elif key == "dust_density":
            self.state.dust_density = float(value)
        elif key == "wall_density":
            self.state.wall_density = float(value)

    # ------------------------------------------------------------------ 事件
    def handle_event(self, event: pygame.event.Event) -> None:
        if event.type == pygame.QUIT:
            self.running = False
        elif event.type == pygame.VIDEORESIZE:
            size = (max(MIN_SIZE[0], int(event.w)), max(MIN_SIZE[1], int(event.h)))
            if size != self.size:
                self.size = size
                self.screen = pygame.display.set_mode(size, pygame.RESIZABLE)
        elif event.type == pygame.KEYDOWN:
            self.handle_key(event)
        elif event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:
                if self.handle_panel_click(event.pos):
                    return
                cell = self.cell_at(event.pos)
                if cell is not None:
                    self.painting = True
                    self.last_cell = cell
                    self.state.paint(self.tool, *cell)
                    self.errors = []
            elif event.button == 3:
                if self.handle_panel_click(event.pos):
                    return
                cell = self.cell_at(event.pos)
                if cell is not None:
                    self.erasing = True
                    self.last_cell = cell
                    self.state.erase(*cell)
        elif event.type == pygame.MOUSEBUTTONUP:
            self.painting = False
            self.erasing = False
            self.drag_slider = None
            self.last_cell = None
        elif event.type == pygame.MOUSEMOTION:
            self.hover_cell = self.cell_at(event.pos)
            if self.drag_slider:
                rect = self._slider_rects.get(self.drag_slider)
                if rect is not None:
                    if self.sliders[self.drag_slider].set_from_x(event.pos[0], rect.left, rect.width):
                        self._on_slider(self.drag_slider)
            elif self.painting and self.last_cell is not None:
                cell = self.cell_at(event.pos)
                if cell is not None:
                    self._paint_line(self.last_cell, cell, erase=False)
            elif self.erasing and self.last_cell is not None:
                cell = self.cell_at(event.pos)
                if cell is not None:
                    self._paint_line(self.last_cell, cell, erase=True)
        elif event.type == pygame.MOUSEWHEEL:
            pos = pygame.mouse.get_pos()
            for key, rect in self._slider_rects.items():
                if rect.collidepoint(pos):
                    if self.sliders[key].bump(1 if event.y > 0 else -1):
                        self._on_slider(key)
                    break

    def handle_key(self, event: pygame.event.Event) -> None:
        key = event.key
        mods = getattr(event, "mod", 0)
        if key == pygame.K_ESCAPE:
            self.running = False
        elif key in TOOL_KEYS:
            self.tool = TOOL_KEYS[key]
        elif key == pygame.K_g:
            self.generate()
        elif key == pygame.K_s:
            self.save()
        elif key == pygame.K_l:
            self.load_next()
        elif key == pygame.K_c:
            self.clear()
        elif key == pygame.K_t:
            self.selftest()
        elif key == pygame.K_F2:
            self.screenshot()
        elif key == pygame.K_h:
            self.log.append(self.t("1-6 工具 G 生成 S 保存 L 载入 C 清空 T 自检 F2 截图",
                                   "1-6 tools, G generate, S save, L load, C clear, T test, F2 shot"))

    def _paint_line(self, start: Tuple[int, int], end: Tuple[int, int], *, erase: bool) -> None:
        x0, y0 = start
        x1, y1 = end
        steps = max(abs(x1 - x0), abs(y1 - y0))
        for i in range(1, steps + 1):
            x = int(round(x0 + (x1 - x0) * i / steps))
            y = int(round(y0 + (y1 - y0) * i / steps))
            if erase:
                self.state.erase(x, y)
            else:
                self.state.paint(self.tool, x, y)
        self.last_cell = end

    # ------------------------------------------------------------------ 命中
    def cell_at(self, pos: Tuple[int, int]) -> Optional[Tuple[int, int]]:
        if not self._canvas_rect.collidepoint(pos):
            return None
        cs = self._cell_size
        x = int((pos[0] - self._canvas_rect.left) // cs)
        y = int((pos[1] - self._canvas_rect.top) // cs)
        if 0 <= x < self.state.width and 0 <= y < self.state.height:
            return x, y
        return None

    def handle_panel_click(self, pos: Tuple[int, int]) -> bool:
        for key, rect in self._tool_rects:
            if rect.collidepoint(pos):
                self.tool = key
                return True
        for key, rect in self._slider_rects.items():
            if rect.collidepoint(pos):
                self.drag_slider = key
                if self.sliders[key].set_from_x(pos[0], rect.left, rect.width):
                    self._on_slider(key)
                return True
        for key, rect in self._button_rects:
            if rect.collidepoint(pos):
                if key == "generate":
                    self.generate()
                elif key == "save":
                    self.save()
                elif key == "load":
                    self.load_next()
                elif key == "clear":
                    self.clear()
                elif key == "selftest":
                    self.selftest()
                return True
        return False

    # ------------------------------------------------------------------ 绘制
    def draw(self) -> None:
        self.screen.fill(COLORS["bg"])
        self._draw_header()
        self._draw_canvas()
        self._draw_panel()
        pygame.display.flip()

    def _text(self, text: str, pos: Tuple[int, int], size: int = 17,
              color: Optional[Sequence[int]] = None, bold: bool = False,
              center: bool = False, max_width: Optional[int] = None) -> pygame.Rect:
        font = self.fonts.get(size, bold)
        value = str(text)
        if max_width is not None and font.size(value)[0] > max_width:
            while value and font.size(value + "…")[0] > max_width:
                value = value[:-1]
            value += "…"
        surf = font.render(value, True, tuple(color or COLORS["text"]))
        rect = surf.get_rect()
        if center:
            rect.center = pos
        else:
            rect.topleft = pos
        self.screen.blit(surf, rect)
        return rect

    def _draw_header(self) -> None:
        self._text(self.t("扫地机器人地图编辑器", "Sweeper-RL Map Editor"), (18, 14), 22,
                   COLORS["text"], True)
        info = self.t("保存为 %s" % self.out_path, "save to %s" % self.out_path)
        self._text(info, (18, 42), 14, COLORS["text_dim"], max_width=self.size[0] - 36)
        pygame.draw.line(self.screen, COLORS["panel_line"], (0, HEADER_H - 1),
                         (self.size[0], HEADER_H - 1))

    def _draw_canvas(self) -> None:
        st = self.state
        pad = 16
        area = pygame.Rect(pad, HEADER_H + 8,
                           self.size[0] - PANEL_WIDTH - pad * 2,
                           self.size[1] - HEADER_H - 24)
        cs = max(CELL_MIN, min(area.width // max(1, st.width), area.height // max(1, st.height)))
        total_w = cs * st.width
        total_h = cs * st.height
        left = area.left + max(0, (area.width - total_w) // 2)
        top = area.top + max(0, (area.height - total_h) // 2)
        self._cell_size = cs
        self._canvas_rect = pygame.Rect(left, top, total_w, total_h)

        # 地面（棋盘格）
        for y in range(st.height):
            for x in range(st.width):
                rect = pygame.Rect(left + x * cs, top + y * cs, cs, cs)
                color = COLORS["floor"] if (x + y) % 2 == 0 else COLORS["floor_alt"]
                pygame.draw.rect(self.screen, color, rect)

        # 网格（画在地面上；墙随后覆盖）
        if cs >= 12:
            for x in range(st.width + 1):
                pygame.draw.line(self.screen, _mix(COLORS["floor"], COLORS["grid"], 0.5),
                                 (left + x * cs, top), (left + x * cs, top + total_h), 1)
            for y in range(st.height + 1):
                pygame.draw.line(self.screen, _mix(COLORS["floor"], COLORS["grid"], 0.5),
                                 (left, top + y * cs), (left + total_w, top + y * cs), 1)

        # 墙
        for y in range(st.height):
            for x in range(st.width):
                if st.walls[y, x]:
                    rect = pygame.Rect(left + x * cs, top + y * cs, cs, cs)
                    pygame.draw.rect(self.screen, COLORS["wall"], rect)
                    pygame.draw.rect(self.screen, COLORS["wall_edge"], rect, 1)

        # 灰尘
        for y, x in zip(*np.nonzero(st.dust)):
            center = (left + int((x + 0.5) * cs), top + int((y + 0.5) * cs))
            pygame.draw.circle(self.screen, COLORS["dust"], center, max(2, int(cs * 0.18)))

        # 充电座
        cx, cy = st.charger
        rect = pygame.Rect(left + cx * cs + 2, top + cy * cs + 2, cs - 4, cs - 4)
        pygame.draw.rect(self.screen, COLORS["charger"], rect, border_radius=max(2, cs // 6))
        bolt = [(rect.centerx + int(cs * 0.16), rect.top + int(cs * 0.2)),
                (rect.centerx - int(cs * 0.16), rect.centery),
                (rect.centerx + int(cs * 0.02), rect.centery),
                (rect.centerx - int(cs * 0.12), rect.bottom - int(cs * 0.18))]
        pygame.draw.lines(self.screen, COLORS["text"], False, bolt, max(2, cs // 12))

        # 动态障碍
        for obs in st.obstacles:
            ox, oy = int(obs["x"]), int(obs["y"])
            rect = pygame.Rect(left + ox * cs + 2, top + oy * cs + 2, cs - 4, cs - 4)
            pygame.draw.rect(self.screen, COLORS["obstacle"], rect, border_radius=max(2, cs // 6))
            pygame.draw.rect(self.screen, COLORS["obstacle_edge"], rect, 2,
                             border_radius=max(2, cs // 6))
            dx, dy = int(obs.get("dx", 1)), int(obs.get("dy", 0))
            center = rect.center
            pygame.draw.line(self.screen, COLORS["text"], center,
                             (center[0] + dx * cs // 4, center[1] + dy * cs // 4), max(2, cs // 12))

        # 机器人
        rx, ry = st.robot
        center = (left + int((rx + 0.5) * cs), top + int((ry + 0.5) * cs))
        radius = max(3, int(cs * 0.42))
        pygame.draw.circle(self.screen, COLORS["robot"], center, radius)
        pygame.draw.circle(self.screen, COLORS["robot_light"], center, radius, 2)
        eye = max(3, int(cs * 0.18))
        pygame.draw.circle(self.screen, COLORS["text"], (center[0], center[1] - eye // 2), max(1, eye // 2))

        # 悬停格
        if self.hover_cell is not None:
            hx, hy = self.hover_cell
            rect = pygame.Rect(left + hx * cs, top + hy * cs, cs, cs)
            pygame.draw.rect(self.screen, COLORS["accent"], rect, 2)

        # 画布顶部工具提示
        hint = self.t("工具：%s（左键绘制 / 右键擦除）" % self._tool_name(self.tool),
                      "tool: %s (left draw / right erase)" % self.tool)
        self._text(hint, (left, top - 24), 14, COLORS["text_dim"])

    def _tool_name(self, key: str) -> str:
        for tkey, zh, en in TOOLS:
            if tkey == key:
                return zh if self.fonts.cjk else en
        return key

    def _draw_panel(self) -> None:
        st = self.state
        x0 = self.size[0] - PANEL_WIDTH
        panel = pygame.Rect(x0, HEADER_H, PANEL_WIDTH, self.size[1] - HEADER_H)
        pygame.draw.rect(self.screen, COLORS["panel_bg"], panel)
        pygame.draw.line(self.screen, COLORS["panel_line"], (x0, HEADER_H), (x0, self.size[1]))
        px = x0 + 16
        pw = PANEL_WIDTH - 32

        self._text(self.t("地图设置", "MAP SETTINGS"), (px, HEADER_H + 14), 18,
                   COLORS["text"], True)
        self._text("name: %s" % st.name, (px, HEADER_H + 40), 14, COLORS["text_dim"],
                   max_width=pw)

        # 工具
        self._tool_rects = []
        self._text(self.t("绘制工具（1-6）", "TOOLS (1-6)"), (px, HEADER_H + 66), 14,
                   COLORS["text_dim"])
        chip_w = (pw - 16) // 3
        chip_h = 30
        for i, (key, zh, en) in enumerate(TOOLS):
            row, col = divmod(i, 3)
            rect = pygame.Rect(px + col * (chip_w + 8), HEADER_H + 88 + row * (chip_h + 8),
                               chip_w, chip_h)
            active = key == self.tool
            fill = COLORS["accent"] if active else COLORS["panel_line"]
            pygame.draw.rect(self.screen, fill, rect, border_radius=6)
            self._text("%d %s" % (i + 1, zh if self.fonts.cjk else en), rect.center, 14,
                       COLORS["bg"] if active else COLORS["text"], True, center=True,
                       max_width=rect.width - 8)
            self._tool_rects.append((key, rect))

        # 滑杆（窗口较矮时自动压缩行距，保证底部提示不被挤出）
        btn_h = 34
        reserved = 2 * (btn_h + 8) + 10 + 24 + 22 + 42 + 44
        avail = self.size[1] - (HEADER_H + 182) - reserved
        row_h = int(max(30, min(42, avail // 8)))
        self._slider_rects = {}
        y = HEADER_H + 182
        for key in ("width", "height", "dust_density", "wall_density",
                    "obstacles", "speed", "battery", "max_steps"):
            slider = self.sliders[key]
            label = self.t(slider.zh, slider.en)
            self._text(label, (px, y), 15, COLORS["text_dim"])
            self._text(slider.display(), (px + pw - 70, y), 15, COLORS["text"])
            track = pygame.Rect(px, y + 22, pw, 6)
            pygame.draw.rect(self.screen, COLORS["panel_line"], track, border_radius=3)
            t = (slider.value - slider.lo) / max(1e-9, slider.hi - slider.lo)
            filled = pygame.Rect(track.left, track.top, int(track.width * t), track.height)
            pygame.draw.rect(self.screen, COLORS["accent"], filled, border_radius=3)
            knob = (int(track.left + track.width * t), track.centery)
            pygame.draw.circle(self.screen, COLORS["text"], knob, 7)
            hit = pygame.Rect(px, y + 6, pw, 30)
            self._slider_rects[key] = hit
            y += row_h

        # 按钮
        self._button_rects = []
        buttons = [
            ("generate", self.t("生成 (G)", "Generate (G)")),
            ("save", self.t("保存 (S)", "Save (S)")),
            ("load", self.t("载入 (L)", "Load (L)")),
            ("clear", self.t("清空 (C)", "Clear (C)")),
            ("selftest", self.t("自检 (T)", "Self-test (T)")),
        ]
        for i, (key, label) in enumerate(buttons):
            row, col = divmod(i, 3)
            rect = pygame.Rect(px + col * ((pw - 16) // 3 + 8),
                               y + row * (btn_h + 8), (pw - 16) // 3, btn_h)
            fill = COLORS["panel_line"]
            if key == "generate":
                fill = COLORS["accent"]
            pygame.draw.rect(self.screen, fill, rect, border_radius=6)
            self._text(label, rect.center, 14,
                       COLORS["bg"] if key == "generate" else COLORS["text"], True,
                       center=True, max_width=rect.width - 6)
            self._button_rects.append((key, rect))
        y += 2 * (btn_h + 8) + 10

        # 统计
        stats = self.t(
            "尺寸 %dx%d · 灰尘 %d · 障碍 %d · 电量 %d · 步数 %d"
            % (st.width, st.height, st.dust_count(), len(st.obstacles),
               st.battery, st.max_steps),
            "%dx%d · dust %d · obstacles %d · battery %d · steps %d"
            % (st.width, st.height, st.dust_count(), len(st.obstacles),
               st.battery, st.max_steps))
        self._text(stats, (px, y), 14, COLORS["text_dim"], max_width=pw)
        y += 24

        # 校验
        self.errors = validate_map(st.to_spec())
        if self.errors:
            self._text(self.t("校验：%d 条错误" % len(self.errors),
                              "validation: %d error(s)" % len(self.errors)),
                       (px, y), 14, COLORS["bad"])
            y += 20
            for msg in self.errors[:2]:
                self._text("• " + msg, (px, y), 13, COLORS["warn"], max_width=pw)
                y += 18
        else:
            self._text(self.t("校验：通过", "validation: ok"), (px, y), 14, COLORS["good"])
            y += 22

        # 自检结果
        if self.last_result:
            res = self.last_result
            color = COLORS["good"] if res["ok"] else COLORS["bad"]
            self._text(self.t("自检：steps=%d return=%.2f cleaned=%.1f%%"
                              % (res["steps"], res["episode_return"],
                                 res["cleaned_ratio"] * 100),
                              "self-test: steps=%d return=%.2f cleaned=%.1f%%"
                              % (res["steps"], res["episode_return"],
                                 res["cleaned_ratio"] * 100)),
                       (px, y), 14, color, max_width=pw)
            y += 20
            extra = self.t("success=%s reason=%s"
                           % (res["success"], res["terminated_reason"] or "-"),
                           "success=%s reason=%s"
                           % (res["success"], res["terminated_reason"] or "-"))
            if y + 18 <= self.size[1] - 44:
                self._text(extra, (px, y), 13, COLORS["text_dim"], max_width=pw)
                y += 22

        # 日志（只显示底部提示区上方放得下的最近几条，避免文字重叠）
        hint_top = self.size[1] - 30
        log_bottom = hint_top - 14
        max_lines = max(0, (log_bottom - y) // 17)
        for line in list(self.log)[-max_lines:] if max_lines else []:
            self._text(line, (px, y), 13, COLORS["text_dim"], max_width=pw)
            y += 17

        # 底部提示
        pygame.draw.line(self.screen, COLORS["panel_line"], (px, hint_top - 12),
                         (px + pw, hint_top - 12), 1)
        hints = self.t("1-6 工具 · G 生成 · S 保存 · L 载入 · C 清空 · T 自检 · F2 截图 · Esc 退出",
                       "1-6 tools · G generate · S save · L load · C clear · T test · F2 shot · Esc quit")
        self._text(hints, (px, hint_top), 12, COLORS["text_dim"], max_width=pw)

    # ------------------------------------------------------------------ 主循环
    def run(self) -> int:
        while self.running:
            self.clock.tick(60)
            for event in pygame.event.get():
                self.handle_event(event)
            self.draw()
        return 0


# ---------------------------------------------------------------------------
# 命令行
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m sweeper_rl.ui.editor",
        description="扫地机器人地图编辑器：可视化绘制、调参、保存并自检",
    )
    parser.add_argument("--map", help="载入的地图 JSON（编辑不改原文件）")
    parser.add_argument("--out", default=DEFAULT_OUT, help="保存路径（默认 %(default)s）")
    parser.add_argument("--width", type=int, default=14, help="新地图宽度（默认 14）")
    parser.add_argument("--height", type=int, default=10, help="新地图高度（默认 10）")
    parser.add_argument("--dust", type=float, default=0.15, help="生成时灰尘密度（默认 0.15）")
    parser.add_argument("--walls", type=float, default=0.10, help="生成时墙密度（默认 0.10）")
    parser.add_argument("--obstacles", type=int, default=2, help="生成时障碍数量（默认 2）")
    parser.add_argument("--speed", type=int, default=1, help="障碍速度（默认 1）")
    parser.add_argument("--battery", type=int, default=100, help="电池容量（默认 100）")
    parser.add_argument("--max-steps", type=int, default=320, help="步数上限（默认 320）")
    parser.add_argument("--seed", type=int, default=0, help="生成随机种子（默认 0）")
    parser.add_argument("--selftest", action="store_true",
                        help="无窗口：生成/载入地图，保存并用 SweeperEnv 跑 1 回合随机策略")
    parser.add_argument("--screenshot",
                        help="截图保存路径（--selftest 时保存整窗截图）")
    return parser


def _headless_selftest(args: argparse.Namespace) -> int:
    if args.map:
        state = EditorState.from_spec(load_map(args.map))
        path = Path(args.out) if args.out else Path(args.map)
        should_save = bool(args.out) and Path(args.out) != Path(args.map)
    else:
        path = Path(args.out or DEFAULT_OUT)
        state = EditorState.generate(
            width=args.width, height=args.height, dust_density=args.dust,
            wall_density=args.walls, n_obstacles=args.obstacles,
            obstacle_speed=args.speed, battery=args.battery,
            max_steps=args.max_steps, seed=args.seed, name=path.stem,
        )
        should_save = True

    spec = state.to_spec()
    spec.name = path.stem
    errors = validate_map(spec, source=path)
    if errors:
        print("[editor] 校验失败：")
        for msg in errors:
            print("  - " + msg)
        return 1
    dust_total = int(spec.layers().dust.sum())
    if should_save:
        save_map(spec, path)
        print("[editor] 已保存 %s（%dx%d, dust=%d, obstacles=%d, battery=%d, max_steps=%d）"
              % (path, spec.width, spec.height, dust_total,
                 len(spec.obstacles), spec.battery, spec.max_steps))
    else:
        print("[editor] 载入 %s（%dx%d）" % (path, spec.width, spec.height))

    try:
        result = run_selftest(path, seed=args.seed)
    except Exception as exc:
        print("[selftest] 失败：%s" % (exc,), file=sys.stderr)
        return 1

    print("[selftest] map=%s size=%dx%d dust=%d obstacles=%d steps=%d "
          "return=%.2f cleaned=%.1f%% collisions=%d battery_left=%.1f "
          "success=%s reason=%s"
          % (result["map"], result["width"], result["height"], result["dust"],
             result["obstacles"], result["steps"], result["episode_return"],
             result["cleaned_ratio"] * 100, result["collisions"],
             result["battery_left"], result["success"], result["terminated_reason"]))
    print(json.dumps(result, ensure_ascii=False))

    app: Optional[EditorApp] = None
    if args.screenshot:
        try:
            app = EditorApp(args, state=state, headless=True)
            app.last_saved = path
            app.last_result = result
            app.draw()
            target = Path(args.screenshot)
            target.parent.mkdir(parents=True, exist_ok=True)
            pygame.image.save(app.screen, str(target))
            print("[screenshot] " + str(target))
        finally:
            if app is not None:
                pygame.quit()
    return 0 if result.get("ok") else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.selftest:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    pygame.init()
    try:
        if args.selftest:
            return _headless_selftest(args)
        app = EditorApp(args, headless=False)
        try:
            return app.run()
        finally:
            pygame.quit()
    except pygame.error as exc:
        print("[错误] 无法打开 pygame 窗口：%s\n"
              "如果当前环境没有桌面显示，请改用 --selftest。" % (exc,), file=sys.stderr)
        return 3
    finally:
        pygame.quit()


if __name__ == "__main__":
    raise SystemExit(main())
