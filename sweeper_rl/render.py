"""pygame 渲染器：左侧清扫地图 + 右侧信息面板。

设计要点
--------
- 只依赖 sweeper_rl.state.EnvState，不依赖具体环境实现，方便单独自测；
- 地图区域随窗口尺寸自动缩放，信息面板固定在右侧；
- 中文标签使用 Microsoft YaHei / SimHei 等字体，找不到中文字体时自动回退英文标签；
- Renderer.snapshot() 返回 RGB numpy 数组，供无窗口（headless）测试与 GIF 录制使用。

常用入口::

    renderer = Renderer(headless=True)
    frame = renderer.snapshot(env.state, extra={"地图": "practice_01"})
"""
from __future__ import annotations

import math
import os
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

try:  # pragma: no cover - 环境缺 pygame 时给出可读错误
    import pygame
    import pygame.gfxdraw  # noqa: F401  抗锯齿圆形
except Exception as exc:  # pragma: no cover
    raise ImportError(
        "渲染需要 pygame，请使用项目虚拟环境 .venv\\Scripts\\python.exe（pygame 2.6.1）"
    ) from exc

from .config import CELL_SIZE, COLORS, PANEL_WIDTH, WINDOW_MIN_SIZE, EnvConfig
from .state import EnvState

__all__ = ["Renderer", "EnvRenderer", "create_renderer", "make_renderer", "GIFRecorder", "save_gif", "FontBook"]

# ---------------------------------------------------------------------------
# 字体
# ---------------------------------------------------------------------------
_CJK_FONT_CANDIDATES: Tuple[str, ...] = (
    "microsoftyahei", "msyh", "simhei", "simsun", "dengxian",
    "notosanscjksc", "sourcehansanssc", "wenquanyizenhei",
)


class FontBook:
    """中文字体加载与缓存；找不到中文字体时回退到 pygame 内置字体（英文标签）。"""

    def __init__(self) -> None:
        if not pygame.font.get_init():
            pygame.font.init()
        self.path: Optional[str] = None
        for name in _CJK_FONT_CANDIDATES:
            try:
                path = pygame.font.match_font(name)
            except Exception:
                path = None
            if path:
                self.path = path
                break
        self.cjk: bool = self.path is not None
        self._cache: Dict[Tuple[int, bool], pygame.font.Font] = {}

    def get(self, size: float, bold: bool = False) -> pygame.font.Font:
        key = (max(8, int(round(size))), bool(bold))
        font = self._cache.get(key)
        if font is None:
            if self.path:
                font = pygame.font.Font(self.path, key[0])
            else:
                font = pygame.font.Font(None, key[0])
            font.set_bold(key[1])
            self._cache[key] = font
        return font


def _mix(c1: Sequence[int], c2: Sequence[int], t: float) -> Tuple[int, int, int]:
    """按比例混合两个 RGB 颜色，t=0 取 c1，t=1 取 c2。"""
    t = max(0.0, min(1.0, float(t)))
    return tuple(int(round(a + (b - a) * t)) for a, b in zip(c1[:3], c2[:3]))  # type: ignore[return-value]


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def _circle(surface: pygame.Surface, color: Sequence[int], center: Tuple[float, float],
            radius: float) -> None:
    """抗锯齿实心圆，gfxdraw 不可用时退回 pygame.draw.circle。"""
    cx, cy, r = int(round(center[0])), int(round(center[1])), max(1, int(round(radius)))
    try:
        pygame.gfxdraw.filled_circle(surface, cx, cy, r, tuple(color))
        pygame.gfxdraw.aacircle(surface, cx, cy, r, tuple(color))
    except Exception:  # pragma: no cover - 某些 pygame 构建没有 gfxdraw
        pygame.draw.circle(surface, tuple(color), (cx, cy), r)


# ---------------------------------------------------------------------------
# 渲染器
# ---------------------------------------------------------------------------
class Renderer:
    """把 EnvState 画成一张 pygame Surface。

    Parameters
    ----------
    cell_size : 初始单格像素大小（窗口缩放后按窗口重新计算）
    panel_width : 右侧信息面板宽度（像素）
    margin : 画布外边距
    headless : True 时不创建窗口，直接渲染到离屏 Surface（用于测试/录制）
    show_panel : 是否显示信息面板（按 P 可切换）
    """

    def __init__(
        self,
        *,
        cell_size: int = CELL_SIZE,
        panel_width: int = PANEL_WIDTH,
        margin: int = 16,
        headless: bool = False,
        title: Optional[str] = None,
        show_panel: bool = True,
    ) -> None:
        self.headless = bool(headless)
        self.base_cell_size = max(8, int(cell_size))
        self.panel_width = max(180, int(panel_width))
        self.margin = max(6, int(margin))
        self.show_panel = bool(show_panel)
        if self.headless:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        if not pygame.font.get_init():
            pygame.font.init()
        self.fonts = FontBook()
        self.title = title or self.t("扫地机器人强化学习仿真平台", "Sweeper-RL Simulation")
        self.screen: Optional[pygame.Surface] = None
        self.window_size: Optional[Tuple[int, int]] = None
        self.scale = 1.0
        # 渲染记忆：已清扫格、机器人轨迹、朝向、上一帧灰尘布局
        self._cleaned: set = set()
        self._visited: set = set()
        self._last_dust: Optional[np.ndarray] = None
        self._last_steps = -1
        self._last_cleaned = 0
        self._last_total = 0
        self._prev_robot: Optional[Tuple[int, int]] = None
        self._heading: Tuple[int, int] = (0, -1)

    # ------------------------------------------------------------ 基础工具
    def t(self, zh: str, en: str) -> str:
        """按是否加载到中文字体返回中文或英文标签。"""
        return zh if getattr(self, "fonts", None) is not None and self.fonts.cjk else en

    def _sz(self, base: float) -> int:
        return max(8, int(round(base * self.scale)))

    def reset(self) -> None:
        """清空轨迹/清扫痕迹记忆（切换地图或重置回合后调用）。"""
        self._cleaned.clear()
        self._visited.clear()
        self._last_dust = None
        self._last_steps = -1
        self._last_cleaned = 0
        self._last_total = 0
        self._prev_robot = None
        self._heading = (0, -1)

    def preferred_size(self, state: EnvState) -> Tuple[int, int]:
        """根据地图尺寸给出合适的初始窗口大小。"""
        top = int(54)
        bottom = int(16)
        panel = self.panel_width if self.show_panel else 0
        width = state.width * self.base_cell_size + panel + 2 * self.margin
        height = state.height * self.base_cell_size + top + bottom + 2 * self.margin
        return (max(WINDOW_MIN_SIZE[0], int(width)), max(WINDOW_MIN_SIZE[1], int(height)))

    def ensure_surface(self, state: EnvState, size: Optional[Tuple[int, int]] = None) -> pygame.Surface:
        """确保渲染目标存在；交互模式用窗口，headless 用普通 Surface。"""
        target = tuple(size) if size else (self.window_size or self.preferred_size(state))
        target = (max(480, int(target[0])), max(360, int(target[1])))
        if self.screen is None or self.screen.get_size() != target:
            if self.headless:
                self.screen = pygame.Surface(target)
            else:
                self.screen = pygame.display.set_mode(target, pygame.RESIZABLE)
                try:
                    pygame.display.set_caption(self.title)
                except Exception:
                    pass
            self.window_size = target
        return self.screen

    def resize(self, size: Tuple[int, int]) -> None:
        """响应窗口缩放事件。"""
        size = (max(480, int(size[0])), max(360, int(size[1])))
        self.window_size = size
        if self.headless:
            self.screen = pygame.Surface(size)
        else:
            self.screen = pygame.display.set_mode(size, pygame.RESIZABLE)

    def toggle_panel(self) -> None:
        self.show_panel = not self.show_panel

    def close(self) -> None:
        self.screen = None
        if not self.headless:
            try:
                pygame.display.quit()
            except Exception:
                pass

    # ------------------------------------------------------------ 文本
    def _text(
        self,
        surface: pygame.Surface,
        text: Any,
        size: float,
        color: Sequence[int],
        pos: Tuple[float, float],
        *,
        align: str = "midleft",
        bold: bool = False,
        shadow: bool = False,
    ) -> pygame.Rect:
        font = self.fonts.get(size, bold)
        img = font.render(str(text), True, tuple(color))
        rect = img.get_rect()
        x, y = int(round(pos[0])), int(round(pos[1]))
        if align == "midleft":
            rect.midleft = (x, y)
        elif align == "midright":
            rect.midright = (x, y)
        elif align == "center":
            rect.center = (x, y)
        elif align == "midtop":
            rect.midtop = (x, y)
        elif align == "topleft":
            rect.topleft = (x, y)
        elif align == "topright":
            rect.topright = (x, y)
        else:  # pragma: no cover - 防御
            rect.topleft = (x, y)
        if shadow:
            sh = font.render(str(text), True, (0, 0, 0))
            surface.blit(sh, (rect.x + 1, rect.y + 1))
        surface.blit(img, rect)
        return rect

    def _wrap(self, text: str, size: float, max_width: int, bold: bool = False) -> List[str]:
        """按像素宽度折行（中英混排：优先按空格，必要时逐字符）。"""
        font = self.fonts.get(size, bold)
        lines: List[str] = []
        for para in str(text).split("\n"):
            if not para:
                lines.append("")
                continue
            tokens = para.split(" ")
            current = ""
            for token in tokens:
                candidate = token if not current else current + " " + token
                if font.size(candidate)[0] <= max_width:
                    current = candidate
                    continue
                if current:
                    lines.append(current)
                current = token
                # 单个 token 过宽：逐字符硬折行
                while font.size(current)[0] > max_width and len(current) > 1:
                    cut = len(current)
                    while cut > 1 and font.size(current[:cut])[0] > max_width:
                        cut -= 1
                    lines.append(current[:cut])
                    current = current[cut:]
            lines.append(current)
        return lines

    # ------------------------------------------------------------ 布局
    def _layout(self, surface: pygame.Surface, state: EnvState) -> Dict[str, Any]:
        width, height = surface.get_size()
        self.scale = _clamp(min(width / 980.0, height / 680.0), 0.72, 1.7)
        margin = self._sz(self.margin)
        header_h = self._sz(52)
        panel_w = 0
        if self.show_panel:
            panel_w = min(self._sz(self.panel_width), max(self._sz(210), int(width * 0.40)))
        map_area = pygame.Rect(
            margin,
            header_h + margin // 2,
            max(120, width - 2 * margin - (panel_w + margin if panel_w else 0)),
            max(120, height - header_h - margin - margin // 2),
        )
        panel = None
        if panel_w:
            panel = pygame.Rect(
                width - margin - panel_w,
                header_h + margin // 2,
                panel_w,
                max(120, height - header_h - margin - margin // 2),
            )
        pad = self._sz(5)
        cell = int(min(
            max(4.0, (map_area.w - 2 * pad) / max(1, state.width)),
            max(4.0, (map_area.h - 2 * pad) / max(1, state.height)),
        ))
        map_w, map_h = cell * state.width, cell * state.height
        map_rect = pygame.Rect(
            map_area.x + (map_area.w - map_w) // 2,
            map_area.y + (map_area.h - map_h) // 2,
            map_w,
            map_h,
        )
        return {
            "size": (width, height),
            "margin": margin,
            "header_h": header_h,
            "map_area": map_area,
            "panel": panel,
            "cell": cell,
            "map_rect": map_rect,
        }

    # ------------------------------------------------------------ 状态记忆
    def _update_memory(self, state: EnvState) -> None:
        dust = np.asarray(state.dust, dtype=bool)
        total = int(state.total_dust)
        cleaned = int(state.cleaned)
        new_episode = (
            self._last_dust is None
            or self._last_dust.shape != dust.shape
            or int(state.steps) == 0
            or int(state.steps) < self._last_steps
            or total != self._last_total
            or cleaned < self._last_cleaned
        )
        if new_episode:
            self._cleaned = set()
            self._visited = set()
        elif self._last_dust is not None:
            removed = np.argwhere(self._last_dust & ~dust)
            for y, x in removed:
                self._cleaned.add((int(x), int(y)))
        # 机器人轨迹与朝向
        robot = (int(state.robot[0]), int(state.robot[1]))
        if self._prev_robot is not None and robot != self._prev_robot:
            dx = robot[0] - self._prev_robot[0]
            dy = robot[1] - self._prev_robot[1]
            if dx or dy:
                self._heading = (int(np.sign(dx)), int(np.sign(dy)))
        self._prev_robot = robot
        self._visited.add(robot)
        self._last_dust = dust.copy()
        self._last_steps = int(state.steps)
        self._last_cleaned = cleaned
        self._last_total = total

    # ------------------------------------------------------------ 入口
    def render(
        self,
        state: EnvState,
        *,
        extra: Optional[Mapping[str, Any]] = None,
        policy_label: Optional[str] = None,
        hints: Optional[Sequence[str]] = None,
        size: Optional[Tuple[int, int]] = None,
    ) -> pygame.Surface:
        """把当前状态绘制到渲染目标（交互模式即窗口）并返回 Surface。"""
        surface = self.ensure_surface(state, size=size)
        layout = self._layout(surface, state)
        self._update_memory(state)
        surface.fill(COLORS["bg"])
        self._draw_header(surface, state, layout, extra or {})
        self._draw_map(surface, state, layout)
        if layout["panel"] is not None:
            self._draw_panel(
                surface, state, layout, extra or {}, policy_label or state.policy_name, hints
            )
        return surface

    def draw(self, state: EnvState, **kwargs: Any) -> pygame.Surface:
        """交互模式：绘制并刷新窗口。"""
        surface = self.render(state, **kwargs)
        if not self.headless:
            pygame.display.flip()
        return surface

    def snapshot(self, state: EnvState, **kwargs: Any) -> np.ndarray:
        """返回 RGB 数组 (H, W, 3)，不创建窗口。"""
        surface = self.render(state, **kwargs)
        return self.to_array(surface)

    def save_png(self, state: EnvState, path: str, **kwargs: Any) -> str:
        """把当前画面另存为 PNG（用于测试记录/截图）。"""
        surface = self.render(state, **kwargs)
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        pygame.image.save(surface, path)
        return path

    @staticmethod
    def to_array(surface: pygame.Surface) -> np.ndarray:
        raw = pygame.image.tostring(surface, "RGB")
        arr = np.frombuffer(raw, dtype=np.uint8)
        return arr.reshape(surface.get_height(), surface.get_width(), 3).copy()

    # ------------------------------------------------------------ 顶栏
    def _draw_header(
        self, surface: pygame.Surface, state: EnvState,
        layout: Mapping[str, Any], extra: Mapping[str, Any],
    ) -> None:
        m = layout["margin"]
        self._text(
            surface, self.title, self._sz(22), COLORS["text"],
            (m, layout["header_h"] * 0.55), align="midleft", bold=True,
        )
        map_name = ""
        for key in ("地图", "map", "Map", "地图名"):
            if extra.get(key):
                map_name = str(extra[key])
                break
        subtitle = f"{map_name}   {state.width}x{state.height}" if map_name else f"{state.width}x{state.height}"
        self._text(
            surface, subtitle, self._sz(13), COLORS["text_dim"],
            (layout["map_area"].right, layout["header_h"] * 0.55), align="midright",
        )
        pygame.draw.line(
            surface, COLORS["panel_line"],
            (m, layout["header_h"] - 4), (layout["map_area"].right, layout["header_h"] - 4),
        )

    # ------------------------------------------------------------ 地图
    def _draw_map(self, surface: pygame.Surface, state: EnvState, layout: Mapping[str, Any]) -> None:
        rect: pygame.Rect = layout["map_rect"]
        cell: int = layout["cell"]
        # 地图外阴影与边框
        shadow = rect.inflate(self._sz(12), self._sz(12))
        pygame.draw.rect(surface, (16, 18, 24), shadow, border_radius=self._sz(8))
        pygame.draw.rect(surface, COLORS["panel_line"], rect.inflate(2, 2), 1, border_radius=2)

        low = min(state.height, state.walls.shape[0])
        wide = min(state.width, state.walls.shape[1])
        for y in range(low):
            for x in range(wide):
                cell_rect = pygame.Rect(rect.x + x * cell, rect.y + y * cell, cell, cell)
                wall = bool(state.walls[y, x])
                if wall:
                    pygame.draw.rect(surface, COLORS["wall"], cell_rect)
                    edge = max(1, cell // 18)
                    pygame.draw.line(surface, COLORS["wall_edge"],
                                     (cell_rect.left, cell_rect.top), (cell_rect.right, cell_rect.top), edge)
                    pygame.draw.line(surface, COLORS["wall_edge"],
                                     (cell_rect.left, cell_rect.top), (cell_rect.left, cell_rect.bottom), edge)
                    continue
                base = COLORS["floor"] if (x + y) % 2 == 0 else COLORS["floor_alt"]
                if (x, y) in self._visited:
                    base = _mix(base, COLORS["trail"], 0.18)
                if (x, y) in self._cleaned:
                    base = _mix(base, COLORS["trail"], 0.45)
                pygame.draw.rect(surface, base, cell_rect)
                pygame.draw.rect(surface, COLORS["grid"], cell_rect, 1)

        # 灰尘（小颗粒簇）
        for y in range(low):
            for x in range(wide):
                if not bool(state.dust[y, x]):
                    continue
                cx = rect.x + x * cell + cell / 2.0
                cy = rect.y + y * cell + cell / 2.0
                _circle(surface, COLORS["dust"], (cx - cell * 0.12, cy - cell * 0.08), cell * 0.20)
                _circle(surface, COLORS["dust_light"], (cx + cell * 0.13, cy - cell * 0.02), cell * 0.14)
                _circle(surface, COLORS["dust_light"], (cx - cell * 0.01, cy + cell * 0.16), cell * 0.11)
                _circle(surface, COLORS["dust"], (cx + cell * 0.20, cy + cell * 0.20), cell * 0.07)

        # 充电座
        cx, cy = int(state.charger[0]), int(state.charger[1])
        if 0 <= cx < wide and 0 <= cy < low:
            pad = max(2, int(cell * 0.16))
            base_rect = pygame.Rect(rect.x + cx * cell, rect.y + cy * cell, cell, cell)
            inner = base_rect.inflate(-pad * 2, -pad * 2)
            pygame.draw.rect(surface, COLORS["charger"], inner, border_radius=max(2, int(cell * 0.18)))
            pygame.draw.rect(surface, _mix(COLORS["charger"], (0, 0, 0), 0.35), inner,
                             max(1, cell // 20), border_radius=max(2, int(cell * 0.18)))
            # 闪电符号
            ix, iy = inner.center
            s = cell * 0.30
            bolt = [
                (ix + s * 0.10, iy - s * 0.85),
                (ix - s * 0.55, iy + s * 0.10),
                (ix - s * 0.05, iy + s * 0.10),
                (ix - s * 0.15, iy + s * 0.85),
                (ix + s * 0.58, iy - s * 0.15),
                (ix + s * 0.05, iy - s * 0.15),
                (ix + s * 0.25, iy - s * 0.85),
            ]
            pygame.draw.polygon(surface, (240, 255, 245), bolt)
            if (int(state.robot[0]), int(state.robot[1])) == (cx, cy):
                pygame.draw.rect(surface, COLORS["accent"], inner, 2,
                                 border_radius=max(2, int(cell * 0.18)))

        # 动态障碍：先画残影，再画本体
        for obstacle in state.obstacles or []:
            trail = list(getattr(obstacle, "trail", []) or [])[-8:]
            for idx, (tx, ty) in enumerate(trail):
                if (int(tx), int(ty)) == (int(obstacle.x), int(obstacle.y)):
                    continue
                t = (idx + 1) / (len(trail) + 1)
                color = _mix(COLORS["floor"], COLORS["obstacle"], 0.15 + 0.3 * t)
                _circle(surface, color,
                        (rect.x + tx * cell + cell / 2.0, rect.y + ty * cell + cell / 2.0),
                        cell * (0.08 + 0.05 * t))
            ox, oy = int(obstacle.x), int(obstacle.y)
            if not (0 <= ox < wide and 0 <= oy < low):
                continue
            body = pygame.Rect(rect.x + ox * cell, rect.y + oy * cell, cell, cell)
            body = body.inflate(-max(3, int(cell * 0.24)), -max(3, int(cell * 0.24)))
            pygame.draw.rect(surface, COLORS["obstacle"], body,
                             border_radius=max(2, int(cell * 0.22)))
            pygame.draw.rect(surface, COLORS["obstacle_edge"], body,
                             max(1, cell // 18), border_radius=max(2, int(cell * 0.22)))
            dx, dy = int(getattr(obstacle, "dx", 0)), int(getattr(obstacle, "dy", 0))
            if dx or dy:
                length = math.hypot(dx, dy) or 1.0
                ux, uy = dx / length, dy / length
                px, py = -uy, ux
                bx, by = body.center
                tip = (bx + ux * cell * 0.30, by + uy * cell * 0.30)
                p1 = (bx + ux * cell * 0.02 + px * cell * 0.12,
                      by + uy * cell * 0.02 + py * cell * 0.12)
                p2 = (bx + ux * cell * 0.02 - px * cell * 0.12,
                      by + uy * cell * 0.02 - py * cell * 0.12)
                pygame.draw.polygon(surface, (255, 236, 236), [tip, p1, p2])

        # 机器人
        rx, ry = int(state.robot[0]), int(state.robot[1])
        if 0 <= rx < wide and 0 <= ry < low:
            rcx = rect.x + rx * cell + cell / 2.0
            rcy = rect.y + ry * cell + cell / 2.0
            radius = cell * 0.40
            # 阴影
            try:
                pygame.draw.ellipse(
                    surface, (188, 191, 200),
                    pygame.Rect(int(rcx - radius * 0.95), int(rcy + radius * 0.45),
                                int(radius * 1.9), max(2, int(radius * 0.7))),
                )
            except Exception:  # pragma: no cover
                pass
            _circle(surface, (22, 32, 52), (rcx, rcy), radius + max(1, cell // 20))
            _circle(surface, COLORS["robot"], (rcx, rcy), radius)
            _circle(surface, COLORS["robot_light"], (rcx - radius * 0.24, rcy - radius * 0.24),
                    radius * 0.58)
            hx, hy = self._heading
            hlen = math.hypot(hx, hy) or 1.0
            hx, hy = hx / hlen, hy / hlen
            px, py = -hy, hx
            tip = (rcx + hx * radius * 1.18, rcy + hy * radius * 1.18)
            base_x, base_y = rcx + hx * radius * 0.15, rcy + hy * radius * 0.15
            p1 = (base_x + px * radius * 0.52, base_y + py * radius * 0.52)
            p2 = (base_x - px * radius * 0.52, base_y - py * radius * 0.52)
            pygame.draw.polygon(surface, (250, 252, 255), [tip, p1, p2])
            # 眼睛（两个小点）
            for sign in (-1.0, 1.0):
                ex = rcx + hx * radius * 0.38 + px * sign * radius * 0.24
                ey = rcy + hy * radius * 0.38 + py * sign * radius * 0.24
                _circle(surface, (24, 36, 60), (ex, ey), max(1.0, radius * 0.1))

        if state.done:
            self._draw_done_overlay(surface, state, rect)

    def _draw_done_overlay(self, surface: pygame.Surface, state: EnvState, rect: pygame.Rect) -> None:
        overlay = pygame.Surface(rect.size, pygame.SRCALPHA)
        overlay.fill((10, 12, 18, 150))
        surface.blit(overlay, rect.topleft)
        if state.dust_left <= 0:
            title = self.t("任务完成！", "COMPLETE!")
            color = COLORS["good"]
        elif state.battery <= 0:
            title = self.t("电量耗尽", "BATTERY DEPLETED")
            color = COLORS["bad"]
        else:
            title = self.t("回合结束", "EPISODE OVER")
            color = COLORS["warn"]
        cx, cy = rect.centerx, rect.centery
        self._text(surface, title, self._sz(30), color, (cx, cy - self._sz(18)),
                   align="center", bold=True, shadow=True)
        detail = self.t(
            f"清扫 {state.cleaned}/{state.total_dust} · 步数 {state.steps} · 碰撞 {state.collisions}",
            f"cleaned {state.cleaned}/{state.total_dust} · steps {state.steps} · collisions {state.collisions}",
        )
        self._text(surface, detail, self._sz(14), COLORS["text"], (cx, cy + self._sz(20)),
                   align="center")
        hint = self.t("按 R 重新开始", "Press R to restart")
        self._text(surface, hint, self._sz(13), COLORS["text_dim"], (cx, cy + self._sz(44)),
                   align="center")

    # ------------------------------------------------------------ 信息面板
    def _draw_panel(
        self,
        surface: pygame.Surface,
        state: EnvState,
        layout: Mapping[str, Any],
        extra: Mapping[str, Any],
        policy_label: str,
        hints: Optional[Sequence[str]],
    ) -> None:
        rect: pygame.Rect = layout["panel"]
        pad = self._sz(14)
        pygame.draw.rect(surface, COLORS["panel_bg"], rect, border_radius=self._sz(14))
        pygame.draw.rect(surface, COLORS["panel_line"], rect, 1, border_radius=self._sz(14))
        x = rect.x + pad
        w = rect.w - 2 * pad
        y = rect.y + pad

        self._text(surface, self.t("信息面板", "INFO PANEL"), self._sz(17), COLORS["text"],
                   (x, y + self._sz(4)), align="midleft", bold=True)
        y += self._sz(20)
        pygame.draw.line(surface, COLORS["accent"], (x, y), (x + self._sz(46), y), 2)
        y += self._sz(16)

        row_h = self._sz(24)
        label_size = self._sz(14)
        value_size = self._sz(15)

        # 提示区预留（底部）
        hint_line_h = self._sz(17)
        if hints is None:
            hints = [
                self.t("方向键 / WASD 移动    空格 清扫", "Arrows / WASD move    Space clean"),
                self.t("T 切换策略   R 重置   P 面板   ESC 退出",
                       "T policy   R reset   P panel   Esc quit"),
            ]
        hint_text = "\n".join(str(h) for h in hints)
        hint_lines = self._wrap(hint_text, self._sz(12), w)
        hint_top = rect.bottom - pad - len(hint_lines) * hint_line_h
        toast = extra.get("__toast__") or extra.get("提示") or ""
        # 提示条画在快捷键提示的上方，两者不重叠
        toast_h = hint_line_h + self._sz(6)
        toast_top = hint_top - toast_h if toast else hint_top
        content_bottom = (toast_top if toast else hint_top) - self._sz(8)

        def fits(height: float) -> bool:
            return y + height <= content_bottom

        # 1) 累计回报
        if fits(row_h):
            reward_color = COLORS["good"] if state.cumulative_reward >= 0 else COLORS["bad"]
            self._text(surface, self.t("累计回报", "Total reward"), label_size, COLORS["text_dim"],
                       (x, y + row_h / 2), align="midleft")
            self._text(surface, f"{state.cumulative_reward:+.2f}", value_size, reward_color,
                       (x + w, y + row_h / 2), align="midright", bold=True)
            y += row_h

        # 2) 剩余电量（进度条）
        if fits(row_h + self._sz(24)):
            battery_color = (
                COLORS["good"] if state.battery_ratio > 0.5
                else COLORS["warn"] if state.battery_ratio > 0.2
                else COLORS["bad"]
            )
            self._text(surface, self.t("剩余电量", "Battery"), label_size, COLORS["text_dim"],
                       (x, y + row_h / 2), align="midleft")
            self._text(surface, f"{state.battery:.1f} / {state.battery_max:.0f}", value_size,
                       battery_color, (x + w, y + row_h / 2), align="midright", bold=True)
            y += row_h
            y = self._bar(surface, x, y, w, state.battery_ratio, battery_color)
            y += self._sz(12)

        # 3) 清洁率（进度条）
        if fits(row_h + self._sz(24)):
            ratio = state.cleaned_ratio
            clean_color = COLORS["good"] if ratio > 0.999 else COLORS["accent"]
            self._text(surface, self.t("清洁率", "Cleaned"), label_size, COLORS["text_dim"],
                       (x, y + row_h / 2), align="midleft")
            self._text(surface, f"{ratio * 100:.1f}%  ({state.cleaned}/{state.total_dust})",
                       value_size, clean_color, (x + w, y + row_h / 2),
                       align="midright", bold=True)
            y += row_h
            y = self._bar(surface, x, y, w, ratio, clean_color)
            y += self._sz(12)

        # 4) 碰撞次数 / 5) 当前策略 / 6) 步数 / 7) 剩余灰尘
        stat_rows = [
            (self.t("碰撞次数", "Collisions"), str(int(state.collisions)),
             COLORS["warn"] if state.collisions else COLORS["text"]),
            (self.t("当前策略", "Policy"), str(policy_label), COLORS["accent"]),
            (self.t("步数", "Steps"), f"{state.steps} / {state.max_steps}", COLORS["text"]),
            (self.t("剩余灰尘", "Dust left"), str(state.dust_left), COLORS["text"]),
        ]
        for label, value, color in stat_rows:
            if not fits(row_h):
                break
            self._text(surface, label, label_size, COLORS["text_dim"], (x, y + row_h / 2),
                       align="midleft")
            self._text(surface, value, value_size, color, (x + w, y + row_h / 2),
                       align="midright", bold=True)
            y += row_h

        # 8) 低电量返航 / 状态提示
        status_text, status_color = self._status(state)
        status_h = self._sz(30)
        if fits(status_h + self._sz(4)):
            box = pygame.Rect(x, y, w, status_h)
            pygame.draw.rect(surface, _mix(COLORS["panel_bg"], status_color, 0.22), box,
                             border_radius=self._sz(8))
            pygame.draw.rect(surface, status_color, box, 1, border_radius=self._sz(8))
            pygame.draw.circle(surface, status_color,
                               (box.x + self._sz(12), box.centery), max(2, self._sz(3)))
            self._text(surface, status_text, self._sz(12), status_color,
                       (box.x + self._sz(22), box.centery), align="midleft", bold=True)
            y += status_h + self._sz(8)

        # 额外信息（地图、种子、回合等）
        extras = [(k, v) for k, v in extra.items() if not str(k).startswith("__") and k != "提示"]
        if extras and fits(row_h):
            pygame.draw.line(surface, COLORS["panel_line"], (x, y), (x + w, y), 1)
            y += self._sz(6)
            for key, value in extras:
                if not fits(row_h):
                    break
                self._text(surface, str(key), label_size, COLORS["text_dim"],
                           (x, y + row_h / 2), align="midleft")
                self._text(surface, str(value), self._sz(13), COLORS["text"],
                           (x + w, y + row_h / 2), align="midright")
                y += row_h

        # Toast + 底部快捷键提示
        if toast:
            self._text(surface, str(toast)[:64], self._sz(12), COLORS["warn"],
                       (x, toast_top + hint_line_h / 2), align="midleft", bold=True)
        for idx, line in enumerate(hint_lines):
            self._text(surface, line, self._sz(12), COLORS["text_dim"],
                       (x, hint_top + idx * hint_line_h + hint_line_h / 2), align="midleft")

    def _bar(self, surface: pygame.Surface, x: int, y: int, w: int, ratio: float,
             color: Sequence[int]) -> int:
        height = max(6, self._sz(8))
        bar = pygame.Rect(x, y, w, height)
        pygame.draw.rect(surface, COLORS["panel_line"], bar, border_radius=height // 2)
        fill_w = int(round(w * _clamp(ratio, 0.0, 1.0)))
        if fill_w > 0:
            fill = pygame.Rect(x, y, max(height, fill_w), height)
            pygame.draw.rect(surface, color, fill, border_radius=height // 2)
        return y + height

    def _status(self, state: EnvState) -> Tuple[str, Tuple[int, int, int]]:
        threshold = EnvConfig().low_battery_threshold
        if state.done and state.dust_left <= 0:
            return self.t("任务完成：全部灰尘已清扫", "Done: all dust cleaned"), COLORS["good"]
        if state.battery <= 0:
            return self.t("电量耗尽，回合结束", "Battery depleted"), COLORS["bad"]
        if state.returned_to_charger:
            return self.t("已返回充电座并充电", "Returned to charger"), COLORS["good"]
        if state.need_return:
            return self.t("低电量：正在返航充电", "Low battery: returning"), COLORS["bad"]
        if state.battery_ratio <= threshold:
            return self.t("电量偏低，准备返航", "Battery low, return soon"), COLORS["warn"]
        if state.dust_left <= 0:
            return self.t("清扫完成，等待结算", "All dust cleaned"), COLORS["good"]
        return self.t("运行正常", "Running"), COLORS["good"]


# ---------------------------------------------------------------------------
# 环境适配器：供 SweeperEnv.render() 调用
# ---------------------------------------------------------------------------
class EnvRenderer:
    """把 SweeperEnv 适配成 env.render() 需要的渲染器。

    env-core 约定 env.render() 依次尝试 create_renderer(env, render_mode) /
    make_renderer(env, render_mode)，本类同时提供这两种工厂与 render()/close() 接口。
    render_mode="human" 时打开窗口并返回 None；"rgb_array" 时返回 RGB uint8 数组。
    """

    def __init__(self, env: Any, render_mode: str = "human", **kwargs: Any) -> None:
        self.env = env
        mode = str(render_mode or "human")
        if mode not in ("human", "rgb_array"):
            mode = "human"
        self.render_mode = mode
        kwargs.setdefault("headless", mode != "human")
        self.renderer = Renderer(**kwargs)

    def _extra(self) -> Dict[str, Any]:
        extra: Dict[str, Any] = {}
        name = getattr(self.env, "map_name", None)
        if name:
            extra["地图"] = str(name)
        return extra

    def _state(self) -> EnvState:
        state = getattr(self.env, "state", None)
        if state is None:
            raise RuntimeError("环境没有 state 属性，无法渲染")
        return state

    def render(self) -> Optional[np.ndarray]:
        state = self._state()
        extra = self._extra()
        policy_label = str(getattr(state, "policy_name", "") or "")
        if self.render_mode == "human":
            self.renderer.draw(state, extra=extra, policy_label=policy_label)
            return None
        return self.renderer.snapshot(state, extra=extra, policy_label=policy_label)

    def close(self) -> None:
        self.renderer.close()


def create_renderer(env: Any, render_mode: str = "human", **kwargs: Any) -> EnvRenderer:
    """工厂函数：由 SweeperEnv.render() 懒加载调用。"""
    return EnvRenderer(env, render_mode, **kwargs)


def make_renderer(env: Any, render_mode: str = "human", **kwargs: Any) -> EnvRenderer:
    """create_renderer 的别名（兼容不同的工厂命名约定）。"""
    return EnvRenderer(env, render_mode, **kwargs)


# ---------------------------------------------------------------------------
# GIF 录制（pillow）
# ---------------------------------------------------------------------------
class GIFRecorder:
    """把逐帧 RGB 数组保存为 GIF。

    每一帧在 add() 时立即缩放并量化，避免长时间录制占用大量内存。
    """

    def __init__(self, path: str, *, fps: int = 10, max_frames: int = 400,
                 max_width: int = 640, colors: int = 128) -> None:
        self.path = str(path)
        self.fps = max(1, int(fps))
        self.max_frames = max(1, int(max_frames))
        self.max_width = max(160, int(max_width))
        self.colors = int(_clamp(colors, 16, 256))
        self._frames: List[Any] = []
        self._dropped = 0

    def __len__(self) -> int:
        return len(self._frames)

    def add(self, frame: np.ndarray) -> bool:
        """加入一帧；超过 max_frames 后丢弃并返回 False。"""
        try:
            from PIL import Image
        except Exception as exc:  # pragma: no cover
            raise ImportError("GIF 录制需要 pillow") from exc
        arr = np.asarray(frame, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"帧格式应为 (H, W, 3) uint8，实际 {arr.shape}")
        if len(self._frames) >= self.max_frames:
            self._dropped += 1
            return False
        img = Image.fromarray(np.ascontiguousarray(arr), "RGB")
        if img.width > self.max_width:
            height = max(1, int(round(img.height * self.max_width / img.width)))
            img = img.resize((self.max_width, height), Image.LANCZOS)
        img = img.quantize(colors=self.colors, method=Image.Quantize.MEDIANCUT,
                           dither=Image.Dither.NONE)
        self._frames.append(img)
        return True

    def save(self) -> Optional[str]:
        """保存 GIF，返回路径；没有帧时返回 None。"""
        if not self._frames:
            return None
        parent = os.path.dirname(os.path.abspath(self.path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        duration = max(20, int(round(1000.0 / self.fps)))
        first, rest = self._frames[0], self._frames[1:]
        first.save(
            self.path, save_all=True, append_images=rest, duration=duration,
            loop=0, optimize=True, disposal=2,
        )
        return self.path

    @property
    def dropped(self) -> int:
        return self._dropped


def save_gif(frames: Iterable[np.ndarray], path: str, *, fps: int = 10,
             max_width: int = 640, max_frames: int = 400) -> Optional[str]:
    """便捷函数：把一组 RGB 帧保存为 GIF。"""
    recorder = GIFRecorder(path, fps=fps, max_width=max_width, max_frames=max_frames)
    for frame in frames:
        recorder.add(frame)
    return recorder.save()
