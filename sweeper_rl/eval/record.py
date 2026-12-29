"""回合录像：把环境画面转成 GIF，供评测报告回放。

优先级：
1. 环境自身的 render()（render_mode="rgb_array"，契约 6 章）；
2. sweeper_rl.render 里的渲染器（Renderer / EnvRenderer）；
3. 内置的简易 PIL 帧渲染（只依赖 state 结构），保证渲染器未就绪时也能出图。

无窗口环境在 import pygame 之前设置 SDL dummy 驱动。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

# 渲染器实例缓存：同一环境只创建一次，避免重复建窗口
_RENDERER_CACHE: Dict[int, Any] = {}


def prepare_headless() -> None:
    """设置 SDL dummy 驱动（pygame 无窗口运行 / GIF 录制）。"""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")


# --------------------------------------------------------------------------
# 帧提取
# --------------------------------------------------------------------------
def _to_array(obj: Any) -> Optional[np.ndarray]:
    """把 ndarray / pygame.Surface / 带 to_array 的对象转成 HxWx3 uint8。"""
    if obj is None:
        return None
    if isinstance(obj, np.ndarray):
        arr = obj
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        if arr.ndim != 3 or arr.shape[-1] < 3:
            return None
        arr = np.ascontiguousarray(arr[..., :3])
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return arr
    try:  # pygame.Surface
        import pygame  # noqa: F401

        if isinstance(obj, pygame.Surface):
            arr = pygame.surfarray.array3d(obj).swapaxes(0, 1)
            return np.ascontiguousarray(arr.astype(np.uint8))
    except Exception:
        return None
    return None


def _call_variants(func: Any, env: Any) -> Optional[np.ndarray]:
    """用几种常见签名调用渲染函数，返回第一个可用帧。"""
    state = getattr(env, "state", None)
    for args in ((env,), (state,), ()):
        try:
            frame = _to_array(func(*args))
        except Exception:
            continue
        if frame is not None:
            return frame
    return None


def _get_renderer(env: Any) -> Any:
    """懒加载 sweeper_rl.render 的渲染器（可能尚未实现，返回 None）。"""
    key = id(env)
    if key in _RENDERER_CACHE:
        return _RENDERER_CACHE[key]
    renderer = None
    try:
        from sweeper_rl import render as render_mod

        for cls_name in ("Renderer", "EnvRenderer", "SweeperRenderer"):
            cls = getattr(render_mod, cls_name, None)
            if cls is None:
                continue
            for factory in (lambda c=cls: c(env), lambda c=cls: c()):
                try:
                    renderer = factory()
                    break
                except Exception:
                    renderer = None
            if renderer is not None:
                break
    except Exception:
        renderer = None
    _RENDERER_CACHE[key] = renderer
    return renderer


def _render_from_renderer(env: Any) -> Optional[np.ndarray]:
    renderer = _get_renderer(env)
    if renderer is None:
        return None
    for name in ("render_frame", "draw", "render", "draw_state"):
        func = getattr(renderer, name, None)
        if callable(func):
            frame = _call_variants(func, env)
            if frame is not None:
                return frame
    return None


def frame_from_env(env: Any) -> Optional[np.ndarray]:
    """取当前环境的 RGB 帧；三级降级，最终一定能拿到图（只要有 state）。"""
    render = getattr(env, "render", None)
    if callable(render):
        try:
            frame = _to_array(render())
            if frame is not None:
                return frame
        except Exception:
            pass
    frame = _render_from_renderer(env)
    if frame is not None:
        return frame
    return _render_fallback(env)


# --------------------------------------------------------------------------
# 内置降级渲染（只依赖 EnvState 的公开字段）
# --------------------------------------------------------------------------
_FALLBACK_COLORS: Dict[str, tuple] = {
    "bg": (24, 26, 32),
    "wall": (52, 55, 68),
    "floor": (245, 245, 248),
    "floor_alt": (236, 238, 242),
    "dust": (196, 148, 74),
    "charger": (60, 180, 130),
    "obstacle": (205, 70, 70),
    "robot": (48, 116, 232),
    "grid": (214, 217, 224),
    "panel_bg": (33, 36, 46),
    "text": (235, 235, 240),
}


def _colors() -> Dict[str, tuple]:
    try:
        from sweeper_rl.config import COLORS

        merged = dict(_FALLBACK_COLORS)
        merged.update({k: tuple(v) for k, v in COLORS.items() if isinstance(v, (tuple, list))})
        return merged
    except Exception:
        return dict(_FALLBACK_COLORS)


def _render_fallback(env: Any) -> Optional[np.ndarray]:
    """内置简易渲染：地图 + 机器人 + 顶部状态栏。没有 state 时返回 None。"""
    state = getattr(env, "state", None)
    if state is None:
        return None
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception:
        return None

    colors = _colors()
    width = int(getattr(state, "width", 0))
    height = int(getattr(state, "height", 0))
    if width <= 0 or height <= 0:
        return None
    cell = max(10, min(28, 720 // max(width, 1)))
    hud = 44
    image = Image.new("RGB", (width * cell, height * cell + hud), colors["bg"])
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    walls = getattr(state, "walls", None)
    dust = getattr(state, "dust", None)
    for y in range(height):
        for x in range(width):
            x0, y0 = x * cell, hud + y * cell
            is_wall = bool(walls[y][x]) if walls is not None else False
            if is_wall:
                draw.rectangle([x0, y0, x0 + cell - 1, y0 + cell - 1], fill=colors["wall"])
                continue
            floor = colors["floor"] if (x + y) % 2 == 0 else colors["floor_alt"]
            draw.rectangle([x0, y0, x0 + cell - 1, y0 + cell - 1], fill=floor)
            if dust is not None and bool(dust[y][x]):
                pad = max(2, cell // 5)
                draw.ellipse(
                    [x0 + pad, y0 + pad, x0 + cell - 1 - pad, y0 + cell - 1 - pad],
                    fill=colors["dust"],
                )

    charger = getattr(state, "charger", None)
    if charger is not None:
        cx, cy = int(charger[0]), int(charger[1])
        x0, y0 = cx * cell + 2, hud + cy * cell + 2
        draw.rectangle(
            [x0, y0, x0 + cell - 4, y0 + cell - 4], outline=colors["charger"], width=2
        )
        draw.line([x0 + 3, y0 + cell // 2, x0 + cell - 7, y0 + cell // 2],
                  fill=colors["charger"], width=2)

    for obstacle in getattr(state, "obstacles", []) or []:
        ox, oy = int(obstacle.x), int(obstacle.y)
        if not (0 <= ox < width and 0 <= oy < height):
            continue
        x0, y0 = ox * cell + 3, hud + oy * cell + 3
        draw.rectangle(
            [x0, y0, x0 + cell - 7, y0 + cell - 7], fill=colors["obstacle"], outline=(240, 120, 120)
        )

    robot = getattr(state, "robot", None)
    if robot is not None:
        rx, ry = int(robot[0]), int(robot[1])
        x0, y0 = rx * cell, hud + ry * cell
        pad = max(2, cell // 6)
        draw.ellipse(
            [x0 + pad, y0 + pad, x0 + cell - 1 - pad, y0 + cell - 1 - pad],
            fill=colors["robot"],
            outline=(120, 176, 255),
        )

    # 顶部状态栏
    draw.rectangle([0, 0, width * cell, hud - 1], fill=colors["panel_bg"])
    policy = str(getattr(state, "policy_name", "?"))
    steps = int(getattr(state, "steps", 0))
    max_steps = int(getattr(state, "max_steps", 0))
    battery = float(getattr(state, "battery", 0.0))
    battery_max = float(getattr(state, "battery_max", 100.0)) or 100.0
    ratio = float(getattr(state, "cleaned_ratio", 0.0))
    collisions = int(getattr(state, "collisions", 0))
    cum = float(getattr(state, "cumulative_reward", 0.0))
    line1 = "%s  step %d/%d  battery %.0f/%.0f" % (
        policy, steps, max_steps, battery, battery_max,
    )
    line2 = "clean %.1f%%  collisions %d  return %.1f" % (ratio * 100.0, collisions, cum)
    draw.text((8, 6), line1, fill=colors["text"], font=font)
    draw.text((8, 22), line2, fill=colors["text"], font=font)

    return np.asarray(image, dtype=np.uint8)


# --------------------------------------------------------------------------
# GIF 写出
# --------------------------------------------------------------------------
def subsample(frames: Sequence[np.ndarray], max_frames: int) -> List[np.ndarray]:
    """等间隔抽样，保证首尾帧都在，且总帧数不超过 max_frames。"""
    items = [frame for frame in frames if frame is not None]
    limit = max(2, int(max_frames))
    if len(items) <= limit:
        return items
    step = int(np.ceil(len(items) / float(limit - 1)))
    picked = items[::step]
    if picked[-1] is not items[-1]:
        picked.append(items[-1])
    return picked[:limit]


def frames_to_gif(
    frames: Sequence[np.ndarray],
    path: str | Path,
    *,
    fps: int = 10,
    max_frames: int = 240,
) -> Optional[Path]:
    """把 RGB 帧序列写成循环 GIF；没有可用帧时返回 None。"""
    picked = subsample(frames, max_frames)
    if not picked:
        return None
    try:
        from PIL import Image
    except Exception:
        return None

    images = [Image.fromarray(np.ascontiguousarray(frame)) for frame in picked]
    base_width, base_height = images[0].size
    if any(img.size != (base_width, base_height) for img in images):
        images = [img.resize((base_width, base_height)) for img in images]

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    duration = max(20, int(round(1000.0 / max(1, int(fps)))))
    images[0].save(
        target,
        save_all=True,
        append_images=images[1:],
        duration=duration,
        loop=0,
        optimize=False,
    )
    return target


__all__ = [
    "prepare_headless",
    "frame_from_env",
    "subsample",
    "frames_to_gif",
]
