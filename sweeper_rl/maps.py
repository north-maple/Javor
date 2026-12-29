"""地图 JSON 的读取、校验、保存与随机生成。

地图格式见 CONTRACT.md 第 7 节：

    {
      "name": "practice_01",
      "width": 14, "height": 10,
      "legend": {"#": "wall", ".": "floor", "D": "dust",
                 "C": "charger", "R": "robot", "O": "obstacle"},
      "cells": ["##############", "#.R....#.....#", ...],
      "obstacles": [{"pos": [11, 1], "direction": [-1, 0],
                     "speed": 1, "mode": "patrol"}],
      "battery": 100,
      "max_steps": 320
    }

本模块只负责地图的静态描述；灰尘/机器人/充电座的网格解析结果由
MapSpec.layers() 给出，动态障碍的实际运动在 grid.py 中实现。
"""
from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MAPS_DIR = REPO_ROOT / "data" / "maps"

#: 地图缺省图例；JSON 中给出的 legend 会覆盖同名字符。
DEFAULT_LEGEND: Dict[str, str] = {
    "#": "wall",
    ".": "floor",
    "D": "dust",
    "C": "charger",
    "R": "robot",
    "O": "obstacle",
}

VALID_ROLES = frozenset(DEFAULT_LEGEND.values())
VALID_OBSTACLE_MODES: Tuple[str, ...] = ("patrol", "random")

PathLike = Union[str, Path]


class MapValidationError(ValueError):
    """地图 JSON 不合法。errors 保存全部错误信息，便于编辑器逐条展示。"""

    def __init__(self, errors: Sequence[str], source: Optional[PathLike] = None) -> None:
        self.errors: List[str] = [str(e) for e in errors] or ["未知错误"]
        self.source = str(source) if source is not None else None
        head = f"地图 {self.source} 校验失败" if self.source else "地图校验失败"
        super().__init__(head + ":\n- " + "\n- ".join(self.errors))


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------
@dataclass
class ObstacleSpec:
    """JSON 中动态障碍的静态描述。x/y 为格子坐标，dx/dy 为初始单位方向。"""

    x: int
    y: int
    dx: int = 1
    dy: int = 0
    speed: int = 1
    mode: str = "patrol"

    @property
    def pos(self) -> Tuple[int, int]:
        return int(self.x), int(self.y)

    @property
    def direction(self) -> Tuple[int, int]:
        return int(self.dx), int(self.dy)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pos": [int(self.x), int(self.y)],
            "direction": [int(self.dx), int(self.dy)],
            "speed": int(self.speed),
            "mode": str(self.mode),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], index: int = 0) -> "ObstacleSpec":
        if not isinstance(data, Mapping):
            raise MapValidationError([f"obstacles[{index}] 必须是对象"])
        errors: List[str] = []
        pos = data.get("pos")
        if not _is_int_pair(pos):
            errors.append(f"obstacles[{index}].pos 必须是 [x, y] 整数对，实际为 {pos!r}")
            pos = (0, 0)
        direction = data.get("direction", data.get("dir", (1, 0)))
        if not _is_int_pair(direction):
            errors.append(f"obstacles[{index}].direction 必须是 [dx, dy] 整数对")
            direction = (1, 0)
        speed = data.get("speed", 1)
        if isinstance(speed, bool) or not isinstance(speed, int):
            errors.append(f"obstacles[{index}].speed 必须是正整数，实际为 {speed!r}")
            speed = 1
        mode = str(data.get("mode", "patrol")).strip().lower()
        if errors:
            raise MapValidationError(errors)
        return cls(int(pos[0]), int(pos[1]), int(direction[0]), int(direction[1]),
                   int(speed), mode)


@dataclass(frozen=True)
class StaticLayers:
    """由 cells + legend 解析出的静态网格（墙壁/灰尘/充电座/机器人）。"""

    walls: np.ndarray      # bool[H, W]，True=墙
    dust: np.ndarray       # bool[H, W]，True=有灰尘
    charger: Tuple[int, int]
    robot: Tuple[int, int]


@dataclass
class MapSpec:
    """一张地图的完整静态规格（与 JSON 字段一一对应）。"""

    name: str
    width: int
    height: int
    cells: List[str]
    obstacles: List[ObstacleSpec] = field(default_factory=list)
    battery: int = 100
    max_steps: int = 400
    legend: Dict[str, str] = field(default_factory=lambda: dict(DEFAULT_LEGEND))

    # ------------------------------------------------------------------ JSON
    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MapSpec":
        """从 JSON 字典构造（只做结构解析，语义校验交给 validate_map）。"""
        if not isinstance(data, Mapping):
            raise MapValidationError(["地图顶层必须是 JSON 对象"])
        errors: List[str] = []
        for key in ("width", "height", "cells"):
            if key not in data:
                errors.append(f"缺少必需字段 {key!r}")
        if errors:
            raise MapValidationError(errors)

        width, height = data.get("width"), data.get("height")
        cells_raw = data.get("cells")
        if isinstance(cells_raw, (str, bytes)) or not isinstance(cells_raw, (list, tuple)):
            errors.append("cells 必须是字符串数组")
            cells_raw = []
        cells = [row if isinstance(row, str) else str(row) for row in cells_raw]

        legend = dict(DEFAULT_LEGEND)
        raw_legend = data.get("legend", {})
        if isinstance(raw_legend, Mapping):
            legend.update({str(k): str(v).strip().lower() for k, v in raw_legend.items()})
        elif raw_legend is not None:
            errors.append("legend 必须是对象")

        obstacles: List[ObstacleSpec] = []
        raw_obstacles = data.get("obstacles", []) or []
        if isinstance(raw_obstacles, Mapping):
            errors.append("obstacles 必须是数组")
            raw_obstacles = []
        if not isinstance(raw_obstacles, (list, tuple)):
            errors.append("obstacles 必须是数组")
            raw_obstacles = []
        for i, item in enumerate(raw_obstacles):
            try:
                obstacles.append(ObstacleSpec.from_dict(item, i))
            except MapValidationError as exc:
                errors.extend(exc.errors)

        battery = data.get("battery", 100)
        max_steps = data.get("max_steps", 400)
        name = str(data.get("name", "map"))

        if errors:
            raise MapValidationError(errors)
        return cls(name=name, width=int(width), height=int(height), cells=cells,
                   obstacles=obstacles, battery=int(battery), max_steps=int(max_steps),
                   legend=legend)

    def to_dict(self) -> Dict[str, Any]:
        """转回 JSON 可序列化字典（字段顺序与契约一致）。"""
        return {
            "name": self.name,
            "width": int(self.width),
            "height": int(self.height),
            "legend": dict(self.legend),
            "cells": list(self.cells),
            "obstacles": [o.to_dict() for o in self.obstacles],
            "battery": int(self.battery),
            "max_steps": int(self.max_steps),
        }

    @classmethod
    def from_cells(cls, name: str, cells: Sequence[str],
                   obstacles: Optional[Sequence[Union[ObstacleSpec, Mapping[str, Any]]]] = None,
                   battery: int = 100, max_steps: int = 400,
                   legend: Optional[Mapping[str, str]] = None) -> "MapSpec":
        """便捷构造：地图编辑器/测试可直接用字符行创建地图。"""
        rows = list(cells)
        width = len(rows[0]) if rows else 0
        obs_specs: List[ObstacleSpec] = []
        for i, item in enumerate(obstacles or []):
            if isinstance(item, ObstacleSpec):
                obs_specs.append(item)
            else:
                obs_specs.append(ObstacleSpec.from_dict(item, i))
        merged = dict(DEFAULT_LEGEND)
        if legend:
            merged.update({str(k): str(v).strip().lower() for k, v in legend.items()})
        return cls(name=name, width=width, height=len(rows), cells=rows,
                   obstacles=obs_specs, battery=int(battery), max_steps=int(max_steps),
                   legend=merged)

    # --------------------------------------------------------------- 静态解析
    @property
    def wall_char(self) -> str:
        for ch, role in self.legend.items():
            if role == "wall":
                return ch
        return "#"

    def find_positions(self, role: str) -> List[Tuple[int, int]]:
        """返回所有 role（wall/floor/dust/charger/robot/obstacle）对应的格子。"""
        chars = {ch for ch, r in self.legend.items() if r == role}
        return [(x, y) for y, row in enumerate(self.cells)
                for x, ch in enumerate(row) if ch in chars]

    def robot_start(self) -> Optional[Tuple[int, int]]:
        pos = self.find_positions("robot")
        return pos[0] if pos else None

    def charger_pos(self) -> Optional[Tuple[int, int]]:
        pos = self.find_positions("charger")
        return pos[0] if pos else None

    def layers(self) -> StaticLayers:
        """解析 cells 为 bool 网格。地图不合法时抛 MapValidationError。"""
        errors = validate_map(self)
        if errors:
            raise MapValidationError(errors, self.name)
        walls = np.zeros((self.height, self.width), dtype=bool)
        dust = np.zeros((self.height, self.width), dtype=bool)
        robot: Optional[Tuple[int, int]] = None
        charger: Optional[Tuple[int, int]] = None
        role_of = {ch: role for ch, role in self.legend.items()}
        for y, row in enumerate(self.cells):
            for x, ch in enumerate(row):
                role = role_of.get(ch, "floor")
                if role == "wall":
                    walls[y, x] = True
                elif role == "dust":
                    dust[y, x] = True
                elif role == "robot":
                    robot = (x, y)
                elif role == "charger":
                    charger = (x, y)
        if robot is None or charger is None:  # pragma: no cover - validate 已保证
            raise MapValidationError(["地图缺少机器人或充电座"], self.name)
        return StaticLayers(walls=walls, dust=dust, charger=charger, robot=robot)


# ---------------------------------------------------------------------------
# 校验
# ---------------------------------------------------------------------------
def validate_map(map_spec: Union[MapSpec, Mapping[str, Any]], *,
                 raise_on_error: bool = False,
                 source: Optional[PathLike] = None) -> List[str]:
    """校验地图，返回错误信息列表（空列表表示合法）。

    Parameters
    ----------
    map_spec : MapSpec 或 JSON 字典
    raise_on_error : 为 True 时若有错误直接抛 MapValidationError
    source : 出错时用于提示的文件名/来源
    """
    errors: List[str] = []
    spec: Optional[MapSpec]
    if isinstance(map_spec, MapSpec):
        spec = map_spec
    elif isinstance(map_spec, Mapping):
        try:
            spec = MapSpec.from_dict(map_spec)
        except MapValidationError as exc:
            errors.extend(exc.errors)
            spec = None
    else:
        errors.append(f"地图类型必须是 MapSpec 或 dict，实际为 {type(map_spec).__name__}")
        spec = None

    if spec is not None:
        _validate_spec(spec, errors)

    if errors and raise_on_error:
        raise MapValidationError(errors, source)
    return errors


def _validate_spec(spec: MapSpec, errors: List[str]) -> None:
    # ---- 基本尺寸 ---------------------------------------------------------
    if isinstance(spec.width, bool) or not isinstance(spec.width, int):
        errors.append("width 必须是整数")
    if isinstance(spec.height, bool) or not isinstance(spec.height, int):
        errors.append("height 必须是整数")
    if not isinstance(spec.width, int) or not isinstance(spec.height, int):
        return
    if spec.width < 3 or spec.height < 3:
        errors.append(f"地图尺寸过小：{spec.width}x{spec.height}，至少 3x3")
    if spec.width <= 0 or spec.height <= 0:
        return
    if len(spec.cells) != spec.height:
        errors.append(f"cells 行数 {len(spec.cells)} 与 height={spec.height} 不一致")

    for y, row in enumerate(spec.cells):
        if not isinstance(row, str):
            errors.append(f"cells[{y}] 必须是字符串")
        elif len(row) != spec.width:
            errors.append(f"cells[{y}] 长度 {len(row)} 与 width={spec.width} 不一致")

    # ---- 图例 -------------------------------------------------------------
    if not isinstance(spec.legend, Mapping) or not spec.legend:
        errors.append("legend 必须是非空对象")
        return
    for ch, role in spec.legend.items():
        if not isinstance(ch, str) or len(ch) != 1:
            errors.append(f"legend 的字符键必须是单个字符，实际为 {ch!r}")
        if role not in VALID_ROLES:
            errors.append(f"legend[{ch!r}] 的角色 {role!r} 非法，可选 {sorted(VALID_ROLES)}")
    required_roles = {"wall", "robot", "charger", "dust"}
    present_roles = set(spec.legend.values())
    missing = required_roles - present_roles
    if missing:
        errors.append(f"legend 缺少角色：{sorted(missing)}")
    if errors:
        return

    wall_char = spec.wall_char
    role_of = {ch: role for ch, role in spec.legend.items()}

    # ---- 字符与数量 -------------------------------------------------------
    counts = {"robot": 0, "charger": 0, "dust": 0}
    robot_pos: Optional[Tuple[int, int]] = None
    charger_pos: Optional[Tuple[int, int]] = None
    for y, row in enumerate(spec.cells):
        if len(row) != spec.width:
            continue
        for x, ch in enumerate(row):
            role = role_of.get(ch)
            if role is None:
                errors.append(f"cells[{y}][{x}] 出现未定义字符 {ch!r}")
                continue
            if role in counts:
                counts[role] += 1
                if role == "robot":
                    robot_pos = (x, y)
                elif role == "charger":
                    charger_pos = (x, y)
    if counts["robot"] != 1:
        errors.append(f"必须恰好一个机器人 'R'，实际 {counts['robot']} 个")
    if counts["charger"] != 1:
        errors.append(f"必须恰好一个充电座 'C'，实际 {counts['charger']} 个")
    if counts["dust"] < 1:
        errors.append("至少需要一个灰尘 'D'")

    # ---- 外圈墙壁 ---------------------------------------------------------
    if len(spec.cells) == spec.height and all(len(r) == spec.width for r in spec.cells):
        border = [(x, 0) for x in range(spec.width)]
        border += [(x, spec.height - 1) for x in range(spec.width)]
        border += [(0, y) for y in range(spec.height)]
        border += [(spec.width - 1, y) for y in range(spec.height)]
        bad = [(x, y) for x, y in sorted(set(border))
               if spec.cells[y][x] != wall_char]
        if bad:
            errors.append(f"最外圈必须是墙 '{wall_char}'，违规格子示例 {bad[:5]}")

    # ---- 环境参数 ---------------------------------------------------------
    if isinstance(spec.battery, bool) or not isinstance(spec.battery, (int, float)):
        errors.append("battery 必须是正数")
    elif spec.battery <= 0:
        errors.append(f"battery 必须大于 0，实际 {spec.battery}")
    if isinstance(spec.max_steps, bool) or not isinstance(spec.max_steps, int):
        errors.append("max_steps 必须是正整数")
    elif spec.max_steps <= 0:
        errors.append(f"max_steps 必须大于 0，实际 {spec.max_steps}")

    # ---- 动态障碍 ---------------------------------------------------------
    seen = set()
    for i, obs in enumerate(spec.obstacles):
        pos = obs.pos
        if not (0 <= pos[0] < spec.width and 0 <= pos[1] < spec.height):
            errors.append(f"obstacles[{i}] 位置 {pos} 越界")
            continue
        ch = spec.cells[pos[1]][pos[0]] if pos[1] < len(spec.cells) and pos[0] < len(spec.cells[pos[1]]) else None
        role = role_of.get(ch)
        if role == "wall":
            errors.append(f"obstacles[{i}] 位置 {pos} 在墙上")
        if pos == robot_pos:
            errors.append(f"obstacles[{i}] 位置 {pos} 与机器人重叠")
        if pos == charger_pos:
            errors.append(f"obstacles[{i}] 位置 {pos} 与充电座重叠")
        if pos in seen:
            errors.append(f"obstacles[{i}] 位置 {pos} 与其他障碍重复")
        seen.add(pos)
        if obs.dx == 0 and obs.dy == 0:
            errors.append(f"obstacles[{i}].direction 不能是 (0, 0)")
        if isinstance(obs.speed, bool) or not isinstance(obs.speed, int) or obs.speed < 1:
            errors.append(f"obstacles[{i}].speed 必须是 >=1 的整数")
        if obs.mode not in VALID_OBSTACLE_MODES:
            errors.append(f"obstacles[{i}].mode 必须是 {VALID_OBSTACLE_MODES} 之一，实际 {obs.mode!r}")


# ---------------------------------------------------------------------------
# 文件读写
# ---------------------------------------------------------------------------
def load_map(path: PathLike) -> MapSpec:
    """读取并校验地图 JSON，返回 MapSpec；失败抛 MapValidationError。"""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"地图文件不存在: {p}")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise MapValidationError([f"JSON 解析失败: {exc}"], p) from exc
    spec = MapSpec.from_dict(data)
    validate_map(spec, raise_on_error=True, source=p)
    return spec


def save_map(map_spec: Union[MapSpec, Mapping[str, Any]], path: PathLike) -> Path:
    """校验并保存地图 JSON（UTF-8，缩进 2）。参数顺序也兼容 (path, spec)。"""
    if isinstance(map_spec, (str, Path)) and isinstance(path, (MapSpec, Mapping)):
        map_spec, path = path, map_spec
    spec = map_spec if isinstance(map_spec, MapSpec) else MapSpec.from_dict(map_spec)
    validate_map(spec, raise_on_error=True, source=path)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(spec.to_dict(), ensure_ascii=False, indent=2) + "\n",
                 encoding="utf-8")
    return p


def list_maps(directory: Optional[PathLike] = None) -> List[Path]:
    """列出目录下所有 .json 地图文件（按文件名排序）。默认 data/maps。"""
    base = Path(directory) if directory is not None else DEFAULT_MAPS_DIR
    if not base.is_dir():
        return []
    return sorted((p for p in base.glob("*.json") if p.is_file()),
                  key=lambda p: p.name)


# ---------------------------------------------------------------------------
# 随机地图生成（确定性：同一个 seed 得到逐位相同的地图）
# ---------------------------------------------------------------------------
def make_random_map(width: int = 12, height: int = 10,
                    dust_density: float = 0.12, n_obstacles: int = 2,
                    seed: int = 0, name: Optional[str] = None) -> MapSpec:
    """生成一张随机的可通行地图。

    规则：
    - 外圈必为墙；内部随机撒少量墙块；
    - 机器人/充电座随机选取，并强制打通一条 L 形通道；
    - 从机器人做洪水填充，不可达的内部格子改为墙，保证所有地面连通；
    - 灰尘按 dust_density 撒在可达地面；动态障碍放在无灰尘的可达地面。

    全部随机性使用 np.random.default_rng(seed)，同 seed 输出完全一致。
    """
    width, height = int(width), int(height)
    dust_density = float(dust_density)
    if width < 4 or height < 4:
        raise ValueError(f"随机地图尺寸至少 4x4，实际 {width}x{height}")
    if not 0.0 <= dust_density <= 1.0:
        raise ValueError(f"dust_density 必须在 [0,1]，实际 {dust_density}")
    n_obstacles = max(0, int(n_obstacles))
    rng = np.random.default_rng(seed)

    # 外圈为墙，内部随机留出 9% 的墙块
    passable = np.zeros((height, width), dtype=bool)
    passable[1:-1, 1:-1] = rng.random((height - 2, width - 2)) >= 0.09
    interior = [(x, y) for y in range(1, height - 1) for x in range(1, width - 1)]
    open_cells = [(x, y) for (x, y) in interior if passable[y, x]]
    if len(open_cells) < 3:
        passable[1:-1, 1:-1] = True
        open_cells = list(interior)
        if len(open_cells) < 3:
            raise ValueError(f"地图 {width}x{height} 内部空间不足，无法放置机器人/充电座/灰尘")

    order = rng.permutation(len(open_cells))
    robot = open_cells[int(order[0])]
    charger = open_cells[int(order[1])]

    # 打通机器人到充电座的 L 形通道（先横后竖）
    rx, ry = robot
    cx, cy = charger
    step = 1 if cx >= rx else -1
    for x in range(rx, cx + step, step):
        passable[ry, x] = True
    step = 1 if cy >= ry else -1
    for y in range(ry, cy + step, step):
        passable[y, cx] = True

    # 洪水填充，只保留与机器人连通的地面
    reachable = np.zeros((height, width), dtype=bool)
    queue: deque[Tuple[int, int]] = deque([robot])
    reachable[ry, rx] = True
    while queue:
        x, y = queue.popleft()
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if 0 <= nx < width and 0 <= ny < height and passable[ny, nx] and not reachable[ny, nx]:
                reachable[ny, nx] = True
                queue.append((nx, ny))
    passable &= reachable
    passable[ry, rx] = True
    passable[cy, cx] = True

    free_cells = sorted((x, y) for (x, y) in interior if passable[y, x]
                        and (x, y) != robot and (x, y) != charger)
    if not free_cells:
        raise ValueError(f"地图 {width}x{height} 没有可用地面放置灰尘")

    n_dust = max(1, int(round(dust_density * len(free_cells))))
    n_dust = min(n_dust, len(free_cells))
    dust_idx = rng.choice(len(free_cells), size=n_dust, replace=False)
    dust_set = {free_cells[int(i)] for i in np.atleast_1d(dust_idx)}

    remaining = [p for p in free_cells if p not in dust_set]
    n_obstacles = min(n_obstacles, len(remaining))
    obstacles: List[ObstacleSpec] = []
    if n_obstacles > 0:
        obs_idx = rng.choice(len(remaining), size=n_obstacles, replace=False)
        dirs = ((0, -1), (0, 1), (-1, 0), (1, 0))
        for i in np.atleast_1d(obs_idx):
            x, y = remaining[int(i)]
            d = dirs[int(rng.integers(0, len(dirs)))]
            mode = "patrol" if float(rng.random()) < 0.65 else "random"
            speed = 1 if float(rng.random()) < 0.8 else 2
            obstacles.append(ObstacleSpec(x, y, d[0], d[1], speed, mode))

    # 构建字符网格
    rows: List[List[str]] = [["#"] * width for _ in range(height)]
    for y in range(1, height - 1):
        for x in range(1, width - 1):
            rows[y][x] = "." if passable[y, x] else "#"
    rows[ry][rx] = "R"
    rows[cy][cx] = "C"
    for x, y in dust_set:
        rows[y][x] = "D"
    cells = ["".join(row) for row in rows]

    spec = MapSpec(name=name or f"random_{seed}_{width}x{height}",
                   width=width, height=height, cells=cells,
                   obstacles=obstacles, battery=100, max_steps=400,
                   legend=dict(DEFAULT_LEGEND))
    validate_map(spec, raise_on_error=True, source=spec.name)
    return spec


# ---------------------------------------------------------------------------
# 内部工具
# ---------------------------------------------------------------------------
def _is_int_pair(value: Any) -> bool:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return False
    return all(isinstance(v, int) and not isinstance(v, bool) for v in value)


__all__ = [
    "DEFAULT_LEGEND",
    "DEFAULT_MAPS_DIR",
    "MapSpec",
    "MapValidationError",
    "ObstacleSpec",
    "StaticLayers",
    "VALID_OBSTACLE_MODES",
    "list_maps",
    "load_map",
    "make_random_map",
    "save_map",
    "validate_map",
]
