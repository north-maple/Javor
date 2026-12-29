"""评测指标的数据结构、聚合统计与输出（Markdown / CSV / JSON）。

统计口径以 CONTRACT.md 第 10 节为准：每个（策略 x 地图 x 种子）回合记录
policy, map, seed, episode_return, cleaned_ratio, collisions, steps,
success, returned, battery_left, terminated_reason 共 11 个字段。

聚合约定：
- 均值使用算术平均，标准差使用样本标准差（ddof=1，n=1 时为 0）；
- 报告里以「均值 ± 标准差」展示；
- cleaned_ratio / success / returned 在 Markdown 中以百分比展示，
  CSV / JSON 保留原始数值（比例 0~1、布尔值），便于二次分析。
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

# --------------------------------------------------------------------------
# 契约字段（CSV 列顺序与 CONTRACT.md 完全一致）
# --------------------------------------------------------------------------
CONTRACT_FIELDS: Tuple[str, ...] = (
    "policy",
    "map",
    "seed",
    "episode_return",
    "cleaned_ratio",
    "collisions",
    "steps",
    "success",
    "returned",
    "battery_left",
    "terminated_reason",
)

# 参与均值/标准差统计的数值字段
NUMERIC_METRICS: Tuple[str, ...] = (
    "episode_return",
    "cleaned_ratio",
    "collisions",
    "steps",
    "success",
    "returned",
    "battery_left",
)

METRIC_LABELS: Dict[str, str] = {
    "episode_return": "平均回报",
    "cleaned_ratio": "清洁率",
    "collisions": "碰撞次数",
    "steps": "步数",
    "success": "成功率",
    "returned": "返航成功率",
    "battery_left": "剩余电量",
}

# 以百分比展示的指标（CSV/JSON 仍保留 0~1 的比例）
PERCENT_METRICS = frozenset({"cleaned_ratio", "success", "returned"})

# Markdown 表格列顺序及小数位
_TABLE_COLUMNS: Tuple[Tuple[str, str, int], ...] = (
    ("episode_return", "平均回报", 2),
    ("cleaned_ratio", "清洁率", 1),
    ("success", "成功率", 1),
    ("returned", "返航成功率", 1),
    ("collisions", "碰撞次数", 2),
    ("steps", "步数", 1),
    ("battery_left", "剩余电量", 1),
)


# --------------------------------------------------------------------------
# 类型转换小工具（对 numpy 标量与字符串都宽容）
# --------------------------------------------------------------------------
def _as_float(value: Any, default: float = 0.0) -> float:
    """尽量转成 float；失败时返回默认值。"""
    if value is None:
        return float(default)
    if isinstance(value, bool):
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _as_int(value: Any, default: int = 0) -> int:
    """尽量转成 int；失败时返回默认值。"""
    if value is None:
        return int(default)
    if isinstance(value, bool):
        return int(value)
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return int(default)


def _as_bool(value: Any, default: bool = False) -> bool:
    """把 1/0、"true"/"false"、布尔值等统一成 bool。"""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("1", "true", "yes", "y", "t"):
            return True
        if text in ("0", "false", "no", "n", "f", ""):
            return False
    return default


# --------------------------------------------------------------------------
# 单回合结果
# --------------------------------------------------------------------------
@dataclass
class EpisodeResult:
    """一个（策略 x 地图 x 种子）回合的评测结果。"""

    policy: str
    map: str
    seed: int
    episode_return: float
    cleaned_ratio: float
    collisions: int
    steps: int
    success: bool
    returned: bool
    battery_left: float
    terminated_reason: str = ""
    # 额外诊断信息：只写进 JSON，不进 CSV 契约列
    extra: Dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------ 序列化
    def to_row(self) -> Dict[str, Any]:
        """按契约字段顺序返回纯 Python 类型的字典。"""
        return {
            "policy": str(self.policy),
            "map": str(self.map),
            "seed": int(self.seed),
            "episode_return": float(self.episode_return),
            "cleaned_ratio": float(self.cleaned_ratio),
            "collisions": int(self.collisions),
            "steps": int(self.steps),
            "success": bool(self.success),
            "returned": bool(self.returned),
            "battery_left": float(self.battery_left),
            "terminated_reason": str(self.terminated_reason),
        }

    @classmethod
    def from_row(cls, row: Any) -> "EpisodeResult":
        """从 dict / CSV 行 / 对象重建结果，容忍字符串形式的数字与布尔。"""
        if isinstance(row, Mapping):
            get = row.get
        else:
            get = lambda key, default=None: getattr(row, key, default)  # noqa: E731
        extra = get("extra", None)
        return cls(
            policy=str(get("policy", "") or ""),
            map=str(get("map", "") or ""),
            seed=_as_int(get("seed", 0)),
            episode_return=_as_float(get("episode_return", 0.0)),
            cleaned_ratio=_as_float(get("cleaned_ratio", 0.0)),
            collisions=_as_int(get("collisions", 0)),
            steps=_as_int(get("steps", 0)),
            success=_as_bool(get("success", False)),
            returned=_as_bool(get("returned", False)),
            battery_left=_as_float(get("battery_left", 0.0)),
            terminated_reason=str(get("terminated_reason", "") or ""),
            extra=dict(extra) if isinstance(extra, Mapping) else {},
        )


# --------------------------------------------------------------------------
# 聚合统计
# --------------------------------------------------------------------------
@dataclass
class MetricStat:
    """单个指标的统计量。"""

    count: int
    mean: float
    std: float
    min: float
    max: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "count": int(self.count),
            "mean": float(self.mean),
            "std": float(self.std),
            "min": float(self.min),
            "max": float(self.max),
        }


def summarize_values(values: Sequence[float]) -> MetricStat:
    """计算均值 / 样本标准差（ddof=1）/ 最小值 / 最大值。"""
    clean = [float(v) for v in values]
    n = len(clean)
    if n == 0:
        return MetricStat(0, 0.0, 0.0, 0.0, 0.0)
    mean = sum(clean) / n
    if n > 1:
        variance = sum((v - mean) ** 2 for v in clean) / (n - 1)
        std = math.sqrt(variance)
    else:
        std = 0.0
    return MetricStat(n, float(mean), float(std), float(min(clean)), float(max(clean)))


def group_results(
    results: Sequence[EpisodeResult], by: Sequence[str] = ("policy",)
) -> Dict[Tuple[str, ...], List[EpisodeResult]]:
    """按指定字段分组，返回按 key 排序的有序字典。"""
    if not by:
        raise ValueError("by 不能为空")
    groups: Dict[Tuple[str, ...], List[EpisodeResult]] = {}
    for row in results:
        row_dict = row.to_row()
        missing = [name for name in by if name not in row_dict]
        if missing:
            raise KeyError("无法按 %r 分组：行内缺少字段 %r" % (tuple(by), missing))
        key = tuple(str(row_dict[name]) for name in by)
        groups.setdefault(key, []).append(row)
    return {key: groups[key] for key in sorted(groups)}


def aggregate(
    results: Sequence[EpisodeResult], by: Sequence[str] = ("policy",)
) -> List[Dict[str, Any]]:
    """按维度聚合，返回每个分组一行、包含 count + 各指标统计量的列表。

    结果同时提供嵌套的 metrics 与平铺的 <metric>_mean / <metric>_std，
    方便 JSON 消费与表格渲染。
    """
    summaries: List[Dict[str, Any]] = []
    for key, rows in group_results(results, by).items():
        entry: Dict[str, Any] = {name: key[i] for i, name in enumerate(by)}
        entry["count"] = len(rows)
        metrics: Dict[str, Dict[str, float]] = {}
        for metric in NUMERIC_METRICS:
            stat = summarize_values([float(getattr(row, metric)) for row in rows])
            metrics[metric] = stat.to_dict()
            entry[metric + "_mean"] = stat.mean
            entry[metric + "_std"] = stat.std
        entry["metrics"] = metrics
        summaries.append(entry)
    return summaries


# --------------------------------------------------------------------------
# 展示格式化
# --------------------------------------------------------------------------
def format_stat(stat: Any, *, percent: bool = False, digits: int = 2) -> str:
    """把 MetricStat / dict 格式化成「均值 ± 标准差」（百分比可选用）。"""
    if isinstance(stat, MetricStat):
        mean, std = stat.mean, stat.std
    else:
        mean = _as_float(stat.get("mean", 0.0))
        std = _as_float(stat.get("std", 0.0))
    if percent:
        return ("%." + str(digits) + "f%% ± %." + str(digits) + "f%%") % (
            mean * 100,
            std * 100,
        )
    return ("%." + str(digits) + "f ± %." + str(digits) + "f") % (mean, std)


def format_metric(entry: Mapping[str, Any], metric: str, digits: int = 2) -> str:
    """从聚合行里取某个指标并格式化。"""
    stat = (entry.get("metrics") or {}).get(metric)
    if stat is None:
        stat = {
            "mean": entry.get(metric + "_mean", 0.0),
            "std": entry.get(metric + "_std", 0.0),
        }
    return format_stat(stat, percent=metric in PERCENT_METRICS, digits=digits)


_KEY_FIELDS: Dict[str, str] = {
    "策略": "policy",
    "地图": "map",
    "种子": "seed",
    "子集": "subset",
}


def format_markdown_table(
    entries: Sequence[Mapping[str, Any]], key_names: Sequence[str] = ("策略",)
) -> str:
    """把聚合结果渲染成 Markdown 表格（含均值 ± 标准差）。"""
    header = list(key_names) + ["回合数"] + [label for _, label, _ in _TABLE_COLUMNS]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * len(header)) + " |",
    ]
    for entry in entries:
        cells = [str(entry.get(_KEY_FIELDS.get(key, key), "")) for key in key_names]
        cells.append(str(entry.get("count", 0)))
        for metric, _label, digits in _TABLE_COLUMNS:
            cells.append(format_metric(entry, metric, digits=digits))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _dumps(value: Any) -> str:
    """JSON 紧凑序列化（用于报告中的原始行回显）。"""
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def build_markdown_summary(
    results: Sequence[EpisodeResult],
    *,
    meta: Mapping[str, Any] | None = None,
    determinism: Mapping[str, Any] | None = None,
    by_map: bool = True,
) -> str:
    """生成完整的 summary.md 文本：配置 + 总体表 + 分地图表 + 确定性校验。"""
    rows = list(results)
    meta = dict(meta or {})
    lines: List[str] = ["# 自动评测汇总", ""]

    lines.append("## 运行配置")
    lines.append("")
    lines.append("- 生成时间：" + str(meta.get("generated_at", "-")))
    lines.append("- 地图：" + "、".join(str(m) for m in (meta.get("maps") or [])))
    lines.append("- 策略：" + "、".join(str(p) for p in (meta.get("policies") or [])))
    lines.append("- 种子：" + ", ".join(str(s) for s in (meta.get("seeds") or [])))
    lines.append("- 总回合数：" + str(len(rows)))
    if meta.get("command"):
        lines.append("- 命令行：" + str(meta["command"]))
    if meta.get("skipped_policies"):
        lines.append("- 跳过的策略：")
        for name, reason in dict(meta["skipped_policies"]).items():
            lines.append("  - " + str(name) + "：" + str(reason))
    lines.append("")

    by_policy = aggregate(rows, ("policy",))
    lines.append("## 策略总体表现（所有地图 x 种子）")
    lines.append("")
    lines.append(format_markdown_table(by_policy, ("策略",)))
    lines.append("")

    if by_map:
        by_policy_map = aggregate(rows, ("policy", "map"))
        lines.append("## 分地图表现")
        lines.append("")
        lines.append(format_markdown_table(by_policy_map, ("策略", "地图")))
        lines.append("")

    lines.append("## 字段说明")
    lines.append("")
    lines.append("- 表中数值为「均值 ± 标准差」（样本标准差，ddof=1）。")
    lines.append("- 清洁率、成功率、返航成功率以百分比展示；CSV/JSON 中保留 0~1 比例。")
    lines.append("- 返航成功率 = returned=True 的回合占比（低电量后成功回到充电座）。")
    lines.append("- 单回合明细见 results.csv，机器可读汇总见 summary.json。")
    lines.append("")

    if determinism is not None:
        lines.append("## 确定性校验")
        lines.append("")
        if determinism.get("identical"):
            lines.append(
                "- 结论：**通过**。同一（策略, 地图, 种子）连续两次完整回合结果逐字段一致。"
            )
            lines.append(
                "- 校验组合："
                + str(determinism.get("policy"))
                + " / "
                + str(determinism.get("map"))
                + " / seed="
                + str(determinism.get("seed"))
            )
            lines.append("- 两次结果：" + _dumps(determinism.get("row", {})))
        else:
            lines.append(
                "- 结论：**未通过**。同一（策略, 地图, 种子）两次回合结果不一致。"
            )
            lines.append("- 第一次：" + _dumps(determinism.get("row_a", {})))
            lines.append("- 第二次：" + _dumps(determinism.get("row_b", {})))
        if determinism.get("checked_at"):
            lines.append("- 校验时间：" + str(determinism["checked_at"]))
        lines.append("")

    if rows:
        success_count = sum(1 for r in rows if r.success)
        returned_count = sum(1 for r in rows if r.returned)
        lines.append("## 备注")
        lines.append("")
        lines.append(
            "- 全部 "
            + str(len(rows))
            + " 个回合中：成功清扫 "
            + str(success_count)
            + " 次，完成返航 "
            + str(returned_count)
            + " 次。"
        )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


# --------------------------------------------------------------------------
# 文件输出
# --------------------------------------------------------------------------
def _csv_cell(value: Any) -> str:
    """CSV 单元格：浮点用最短往返表示，布尔用 1/0，其余 str。"""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, float):
        return repr(float(value))
    if isinstance(value, int):
        return str(int(value))
    return str(value)


def write_csv(results: Sequence[EpisodeResult], path: str | Path) -> Path:
    """把回合结果写成 CSV（表头为契约字段顺序）。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(CONTRACT_FIELDS)
        for row in results:
            data = row.to_row()
            writer.writerow([_csv_cell(data[name]) for name in CONTRACT_FIELDS])
    return target


def read_csv(path: str | Path) -> List[EpisodeResult]:
    """读回 write_csv 产出的结果文件。"""
    source = Path(path)
    with source.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            return []
        missing = [name for name in CONTRACT_FIELDS if name not in reader.fieldnames]
        if missing:
            raise ValueError(
                "CSV 缺少契约字段: %r；实际表头=%r" % (missing, reader.fieldnames)
            )
        return [EpisodeResult.from_row(row) for row in reader]


def build_json_payload(
    results: Sequence[EpisodeResult],
    *,
    meta: Mapping[str, Any] | None = None,
    determinism: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    """组装 summary.json 的内容。"""
    rows = list(results)
    payload: Dict[str, Any] = {
        "meta": dict(meta or {}),
        "field_order": list(CONTRACT_FIELDS),
        "episodes": [row.to_row() for row in rows],
        "summary": {
            "by_policy": aggregate(rows, ("policy",)),
            "by_policy_map": aggregate(rows, ("policy", "map")),
        },
    }
    if determinism is not None:
        payload["determinism"] = dict(determinism)
    return payload


def write_json(
    results: Sequence[EpisodeResult],
    path: str | Path,
    *,
    meta: Mapping[str, Any] | None = None,
    determinism: Mapping[str, Any] | None = None,
) -> Path:
    """把汇总结果写成 JSON（UTF-8、2 空格缩进、保留中文）。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = build_json_payload(results, meta=meta, determinism=determinism)
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return target


__all__ = [
    "CONTRACT_FIELDS",
    "NUMERIC_METRICS",
    "METRIC_LABELS",
    "PERCENT_METRICS",
    "EpisodeResult",
    "MetricStat",
    "summarize_values",
    "group_results",
    "aggregate",
    "format_stat",
    "format_metric",
    "format_markdown_table",
    "build_markdown_summary",
    "write_csv",
    "read_csv",
    "build_json_payload",
    "write_json",
]
