"""训练曲线工具：解析 VecMonitor 的 monitor.csv，导出 CSV 与 PNG。"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List, Sequence

#: 曲线列顺序（CSV 表头）
CURVE_FIELDS: Sequence[str] = (
    "episode",
    "timesteps",
    "episode_return",
    "episode_length",
    "wall_time",
)


def read_monitor_csv(path: Any) -> List[Dict[str, float]]:
    """读取 SB3 Monitor / VecMonitor 写出的 monitor.csv。

    monitor.csv 的前几行是以#开头的元数据注释，数据表头为 r,l,t。
    返回每个回合一行：episode、timesteps（累计步数）、episode_return、
    episode_length、wall_time。
    """
    monitor_path = Path(path)
    if not monitor_path.is_file():
        return []
    data_lines: List[str] = []
    with monitor_path.open("r", encoding="utf-8", newline="") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            data_lines.append(stripped)
    if len(data_lines) <= 1:
        return []
    reader = csv.DictReader(data_lines)
    rows: List[Dict[str, float]] = []
    cumulative_steps = 0
    for index, record in enumerate(reader):
        record = {(key or "").strip(): value for key, value in record.items()}
        try:
            episode_return = float(record.get("r", "nan"))
            episode_length = int(float(record.get("l", "0")))
            wall_time = float(record.get("t", "0"))
        except (TypeError, ValueError):
            continue
        cumulative_steps += episode_length
        rows.append({
            "episode": float(index + 1),
            "timesteps": float(cumulative_steps),
            "episode_return": episode_return,
            "episode_length": float(episode_length),
            "wall_time": wall_time,
        })
    return rows


def write_curve_csv(rows: Sequence[Dict[str, float]], path: Any) -> Path:
    """把训练曲线写成 CSV（即使没有数据也写出表头）。"""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CURVE_FIELDS))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in CURVE_FIELDS})
    return out_path


def _moving_average(values: Sequence[float], window: int = 5) -> List[float]:
    if window <= 1:
        return [float(value) for value in values]
    result: List[float] = []
    for index in range(len(values)):
        start = max(0, index - window + 1)
        chunk = values[start:index + 1]
        result.append(float(sum(chunk) / len(chunk)))
    return result


def plot_training_curve(rows: Sequence[Dict[str, float]], path: Any,
                        title: str = "Training curve") -> Path:
    """画回报 / 回合长度随步数变化的曲线（matplotlib Agg，无窗口）。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    figure, axes = plt.subplots(2, 1, figsize=(8.0, 5.5), sharex=True)
    if rows:
        steps = [row["timesteps"] for row in rows]
        returns = [row["episode_return"] for row in rows]
        lengths = [row["episode_length"] for row in rows]
        axes[0].plot(steps, returns, color="#3a78e0", linewidth=1.0,
                     alpha=0.45, label="episode return")
        axes[0].plot(steps, _moving_average(returns), color="#1f4fa8",
                     linewidth=1.8, label="moving average (5)")
        axes[0].set_ylabel("Episode return")
        axes[0].legend(loc="best", fontsize=8)
        axes[0].grid(alpha=0.25)
        axes[1].plot(steps, lengths, color="#e08a3a", linewidth=1.0,
                     alpha=0.6, label="episode length")
        axes[1].plot(steps, _moving_average(lengths), color="#a85a1f",
                     linewidth=1.8, label="moving average (5)")
        axes[1].set_ylabel("Episode length")
        axes[1].set_xlabel("Timesteps")
        axes[1].legend(loc="best", fontsize=8)
        axes[1].grid(alpha=0.25)
    else:
        for axis in axes:
            axis.text(0.5, 0.5, "no episode finished yet", ha="center",
                      va="center", transform=axis.transAxes, fontsize=11)
            axis.set_axis_off()
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(out_path, dpi=120)
    plt.close(figure)
    return out_path
