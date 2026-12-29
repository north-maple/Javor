"""评测子包：回合结果统计（metrics）、GIF 录像（record）与 CLI 评测（evaluate）。

典型用法::

    from sweeper_rl.eval import EpisodeResult, aggregate, run_matrix

命令行评测::

    python -m sweeper_rl.eval.evaluate --maps data/maps --policies random,rule \
        --episodes 20 --out runs/eval --record
"""
from __future__ import annotations

from typing import Any

from . import metrics
from .metrics import (
    CONTRACT_FIELDS,
    METRIC_LABELS,
    NUMERIC_METRICS,
    PERCENT_METRICS,
    EpisodeResult,
    MetricStat,
    aggregate,
    build_json_payload,
    build_markdown_summary,
    format_markdown_table,
    format_metric,
    format_stat,
    group_results,
    read_csv,
    summarize_values,
    write_csv,
    write_json,
)

__version__ = "0.1.0"

# evaluate / record 依赖 numpy 等较重模块，按需延迟导入，保持 import 轻量
_LAZY: dict[str, str] = {
    "run_matrix": "evaluate",
    "run_episode": "evaluate",
    "record_policy": "evaluate",
    "check_determinism": "evaluate",
    "main": "evaluate",
    "build_parser": "evaluate",
    "frame_from_env": "record",
    "frames_to_gif": "record",
    "prepare_headless": "record",
}


def __getattr__(name: str) -> Any:
    """按需加载 evaluate / record 里的函数与类。"""
    module_name = _LAZY.get(name)
    if module_name is None:
        raise AttributeError("module %r has no attribute %r" % (__name__, name))
    from importlib import import_module

    module = import_module("." + module_name, __name__)
    return getattr(module, name)


__all__ = [
    "CONTRACT_FIELDS",
    "METRIC_LABELS",
    "NUMERIC_METRICS",
    "PERCENT_METRICS",
    "EpisodeResult",
    "MetricStat",
    "aggregate",
    "build_json_payload",
    "build_markdown_summary",
    "format_markdown_table",
    "format_metric",
    "format_stat",
    "group_results",
    "read_csv",
    "summarize_values",
    "write_csv",
    "write_json",
    "metrics",
    "run_matrix",
    "run_episode",
    "record_policy",
    "check_determinism",
    "main",
    "build_parser",
    "frame_from_env",
    "frames_to_gif",
    "prepare_headless",
]
