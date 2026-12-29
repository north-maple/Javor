"""泛化曲线实验：不同地图尺寸 / 灰尘密度 / 障碍速度下比较三种策略。

对应文档"提高项：不同尺寸/密度/速度下训练测试并给泛化曲线"。

用法：
    python scripts/generalization.py --model dqn=runs/dqn_random/final_model.zip --out runs/generalization

输出：
    runs/generalization/size.csv / density.csv / speed.csv   明细（每种配置 x 种子）
    runs/generalization/generalization.png                   三条泛化曲线
    runs/generalization/summary.md                           表格汇总
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from sweeper_rl.env import SweeperEnv  # noqa: E402
from sweeper_rl.maps import make_random_map  # noqa: E402
from sweeper_rl.policies import make_policy  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

SIZES: Sequence[Tuple[int, int]] = [(10, 8), (12, 10), (14, 10), (16, 12), (18, 14), (20, 14)]
DENSITIES: Sequence[float] = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
SPEEDS: Sequence[int] = [1, 2, 3]


def parse_model_args(items: Sequence[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for item in items or []:
        name, _, path = item.partition("=")
        if not path:
            raise SystemExit("--model 需要形如 dqn=runs/dqn/model.zip")
        out[name.strip()] = path.strip()
    return out


def run_config(policy_name: str, model_path: str | None, *, width: int, height: int,
               dust: float, speed: int, seeds: Sequence[int]) -> Dict[str, Any]:
    returns: List[float] = []
    cleans: List[float] = []
    collisions: List[int] = []
    for seed in seeds:
        spec = make_random_map(width=width, height=height, dust_density=dust,
                               n_obstacles=2, seed=int(seed) + 1000, name="gen")
        # 障碍速度通过地图 JSON 的 speed 字段控制（patrol 模式）
        for ob in spec.obstacles:
            ob.speed = int(speed)
        env = SweeperEnv(map_spec=spec, seed=int(seed))
        policy = make_policy(policy_name, env=env, seed=int(seed), model_path=model_path)
        obs, info = env.reset(seed=int(seed))
        total = 0.0
        while True:
            action = policy.act(obs, info)
            obs, reward, terminated, truncated, info = env.step(action)
            total += float(reward)
            if terminated or truncated:
                break
        returns.append(float(total))
        cleans.append(float(info["cleaned_ratio"]))
        collisions.append(int(info["collisions"]))
        env.close()
    return {
        "policy": policy_name,
        "return": float(np.mean(returns)),
        "clean": float(np.mean(cleans)),
        "collisions": float(np.mean(collisions)),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="泛化曲线：尺寸/灰尘密度/障碍速度")
    parser.add_argument("--policies", default="random,rule,dqn",
                        help="逗号分隔的策略名")
    parser.add_argument("--model", action="append", default=[],
                        help="RL 模型路径，形如 dqn=runs/dqn_random/final_model.zip")
    parser.add_argument("--seeds", default="0-4", help="种子区间，如 0-4")
    parser.add_argument("--out", default="runs/generalization", help="输出目录")
    args = parser.parse_args(argv)

    from sweeper_rl.eval.evaluate import parse_seeds  # 复用评测脚本的种子解析

    seeds = parse_seeds(args.seeds)
    models = parse_model_args(args.model)
    policies = [p.strip() for p in str(args.policies).split(",") if p.strip()]
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    for policy in policies:
        for width, height in SIZES:
            row = run_config(policy, models.get(policy), width=width, height=height,
                             dust=0.15, speed=1, seeds=seeds)
            row.update({"axis": "size", "x": f"{width}x{height}"})
            rows.append(row)
        for density in DENSITIES:
            row = run_config(policy, models.get(policy), width=14, height=10,
                             dust=density, speed=1, seeds=seeds)
            row.update({"axis": "density", "x": f"{density:.2f}"})
            rows.append(row)
        for speed in SPEEDS:
            row = run_config(policy, models.get(policy), width=14, height=10,
                             dust=0.15, speed=speed, seeds=seeds)
            row.update({"axis": "speed", "x": str(speed)})
            rows.append(row)

    # CSV
    with open(out_dir / "generalization.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["axis", "x", "policy", "return", "clean", "collisions"])
        writer.writeheader()
        writer.writerows(rows)

    # Markdown
    lines = ["# 泛化实验：不同尺寸 / 灰尘密度 / 障碍速度", ""]
    for axis, title in (("size", "地图尺寸"), ("density", "灰尘密度"), ("speed", "障碍速度")):
        lines.append(f"## {title}")
        lines.append("")
        lines.append("| 配置 | 策略 | 平均回报 | 清洁率 | 碰撞次数 |")
        lines.append("| --- | --- | --- | --- | --- |")
        for row in rows:
            if row["axis"] != axis:
                continue
            lines.append("| {} | {} | {:.2f} | {:.1f}% | {:.2f} |".format(
                row["x"], row["policy"], row["return"], row["clean"] * 100.0, row["collisions"]))
        lines.append("")
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")

    # 曲线
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager

        for name in ("Microsoft YaHei", "SimHei", "DejaVu Sans"):
            try:
                font_manager.findfont(name, fallback_to_default=False)
                matplotlib.rcParams["font.sans-serif"] = [name]
                break
            except Exception:
                continue
        matplotlib.rcParams["axes.unicode_minus"] = False

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
        for ax, axis, title, xlabel in (
            (axes[0], "size", "不同地图尺寸", "地图尺寸"),
            (axes[1], "density", "不同灰尘密度", "灰尘密度"),
            (axes[2], "speed", "不同障碍速度", "障碍速度（格/步）"),
        ):
            for policy in policies:
                series = [r for r in rows if r["axis"] == axis and r["policy"] == policy]
                xs = [r["x"] for r in series]
                ys = [r["clean"] * 100.0 for r in series]
                ax.plot(xs, ys, marker="o", label=policy)
            ax.set_title(title)
            ax.set_xlabel(xlabel)
            ax.set_ylabel("清洁率 (%)")
            ax.grid(alpha=0.3)
            ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "generalization.png", dpi=130)
        plt.close(fig)
        print("曲线已保存", out_dir / "generalization.png")
    except Exception as exc:  # pragma: no cover - 画图失败不影响数据
        print("画图失败（数据仍已保存）：", exc)

    print("完成，共", len(rows), "行 ->", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
