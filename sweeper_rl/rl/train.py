"""DQN / PPO 训练入口（命令行）。

用法示例::

    python -m sweeper_rl.rl.train --algo dqn --map data/maps/practice_01.json ^
        --timesteps 20000 --seed 0 --out runs/dqn_smoke

约定（CONTRACT.md 第 2、11 节）：

- 训练前把 torch / BLAS 线程限制为 1，避免占满 CPU；
- 每个回合有最大步数（--max-steps），每 --save-freq 步保存一次检查点；
- 训练结束保存模型与训练曲线 CSV/PNG，并自动跑 3 回合打印成绩。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

# 必须在导入 numpy / torch 之前设置，才能真正限制底层线程池。
for _thread_var in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_thread_var, "1")

# matplotlib 默认把字体缓存写到用户目录，沙箱下可能没有写权限；
# 指到系统临时目录（通常是工作区 _tmp）即可避免每次画图的告警。
os.environ.setdefault("MPLCONFIGDIR", str(__import__("tempfile").gettempdir()))

import numpy as np

from sweeper_rl import config as cfg

from . import plots

DEFAULT_MAP = "data/maps/practice_01.json"
ALGO_CHOICES = ("dqn", "ppo")
EVAL_FIELDS: Sequence[str] = (
    "episode",
    "episode_return",
    "cleaned_ratio",
    "collisions",
    "steps",
    "battery_left",
    "success",
    "returned",
    "terminated_reason",
)


# ---------------------------------------------------------------------------
# 环境构造
# ---------------------------------------------------------------------------
def configure_cpu(threads: int = 1) -> None:
    """限制 torch 线程数（默认会用满所有核心，训练时容易把机器拖死）。"""
    import torch

    torch.set_num_threads(max(1, int(threads)))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # 已经启动过并行工作后无法再改，忽略即可。
        pass


def make_env_config(max_steps: Optional[int]) -> Any:
    """按 --max-steps 生成 EnvConfig（None/非正数时用默认值）。"""
    if max_steps is None or int(max_steps) <= 0:
        return cfg.EnvConfig()
    return cfg.EnvConfig(max_steps=int(max_steps))


def make_env(map_path: str, seed: int, max_steps: int,
             render_mode: Optional[str] = None) -> Any:
    """按 CONTRACT.md 第 6 节的签名构造 SweeperEnv（延迟导入）。"""
    from sweeper_rl.env import SweeperEnv

    env_config = make_env_config(max_steps)
    key = str(map_path).strip().lower()
    if key in ("random", "auto", "random_map"):
        # 随机地图训练：每回合换一张新图，避免模型记住单张地图的固定路线。
        from .random_map_env import RandomMapEnv
        return RandomMapEnv(config=env_config, seed=int(seed))
    if key in ("practice", "mixed", "practice_maps"):
        # 练习地图轮换：每回合换一张 data/maps/practice_*.json，贴近评测分布。
        from .multi_map_env import MultiMapEnv
        return MultiMapEnv(config=env_config, seed=int(seed))
    try:
        return SweeperEnv(json_path=str(map_path), config=env_config,
                          render_mode=render_mode, seed=int(seed))
    except TypeError:
        # 兼容尚不支持构造参数 seed 的实现：构造后再 reset(seed=...)。
        env = SweeperEnv(json_path=str(map_path), config=env_config,
                         render_mode=render_mode)
        reset = getattr(env, "reset", None)
        if callable(reset):
            reset(seed=int(seed))
        return env


def make_vec_env(map_path: str, seed: int, max_steps: int, n_envs: int = 1) -> Any:
    """把若干独立环境包成 DummyVecEnv（单进程，避免多进程抢 CPU）。"""
    from stable_baselines3.common.vec_env import DummyVecEnv

    count = max(1, int(n_envs))
    env_fns = [
        (lambda i=i: make_env(map_path, int(seed) + i, int(max_steps)))
        for i in range(count)
    ]
    return DummyVecEnv(env_fns)


# ---------------------------------------------------------------------------
# 训练
# ---------------------------------------------------------------------------
def run_training(args: argparse.Namespace) -> Dict[str, Any]:
    """执行一次完整训练：学习 -> 保存模型/曲线 -> 跑 3 回合评估。"""
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = out_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    configure_cpu(int(args.threads))
    import torch

    torch.manual_seed(int(args.seed))
    random.seed(int(args.seed))
    np.random.seed(int(args.seed))

    from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
    from stable_baselines3.common.vec_env import VecMonitor

    from . import dqn as dqn_module
    from . import ppo as ppo_module

    vec_env = make_vec_env(args.map, int(args.seed), int(args.max_steps), int(args.n_envs))
    vec_env = VecMonitor(vec_env, filename=str(out_dir / "monitor.csv"))
    seed_fn = getattr(vec_env, "seed", None)
    if callable(seed_fn):
        try:
            seed_fn(int(args.seed))
        except Exception:  # noqa: BLE001 - 不同 SB3 版本签名差异
            pass

    builders = {"dqn": dqn_module.build_model, "ppo": ppo_module.build_model}
    model = builders[args.algo](vec_env, seed=int(args.seed), device=args.device,
                                verbose=int(args.verbose))

    save_freq = max(1, int(args.save_freq))
    callbacks = CallbackList([
        CheckpointCallback(
            save_freq=max(1, save_freq // max(1, int(args.n_envs))),
            save_path=str(checkpoint_dir),
            name_prefix=str(args.algo),
            verbose=0,
        )
    ])

    print(
        "[train] algo=" + str(args.algo) + " map=" + str(args.map)
        + " timesteps=" + str(args.timesteps) + " seed=" + str(args.seed)
        + " max_steps=" + str(args.max_steps) + " out=" + str(out_dir),
        flush=True,
    )
    started = time.time()
    model.learn(total_timesteps=int(args.timesteps), callback=callbacks,
                progress_bar=False)
    elapsed = time.time() - started

    final_path = out_dir / "final_model.zip"
    model.save(str(final_path))
    best_path = out_dir / "best_model.zip"
    shutil.copyfile(final_path, best_path)
    # 约定别名：评测脚本默认在 runs/<algo>/model.zip 找模型（CONTRACT 第 11 节）。
    alias_path = out_dir / "model.zip"
    shutil.copyfile(final_path, alias_path)
    # VecMonitor 在 close 时把缓冲写盘，之后才能解析曲线。
    vec_env.close()

    curve_rows = plots.read_monitor_csv(out_dir / "monitor.csv")
    curve_csv = plots.write_curve_csv(curve_rows, out_dir / "train_curve.csv")
    curve_png = plots.plot_training_curve(
        curve_rows, out_dir / "train_curve.png",
        title=str(args.algo).upper() + " training on " + Path(str(args.map)).stem,
    )
    if not curve_rows:
        print("[train] 警告：没有任何回合结束，训练曲线为空；可增大 --timesteps 或 --max-steps。",
              file=sys.stderr)
    else:
        print("[train] 完成 " + str(len(curve_rows)) + " 个训练回合，"
              "曲线已写入 " + str(curve_png.name), flush=True)

    meta: Dict[str, Any] = {
        "algo": str(args.algo),
        "map": str(args.map),
        "timesteps": int(args.timesteps),
        "seed": int(args.seed),
        "max_steps": int(args.max_steps),
        "n_envs": int(args.n_envs),
        "save_freq": save_freq,
        "device": str(args.device),
        "threads": int(args.threads),
        "elapsed_seconds": round(elapsed, 2),
        "episodes_finished": len(curve_rows),
        "model_path": str(final_path),
        "best_model_path": str(best_path),
        "model_zip": str(alias_path),
        "curve_csv": str(curve_csv),
        "curve_png": str(curve_png),
        "versions": _versions(),
    }

    if not args.no_eval and int(args.eval_episodes) > 0:
        eval_results = evaluate_model(final_path, args, int(args.eval_episodes))
        meta["eval_episodes"] = eval_results
        if eval_results:
            meta["eval_mean_return"] = round(
                float(np.mean([row["episode_return"] for row in eval_results])), 3)
            meta["eval_mean_cleaned_ratio"] = round(
                float(np.mean([row["cleaned_ratio"] for row in eval_results])), 4)

    (out_dir / "train_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def _versions() -> Dict[str, str]:
    """记录关键库版本，便于复现实验。"""
    versions: Dict[str, str] = {}
    for name in ("numpy", "torch", "gymnasium", "stable_baselines3", "matplotlib"):
        try:
            module = __import__(name)
            versions[name] = str(getattr(module, "__version__", "unknown"))
        except Exception:  # noqa: BLE001 - 缺库时不影响训练结果
            versions[name] = "missing"
    return versions


# ---------------------------------------------------------------------------
# 训练后评估
# ---------------------------------------------------------------------------
def evaluate_model(model_path: Any, args: argparse.Namespace,
                   episodes: int = 3) -> List[Dict[str, Any]]:
    """加载刚训练好的模型，跑若干完整回合并打印成绩表。"""
    from sweeper_rl.policies import make_policy

    policy = make_policy(str(args.algo), model_path=str(model_path),
                         seed=int(args.seed) + 1)
    env = make_env(str(args.map), int(args.seed) + 1, int(args.max_steps))
    results: List[Dict[str, Any]] = []
    try:
        for episode in range(int(episodes)):
            obs, info = env.reset(seed=int(args.seed) + 1000 + episode)
            policy.reset()
            policy.attach_env(env)
            total_return = 0.0
            terminated = False
            truncated = False
            steps = 0
            while not (terminated or truncated):
                action = int(policy.act(obs, info))
                obs, reward, terminated, truncated, info = env.step(action)
                total_return += float(reward)
                steps += 1
            results.append({
                "episode": episode + 1,
                "episode_return": round(total_return, 3),
                "cleaned_ratio": round(float(info.get("cleaned_ratio", 0.0)), 4),
                "collisions": int(info.get("collisions", 0)),
                "steps": int(info.get("steps", steps)),
                "battery_left": round(float(info.get("battery", 0.0)), 2),
                "success": bool(info.get("success", False)),
                "returned": bool(info.get("returned", False)),
                "terminated_reason": str(info.get("terminated_reason", "")),
            })
    finally:
        close = getattr(env, "close", None)
        if callable(close):
            close()
    write_eval_csv(results, Path(args.out) / "eval_episodes.csv")
    print_eval_table(results)
    return results


def write_eval_csv(results: Sequence[Dict[str, Any]], path: Any) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(EVAL_FIELDS))
        writer.writeheader()
        for row in results:
            writer.writerow({key: row.get(key, "") for key in EVAL_FIELDS})
    return out_path


def print_eval_table(results: Sequence[Dict[str, Any]]) -> None:
    """打印训练后的 3 回合成绩表（表头用英文，避免控制台宽度问题）。"""
    print("")
    print("[train] 训练后评估（贪心策略，" + str(len(results)) + " 回合）")
    header = "{:>4} {:>10} {:>8} {:>6} {:>6} {:>7} {:>5} {:>5}  {}".format(
        "ep", "return", "clean", "coll", "steps", "batt", "succ", "ret", "reason")
    print(header)
    print("-" * max(len(header), 60))
    for row in results:
        print("{:>4} {:>10.2f} {:>8} {:>6} {:>6} {:>7.2f} {:>5} {:>5}  {}".format(
            row["episode"],
            row["episode_return"],
            "{:.1%}".format(float(row["cleaned_ratio"])),
            row["collisions"],
            row["steps"],
            float(row["battery_left"]),
            "Y" if row["success"] else "N",
            "Y" if row["returned"] else "N",
            row["terminated_reason"],
        ))
    if results:
        mean_return = float(np.mean([row["episode_return"] for row in results]))
        mean_clean = float(np.mean([row["cleaned_ratio"] for row in results]))
        mean_steps = float(np.mean([row["steps"] for row in results]))
        mean_coll = float(np.mean([row["collisions"] for row in results]))
        print("-" * max(len(header), 60))
        print("{:>4} {:>10.2f} {:>8} {:>6.1f} {:>6.1f}".format(
            "mean", mean_return, "{:.1%}".format(mean_clean), mean_coll, mean_steps))


# ---------------------------------------------------------------------------
# 命令行
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m sweeper_rl.rl.train",
        description="训练 DQN / PPO 扫地机器人策略（单线程 CPU）",
    )
    parser.add_argument("--algo", choices=ALGO_CHOICES, default="dqn",
                        help="训练算法，默认 dqn")
    parser.add_argument("--map", default=DEFAULT_MAP,
                        help="地图 JSON 路径；填 random 表示每回合随机生成地图（域随机化），"
                             "填 practice 表示在 data/maps/practice_*.json 间轮换")
    parser.add_argument("--timesteps", type=int, default=50_000,
                        help="总训练步数上限")
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    parser.add_argument("--out", default=None,
                        help="输出目录（模型/曲线/日志），默认 runs/<algo>")
    parser.add_argument("--max-steps", type=int, default=cfg.EnvConfig().max_steps,
                        help="单个回合的最大步数")
    parser.add_argument("--save-freq", type=int, default=5_000,
                        help="每隔多少训练步保存一次检查点")
    parser.add_argument("--n-envs", type=int, default=1, help="并行环境数（默认 1）")
    parser.add_argument("--device", default="cpu", help="torch 设备，默认 cpu")
    parser.add_argument("--threads", type=int, default=1,
                        help="torch 线程数，默认 1（限制 CPU）")
    parser.add_argument("--eval-episodes", type=int, default=3,
                        help="训练后自动评估的回合数，默认 3")
    parser.add_argument("--no-eval", action="store_true", help="训练后不跑评估回合")
    parser.add_argument("--verbose", type=int, default=1, help="SB3 日志级别")
    args = parser.parse_args(argv)

    if args.out is None:
        args.out = "runs/" + str(args.algo)
    if int(args.timesteps) <= 0:
        parser.error("--timesteps 必须为正整数")
    if int(args.save_freq) <= 0:
        parser.error("--save-freq 必须为正整数")
    if int(args.n_envs) <= 0:
        parser.error("--n-envs 必须为正整数")
    if str(args.map).strip().lower() not in ("random", "auto", "random_map",
                                              "practice", "mixed", "practice_maps") \
            and not Path(str(args.map)).is_file():
        parser.error("地图文件不存在：" + str(args.map))
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        meta = run_training(args)
    except KeyboardInterrupt:
        print("[train] 训练被中断", file=sys.stderr)
        return 130
    print("")
    print("[train] 完成：模型 " + str(meta["model_path"]))
    print("[train] 曲线 " + str(meta["curve_png"]) + " / " + str(meta["curve_csv"]))
    print("[train] 用时 " + str(meta["elapsed_seconds"]) + "s，"
          "结束回合数 " + str(meta["episodes_finished"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
