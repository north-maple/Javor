"""自动评测命令行：多地图 x 多策略 x 多随机种子，输出统计表与可回放 GIF。

用法::

    python -m sweeper_rl.eval.evaluate --maps data/maps --policies random,rule \
        --episodes 20 --seeds 0-19 --out runs/eval --record

约定（CONTRACT.md 第 10 节）：
- 每个（策略 x 地图 x 种子）跑满一个回合，记录 11 个契约字段；
- 产物：results.csv（逐回合）、summary.md（均值 ± 标准差）、summary.json；
- --record 为每个策略录 1 回合 GIF（优先复用环境 render，SDL dummy 无窗口运行）。

行数关系：CSV 数据行 = 策略数 x 地图数 x 有效种子数。
--seeds 未指定时，--episodes N 等价于使用种子 0..N-1；两者同时指定时取种子的前 N 个。
"""
from __future__ import annotations

import argparse
import glob as globmod
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from . import metrics
from .metrics import EpisodeResult
from .record import frame_from_env, frames_to_gif, prepare_headless

# 仓库根目录（sweeper_rl/eval/evaluate.py -> parents[2]）
REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_MAPS = "data/maps"
DEFAULT_POLICIES = "random,rule"
DEFAULT_OUT = "runs/eval"
DEFAULT_SEEDS = "0-19"
KNOWN_POLICIES: Tuple[str, ...] = ("random", "rule", "dqn", "ppo")


# --------------------------------------------------------------------------
# 参数解析
# --------------------------------------------------------------------------
def parse_seeds(spec: str) -> List[int]:
    """解析种子表达式：支持 0-19、0,3,7、0-4,9 等写法（含端点、去重保序）。"""
    text = str(spec or "").strip()
    if not text:
        return []
    seeds: List[int] = []
    for token in text.replace("，", ",").split(","):
        token = token.strip()
        if not token:
            continue
        try:
            if "-" in token:
                left, right = token.split("-", 1)
                start, end = int(left.strip()), int(right.strip())
                step = 1 if end >= start else -1
                seeds.extend(range(start, end + step, step))
            else:
                seeds.append(int(token))
        except ValueError as exc:
            raise ValueError("无法解析种子 %r（期望 0-19 或 0,3,7 形式）" % token) from exc
    unique: List[int] = []
    seen = set()
    for seed in seeds:
        if seed < 0:
            raise ValueError("种子必须是非负整数，得到 %r" % seed)
        if seed in seen:
            continue
        seen.add(seed)
        unique.append(seed)
    return unique


def parse_policies(spec: str) -> List[str]:
    """解析策略列表并去重保序，非法名字直接报错。"""
    text = str(spec or "").strip()
    if not text:
        raise ValueError("策略列表不能为空")
    names: List[str] = []
    for token in text.replace("，", ",").split(","):
        name = token.strip().lower()
        if not name:
            continue
        if name not in KNOWN_POLICIES:
            raise ValueError(
                "未知策略 %r，可选：%s" % (name, ", ".join(KNOWN_POLICIES))
            )
        if name not in names:
            names.append(name)
    if not names:
        raise ValueError("策略列表不能为空")
    return names


def resolve_maps(spec: str) -> List[Path]:
    """把 --maps 解析成地图文件列表：目录取全部 *.json，支持逗号分隔与通配符。"""
    text = str(spec or DEFAULT_MAPS).strip()
    found: List[Path] = []
    for part in text.replace("，", ",").split(","):
        part = part.strip()
        if not part:
            continue
        pattern = part if Path(part).is_absolute() else str(REPO_ROOT / part)
        if any(ch in part for ch in "*?["):
            found.extend(
                Path(item) for item in sorted(globmod.glob(pattern, recursive=True))
                if Path(item).is_file()
            )
            continue
        target = Path(pattern)
        if target.is_dir():
            found.extend(sorted(target.glob("*.json")))
        elif target.is_file():
            found.append(target)
        else:
            raise FileNotFoundError("地图路径不存在：%s" % target)
    unique: List[Path] = []
    seen = set()
    for item in found:
        key = item.resolve()
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    unique.sort(key=lambda path: path.stem)
    if not unique:
        raise FileNotFoundError("没有找到任何地图文件：%s" % text)
    return unique


def map_name(path: Path) -> str:
    """地图显示名：优先用 JSON 里的 name，缺失时退回文件名。"""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        name = data.get("name")
        if name:
            return str(name)
    except Exception:
        pass
    return Path(path).stem


def effective_seeds(spec: Optional[str], episodes: Optional[int]) -> List[int]:
    """确定实际使用的种子列表。"""
    if spec is None:
        if episodes is None:
            return parse_seeds(DEFAULT_SEEDS)
        if int(episodes) <= 0:
            raise ValueError("--episodes 必须是正整数，得到 %r" % (episodes,))
        return list(range(int(episodes)))
    seeds = parse_seeds(spec)
    if not seeds:
        raise ValueError("--seeds 解析为空")
    if episodes is not None:
        if int(episodes) <= 0:
            raise ValueError("--episodes 必须是正整数，得到 %r" % (episodes,))
        if int(episodes) < len(seeds):
            seeds = seeds[: int(episodes)]
    return seeds


def resolve_model_paths(
    policies: Sequence[str],
    model_dir: str = "runs",
    model_spec: Optional[str] = None,
) -> Dict[str, str]:
    """为 RL 策略定位模型文件：默认找 runs/<algo>/model.zip，其次任意 *.zip。

    --model 可显式覆盖，如 --model dqn=runs/dqn/best.zip,ppo=runs/ppo/model.zip。
    """
    paths: Dict[str, str] = {}
    base = Path(model_dir)
    if not base.is_absolute():
        base = REPO_ROOT / base
    for name in policies:
        if name not in ("dqn", "ppo"):
            continue
        preferred = base / name / "model.zip"
        if preferred.is_file():
            paths[name] = str(preferred)
            continue
        folder = base / name
        if folder.is_dir():
            candidates = sorted(folder.glob("*.zip"))
            if candidates:
                paths[name] = str(candidates[-1])
    if model_spec:
        for part in str(model_spec).replace("，", ",").split(","):
            if "=" not in part:
                continue
            key, value = part.split("=", 1)
            key = key.strip().lower()
            value = value.strip()
            if key and value:
                paths[key] = str(Path(value) if Path(value).is_absolute() else REPO_ROOT / value)
    return paths


# --------------------------------------------------------------------------
# 环境 / 策略工厂（可注入，便于无环境依赖的自测）
# --------------------------------------------------------------------------
def default_env_factory(
    map_path: Path, seed: Optional[int] = None, render_mode: Optional[str] = None
) -> Any:
    """默认环境工厂：按契约 6 章的 SweeperEnv 构造。"""
    from sweeper_rl.env import SweeperEnv

    return SweeperEnv(json_path=str(map_path), render_mode=render_mode, seed=seed)


def default_policy_factory(
    name: str,
    env: Any = None,
    seed: Optional[int] = None,
    model_path: Optional[str] = None,
) -> Any:
    """默认策略工厂：统一走 sweeper_rl.policies.make_policy。"""
    from sweeper_rl.policies import make_policy

    return make_policy(name, env=env, seed=seed, model_path=model_path)


def _make_env(factory: Callable[..., Any], map_path: Path, seed: int,
              render_mode: Optional[str] = None) -> Any:
    """调用环境工厂；兼容不接受 render_mode 的工厂。"""
    try:
        return factory(map_path, seed, render_mode=render_mode)
    except TypeError:
        return factory(map_path, seed)


def _close(env: Any) -> None:
    """安静地关闭环境。"""
    closer = getattr(env, "close", None)
    if callable(closer):
        try:
            closer()
        except Exception:
            pass


# --------------------------------------------------------------------------
# 单回合
# --------------------------------------------------------------------------
def _split_reset(result: Any) -> Tuple[Any, Dict[str, Any]]:
    """兼容 reset 返回 (obs, info) 或旧式 obs。"""
    if isinstance(result, tuple) and len(result) == 2:
        obs, info = result
        return obs, info if isinstance(info, dict) else {}
    return result, {}


def _pick(
    info: Mapping[str, Any], state: Any, key: str, state_attr: Optional[str] = None,
    default: Any = None,
) -> Any:
    """先查 info，再查 env.state 属性，最后用默认值。"""
    if key in info and info[key] is not None:
        return info[key]
    if state is not None:
        value = getattr(state, state_attr or key, None)
        if value is not None:
            return value
    return default


def run_episode(
    env: Any,
    policy: Any,
    *,
    seed: Optional[int] = None,
    policy_name: Optional[str] = None,
    map_name: Optional[str] = None,
    max_steps: Optional[int] = None,
    on_frame: Optional[Callable[[Any], None]] = None,
    frame_stride: int = 1,
) -> EpisodeResult:
    """跑满一个回合并抽取契约字段；on_frame 用于录制回放帧。"""
    if seed is not None:
        obs, info = _split_reset(env.reset(seed=seed))
    else:
        obs, info = _split_reset(env.reset())

    resetter = getattr(policy, "reset", None)
    if callable(resetter):
        resetter()

    stride = max(1, int(frame_stride))
    if on_frame is not None:
        on_frame(env)

    total_return = 0.0
    steps = 0
    terminated = False
    truncated = False
    limit = int(max_steps) if max_steps else None

    while True:
        action = int(policy.act(obs, info))
        obs, reward, terminated, truncated, info = env.step(action)
        if not isinstance(info, dict):
            info = {}
        total_return += float(reward)
        steps += 1
        if on_frame is not None and steps % stride == 0:
            on_frame(env)
        if terminated or truncated:
            break
        if limit is not None and steps >= limit:
            break

    if on_frame is not None:
        on_frame(env)

    return _build_result(
        env, info, seed=seed, policy_name=policy_name, map_name=map_name,
        total_return=total_return, steps=steps,
        terminated=bool(terminated), truncated=bool(truncated),
        policy=policy,
    )


def _build_result(
    env: Any,
    info: Mapping[str, Any],
    *,
    seed: Optional[int],
    policy_name: Optional[str],
    map_name: Optional[str],
    total_return: float,
    steps: int,
    terminated: bool,
    truncated: bool,
    policy: Any,
) -> EpisodeResult:
    """把 info / env.state 归一化成 EpisodeResult（对字段缺失尽量兜底）。"""
    state = getattr(env, "state", None)
    cleaned_ratio = metrics._as_float(
        _pick(info, state, "cleaned_ratio", default=0.0)
    )
    collisions = metrics._as_int(_pick(info, state, "collisions", default=0))
    battery_left = metrics._as_float(_pick(info, state, "battery", default=0.0))
    returned = metrics._as_bool(
        _pick(info, state, "returned", state_attr="returned_to_charger", default=False)
    )
    reason = str(_pick(info, state, "terminated_reason", default="") or "")

    success_raw = info.get("success", None)
    if success_raw is None:
        success = bool(cleaned_ratio >= 0.999999)
    else:
        success = metrics._as_bool(success_raw)

    if not reason:
        if terminated:
            if success:
                reason = "all_cleaned"
            elif battery_left <= 1e-9:
                reason = "battery_depleted"
            elif returned:
                reason = "returned"
            else:
                reason = "terminated"
        elif truncated:
            reason = "max_steps"
        else:
            reason = "step_limit"

    reported_steps = _pick(info, state, "steps", default=None)
    if reported_steps is not None:
        try:
            steps = max(int(steps), int(reported_steps))
        except (TypeError, ValueError):
            pass

    resolved_policy = policy_name or str(getattr(policy, "name", "unknown"))
    resolved_map = map_name or str(getattr(state, "map_name", "") or "unknown")
    return EpisodeResult(
        policy=str(resolved_policy),
        map=str(resolved_map),
        seed=int(seed) if seed is not None else 0,
        episode_return=float(total_return),
        cleaned_ratio=float(cleaned_ratio),
        collisions=int(collisions),
        steps=int(steps),
        success=bool(success),
        returned=bool(returned),
        battery_left=float(battery_left),
        terminated_reason=reason,
        extra={"terminated": terminated, "truncated": truncated},
    )


# --------------------------------------------------------------------------
# 录像
# --------------------------------------------------------------------------
def record_policy(
    policy_name: str,
    env_factory: Callable[..., Any],
    policy_factory: Callable[..., Any],
    map_path: Path,
    display_name: str,
    seed: int,
    gif_path: Path,
    *,
    model_path: Optional[str] = None,
    max_steps: Optional[int] = None,
    fps: int = 10,
    max_frames: int = 240,
) -> Dict[str, Any]:
    """为某个策略录一个完整回合的 GIF，返回录制信息。"""
    env = _make_env(env_factory, map_path, seed, render_mode="rgb_array")
    frames: List[Any] = []
    row: Optional[EpisodeResult] = None
    try:
        policy = policy_factory(
            policy_name, env=env, seed=seed, model_path=model_path
        )

        def sink(current_env: Any) -> None:
            frame = frame_from_env(current_env)
            if frame is not None:
                frames.append(frame)

        row = run_episode(
            env,
            policy,
            seed=seed,
            policy_name=policy_name,
            map_name=display_name,
            max_steps=max_steps,
            on_frame=sink,
        )
    finally:
        _close(env)

    gif = frames_to_gif(frames, gif_path, fps=fps, max_frames=max_frames)
    return {
        "policy": policy_name,
        "map": display_name,
        "seed": int(seed),
        "gif": str(gif) if gif else None,
        "frames": len(frames),
        "steps": int(row.steps) if row is not None else 0,
        "success": bool(row.success) if row is not None else False,
    }


# --------------------------------------------------------------------------
# 确定性校验
# --------------------------------------------------------------------------
def _now() -> str:
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S%z")


def check_determinism(
    row: EpisodeResult,
    map_path: Path,
    env_factory: Callable[..., Any],
    policy_factory: Callable[..., Any],
    *,
    model_path: Optional[str] = None,
    max_steps: Optional[int] = None,
) -> Dict[str, Any]:
    """对同一（策略, 地图, 种子）连跑两次，比较契约字段是否完全一致。"""
    runs: List[EpisodeResult] = []
    for _ in range(2):
        env = _make_env(env_factory, map_path, row.seed)
        try:
            policy = policy_factory(
                row.policy, env=env, seed=row.seed, model_path=model_path
            )
            runs.append(
                run_episode(
                    env,
                    policy,
                    seed=row.seed,
                    policy_name=row.policy,
                    map_name=row.map,
                    max_steps=max_steps,
                )
            )
        finally:
            _close(env)
    first, second = runs[0].to_row(), runs[1].to_row()
    identical = first == second
    payload: Dict[str, Any] = {
        "policy": row.policy,
        "map": row.map,
        "seed": row.seed,
        "identical": bool(identical),
        "matches_first_run": bool(first == row.to_row()),
        "row": first if identical else None,
        "row_a": first,
        "row_b": second,
        "checked_at": _now(),
    }
    return payload


# --------------------------------------------------------------------------
# 评测主流程
# --------------------------------------------------------------------------
def run_matrix(
    map_paths: Sequence[Path],
    policies: Sequence[str],
    seeds: Sequence[int],
    *,
    out_dir: Path | str = DEFAULT_OUT,
    env_factory: Optional[Callable[..., Any]] = None,
    policy_factory: Optional[Callable[..., Any]] = None,
    model_paths: Optional[Mapping[str, str]] = None,
    record: bool = False,
    record_fps: int = 10,
    record_max_frames: int = 240,
    check_determinism_flag: bool = False,
    max_steps: Optional[int] = None,
    command: Optional[str] = None,
    log: Callable[[str], None] = print,
) -> Dict[str, Any]:
    """跑完整的（策略 x 地图 x 种子）评测矩阵并写出产物。"""
    out = Path(out_dir)
    if not out.is_absolute():
        out = REPO_ROOT / out
    out.mkdir(parents=True, exist_ok=True)

    env_factory = env_factory or default_env_factory
    policy_factory = policy_factory or default_policy_factory

    maps: List[Tuple[Path, str]] = [(Path(p), map_name(Path(p))) for p in map_paths]
    if not maps:
        raise ValueError("地图列表为空")
    if not policies:
        raise ValueError("策略列表为空")
    if not seeds:
        raise ValueError("种子列表为空")

    models = dict(model_paths or {})
    rows: List[EpisodeResult] = []
    skipped: Dict[str, str] = {}
    total = len(maps) * len(policies) * len(seeds)
    done = 0

    for name in policies:
        failure: Optional[BaseException] = None
        for path, display_name in maps:
            if failure is not None:
                break
            for seed in seeds:
                if failure is not None:
                    break
                done += 1
                env = None
                try:
                    env = _make_env(env_factory, path, seed)
                    policy = policy_factory(
                        name, env=env, seed=seed, model_path=models.get(name)
                    )
                    row = run_episode(
                        env,
                        policy,
                        seed=seed,
                        policy_name=name,
                        map_name=display_name,
                        max_steps=max_steps,
                    )
                except BaseException as exc:  # noqa: BLE001 - 单策略失败不影响其他策略
                    failure = exc
                    break
                finally:
                    if env is not None:
                        _close(env)
                rows.append(row)
                log(
                    "[%d/%d] %-6s %-14s seed=%-3d return=%9.2f steps=%-4d "
                    "clean=%5.1f%% success=%s"
                    % (
                        done,
                        total,
                        row.policy,
                        row.map,
                        row.seed,
                        row.episode_return,
                        row.steps,
                        row.cleaned_ratio * 100.0,
                        "Y" if row.success else "N",
                    )
                )
        if failure is not None:
            reason = "%s: %s" % (type(failure).__name__, failure)
            skipped[name] = reason
            log("[跳过] 策略 %s 无法评测：%s" % (name, reason))

    if not rows:
        raise RuntimeError("没有任何回合成功完成，请检查环境/策略是否可用")

    det: Optional[Dict[str, Any]] = None
    if check_determinism_flag:
        path_by_name = {display: path for path, display in maps}
        probe = rows[0]
        det = check_determinism(
            probe,
            path_by_name.get(probe.map, maps[0][0]),
            env_factory,
            policy_factory,
            model_path=models.get(probe.policy),
            max_steps=max_steps,
        )
        log(
            "[确定性] %s / %s / seed=%d -> %s"
            % (
                probe.policy,
                probe.map,
                probe.seed,
                "一致" if det.get("identical") else "不一致",
            )
        )

    gifs: List[Dict[str, Any]] = []
    if record:
        prepare_headless()
        replay_dir = out / "replays"
        first_path, first_name = maps[0]
        for name in policies:
            if name in skipped:
                continue
            seed = seeds[0]
            target = replay_dir / ("%s_%s_seed%d.gif" % (name, first_name, seed))
            try:
                info = record_policy(
                    name,
                    env_factory,
                    policy_factory,
                    first_path,
                    first_name,
                    seed,
                    target,
                    model_path=models.get(name),
                    max_steps=max_steps,
                    fps=record_fps,
                    max_frames=record_max_frames,
                )
                gifs.append(info)
                log(
                    "[录像] %s -> %s（%d 帧，%d 步）"
                    % (name, info.get("gif"), info.get("frames", 0), info.get("steps", 0))
                )
            except Exception as exc:  # noqa: BLE001 - 录像失败不阻断评测
                log("[警告] 策略 %s 录像失败：%s: %s" % (name, type(exc).__name__, exc))

    meta: Dict[str, Any] = {
        "generated_at": _now(),
        "maps": [display for _, display in maps],
        "policies": list(policies),
        "seeds": [int(s) for s in seeds],
        "episodes": len(rows),
        "skipped_policies": skipped,
        "command": command,
        "repo_root": str(REPO_ROOT),
        "record": bool(record),
    }

    csv_path = metrics.write_csv(rows, out / "results.csv")
    markdown = metrics.build_markdown_summary(rows, meta=meta, determinism=det)
    md_path = out / "summary.md"
    md_path.write_text(markdown, encoding="utf-8")
    json_path = metrics.write_json(rows, out / "summary.json", meta=meta, determinism=det)

    summary = {
        "rows": rows,
        "csv": str(csv_path),
        "markdown": str(md_path),
        "json": str(json_path),
        "out_dir": str(out),
        "skipped": dict(skipped),
        "determinism": det,
        "gifs": gifs,
        "meta": meta,
    }
    log("")
    log("评测完成：%d 回合（策略 %d x 地图 %d x 种子 %d）"
        % (len(rows), len(policies), len(maps), len(seeds)))
    log("  results.csv  -> %s" % csv_path)
    log("  summary.md   -> %s" % md_path)
    log("  summary.json -> %s" % json_path)
    if skipped:
        log("  跳过策略：%s" % ", ".join(sorted(skipped)))
    if det is not None:
        log("  确定性校验：%s" % ("通过" if det.get("identical") else "未通过"))
    return summary


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m sweeper_rl.eval.evaluate",
        description="扫地机器人自动评测：多地图 x 多策略 x 多随机种子",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--maps", default=DEFAULT_MAPS,
                        help="地图目录、文件或通配符（逗号分隔）")
    parser.add_argument("--policies", default=DEFAULT_POLICIES,
                        help="逗号分隔的策略：random,rule,dqn,ppo")
    parser.add_argument("--episodes", type=int, default=None,
                        help="每个（策略 x 地图）的回合数；未给 --seeds 时等价于种子 0..N-1")
    parser.add_argument("--seeds", default=None,
                        help="种子列表，如 0-19 或 0,3,7；优先于 --episodes 的推导")
    parser.add_argument("--out", default=DEFAULT_OUT, help="输出目录")
    parser.add_argument("--record", action="store_true",
                        help="为每个策略录 1 回合 GIF 到 <out>/replays")
    parser.add_argument("--record-fps", type=int, default=10, help="GIF 帧率")
    parser.add_argument("--record-max-frames", type=int, default=240,
                        help="GIF 最大帧数（超出时等间隔抽样）")
    parser.add_argument("--check-determinism", action="store_true",
                        dest="check_determinism",
                        help="对首个回合连跑两次，校验同种子结果一致")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="安全步数上限（默认交给环境自身 max_steps）")
    parser.add_argument("--model-dir", default="runs",
                        help="RL 模型目录，默认找 <dir>/<algo>/model.zip")
    parser.add_argument("--model", default=None,
                        help="显式模型路径，如 dqn=runs/dqn/model.zip")
    parser.add_argument("--quiet", action="store_true", help="不打印逐回合进度")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI 入口，返回进程退出码。"""
    args = build_parser().parse_args(argv)
    log: Callable[[str], None] = (lambda message: None) if args.quiet else (
        lambda message: print(message, flush=True)
    )

    try:
        map_paths = resolve_maps(args.maps)
        policies = parse_policies(args.policies)
        seeds = effective_seeds(args.seeds, args.episodes)
    except (ValueError, FileNotFoundError) as exc:
        print("[错误] %s" % exc, file=sys.stderr)
        return 2

    if args.record:
        prepare_headless()

    model_paths = resolve_model_paths(policies, args.model_dir, args.model)
    command = " ".join([Path(sys.argv[0]).name] + list(sys.argv[1:]))

    log(
        "评测配置：地图 %d 张 [%s]，策略 [%s]，种子 %s，输出 %s"
        % (
            len(map_paths),
            ", ".join(path.stem for path in map_paths),
            ", ".join(policies),
            ",".join(str(seed) for seed in seeds),
            args.out,
        )
    )
    if model_paths:
        log("RL 模型：" + ", ".join("%s=%s" % item for item in sorted(model_paths.items())))

    try:
        summary = run_matrix(
            map_paths,
            policies,
            seeds,
            out_dir=args.out,
            model_paths=model_paths,
            record=bool(args.record),
            record_fps=int(args.record_fps),
            record_max_frames=int(args.record_max_frames),
            check_determinism_flag=bool(args.check_determinism),
            max_steps=args.max_steps,
            command=command,
            log=log,
        )
    except KeyboardInterrupt:
        print("[中断] 用户取消评测", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001 - CLI 顶层兜底
        print("[错误] 评测失败：%s: %s" % (type(exc).__name__, exc), file=sys.stderr)
        return 1

    if summary.get("gifs"):
        for item in summary["gifs"]:
            if item.get("gif"):
                log("  回放：%s" % item["gif"])
    det = summary.get("determinism")
    if det is not None and not det.get("identical"):
        return 3
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
