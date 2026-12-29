"""手动模式与策略演示入口。

用法::

    # 手动模式（窗口）
    python -m sweeper_rl.ui.play --map data/maps/practice_01.json

    # 规则策略演示
    python -m sweeper_rl.ui.play --map data/maps/practice_01.json --policy rule --fps 10

    # 无窗口跑 50 步并录制 GIF
    python -m sweeper_rl.ui.play --map data/maps/practice_01.json --policy random \
        --headless --steps 50 --record runs/viz/replay.gif

    # 手动模式动作脚本（无键盘时复现手动操作）
    python -m sweeper_rl.ui.play --map data/maps/practice_01.json --policy manual \
        --headless --steps 40 --demo-script "0,0,3,3,4,1,1,4" --record runs/viz/manual.gif \
        --screenshot runs/viz/manual.png

键盘（窗口模式）::

    方向键 / WASD   移动（按住可连续移动）
    空格 / E        清扫当前格
    T               切换策略（manual -> random -> rule -> dqn -> ppo）
    R               重置本局（保持当前策略）；Shift+R 换一个种子
    P               显示 / 隐藏右侧信息面板
    ESC / 关闭窗口   退出（自动保存 --record 指定的 GIF）
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

POLICY_ORDER: Tuple[str, ...] = ("manual", "random", "rule", "dqn", "ppo")

# 动作编号见 sweeper_rl.config：0=up 1=down 2=left 3=right 4=clean
ACTION_KEEP = -1


# ---------------------------------------------------------------------------
# 命令行 / 环境构造
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m sweeper_rl.ui.play",
        description="扫地机器人强化学习平台：手动控制 / 策略演示 / headless 回放录制",
    )
    parser.add_argument("--map", default="data/maps/practice_01.json", help="地图 JSON 路径")
    parser.add_argument("--policy", default="manual", choices=POLICY_ORDER, help="初始策略（默认 manual）")
    parser.add_argument("--seed", type=int, default=0, help="随机种子（默认 0）")
    parser.add_argument("--fps", type=int, default=8, help="演示帧率（默认 8）")
    parser.add_argument("--record", default=None, help="保存 GIF 回放，如 runs/viz/replay.gif")
    parser.add_argument("--record-every", type=int, default=1, help="每多少步录一帧（默认 1）")
    parser.add_argument("--record-frames", type=int, default=400, help="GIF 最大帧数（默认 400）")
    parser.add_argument("--record-width", type=int, default=640, help="GIF 最大宽度（默认 640）")
    parser.add_argument("--headless", action="store_true", help="无窗口运行，需要配合 --steps")
    parser.add_argument("--steps", type=int, default=200, help="headless 最多执行步数（默认 200）")
    parser.add_argument("--max-steps", type=int, default=None, help="覆盖环境 max_steps")
    parser.add_argument("--model", default=None, help="dqn / ppo 策略模型路径")
    parser.add_argument("--cell-size", type=int, default=None, help="窗口初始单格像素")
    parser.add_argument("--screenshot", default=None, help="保存最后一帧 PNG")
    parser.add_argument(
        "--demo-script", default=None,
        help="手动模式动作脚本（逗号分隔的动作编号 0-4），用于无键盘复现手动操作",
    )
    return parser


def _set_headless_env() -> None:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")


def _load_env_class():
    try:
        from sweeper_rl.env import SweeperEnv
    except Exception as exc:  # 环境核心尚未就绪时给出可读提示
        raise SystemExit(
            "[错误] 无法导入 sweeper_rl.env.SweeperEnv：%r\n"
            "环境核心（env-core / T1）可能尚未就绪。" % (exc,)
        )
    return SweeperEnv


def create_env(args: argparse.Namespace):
    """按命令行参数创建环境（接口以 CONTRACT.md 第 6 节为准）。"""
    SweeperEnv = _load_env_class()
    from sweeper_rl.config import EnvConfig

    kwargs: Dict[str, Any] = {"json_path": args.map, "seed": args.seed}
    if args.max_steps:
        kwargs["config"] = EnvConfig(max_steps=int(args.max_steps))
    try:
        return SweeperEnv(**kwargs)
    except TypeError as exc:
        raise SystemExit("[错误] SweeperEnv 构造参数不匹配：%s" % (exc,))
    except FileNotFoundError as exc:
        raise SystemExit("[错误] 地图文件不存在：%s" % (exc,))


def _state_of(env: Any):
    state = getattr(env, "state", None)
    if state is None:
        raise SystemExit("[错误] 环境缺少 state 属性（EnvState），无法渲染")
    return state


def _map_name(env: Any, args: argparse.Namespace) -> str:
    name = getattr(env, "map_name", None)
    if name:
        return str(name)
    try:
        with open(args.map, "r", encoding="utf-8") as fh:
            return str(json.load(fh).get("name") or os.path.basename(args.map))
    except Exception:
        return os.path.basename(str(args.map))


def _safe_action(action: Any, n_actions: int = 5) -> int:
    try:
        value = int(action)
    except (TypeError, ValueError):
        return 0
    if value < 0 or value >= n_actions:
        return 0
    return value


def _make_policy(name: str, env: Any, seed: int, model_path: Optional[str]):
    """创建策略；manual 返回 None。"""
    if name == "manual":
        return None
    from sweeper_rl.policies import make_policy
    return make_policy(name, env=env, seed=seed, model_path=model_path)


def _summary(state: Any, env: Any, policy_name: str, seed: int,
             steps: int, map_name: Optional[str] = None) -> Dict[str, Any]:
    """整理一局统计，字段与 CONTRACT.md 第 10 节评测输出保持一致。"""
    return {
        "map": map_name or _map_name(env, argparse.Namespace(map=getattr(env, "json_path", ""))),
        "policy": policy_name,
        "seed": int(seed),
        "steps": int(steps),
        "episode_return": round(float(state.cumulative_reward), 4),
        "cleaned": int(state.cleaned),
        "total_dust": int(state.total_dust),
        "cleaned_ratio": round(float(state.cleaned_ratio), 4),
        "collisions": int(state.collisions),
        "battery_left": round(float(state.battery), 2),
        "dust_left": int(state.dust_left),
        "need_return": bool(state.need_return),
        "returned": bool(state.returned_to_charger),
        "done": bool(state.done),
        "success": bool(state.done and state.dust_left == 0),
    }


def _print_summary(prefix: str, state: Any, env: Any, policy_name: str,
                   seed: int, steps: int,
                   map_name: Optional[str] = None) -> Dict[str, Any]:
    summary = _summary(state, env, policy_name, seed, steps, map_name=map_name)
    print(
        "%s map=%s policy=%s seed=%d steps=%d return=%+.2f cleaned=%.1f%% "
        "collisions=%d battery=%.1f dust_left=%d success=%s"
        % (
            prefix, summary["map"], summary["policy"], summary["seed"], summary["steps"],
            summary["episode_return"], summary["cleaned_ratio"] * 100.0,
            summary["collisions"], summary["battery_left"], summary["dust_left"],
            summary["success"],
        )
    )
    print(json.dumps(summary, ensure_ascii=False))
    return summary


def _parse_demo_script(text: Optional[str]) -> List[int]:
    if not text:
        return []
    actions: List[int] = []
    for chunk in str(text).replace(";", ",").split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        try:
            value = int(chunk)
        except ValueError:
            raise SystemExit("[错误] --demo-script 只能包含动作编号 0-4：%r" % (chunk,))
        if value < 0 or value > 4:
            raise SystemExit("[错误] --demo-script 动作编号必须在 0-4 之间：%d" % value)
        actions.append(value)
    if not actions:
        raise SystemExit("[错误] --demo-script 为空")
    return actions


# ---------------------------------------------------------------------------
# headless 模式
# ---------------------------------------------------------------------------
def run_headless(env: Any, args: argparse.Namespace, obs: Any, info: Dict[str, Any]) -> int:
    from sweeper_rl.render import GIFRecorder, Renderer

    policy_name = args.policy
    policy = None
    script = _parse_demo_script(args.demo_script) if args.demo_script else []
    if policy_name == "manual":
        if script:
            print("[提示] manual + --demo-script：按脚本执行手动动作。")
        else:
            print("[提示] headless 模式没有键盘输入，manual 自动改用 random 策略驱动。")
            policy_name = "random"
    if policy_name != "manual":
        try:
            policy = _make_policy(policy_name, env, args.seed, args.model)
            policy.reset()
        except Exception as exc:
            print("[错误] 无法创建策略 %r：%s" % (policy_name, exc), file=sys.stderr)
            return 2

    map_name = _map_name(env, args)
    renderer = Renderer(headless=True, cell_size=args.cell_size or 42)
    recorder = None
    if args.record:
        recorder = GIFRecorder(
            args.record, fps=args.fps, max_frames=args.record_frames,
            max_width=args.record_width,
        )
    t = renderer.t
    extra = {t("地图", "Map"): map_name, t("种子", "Seed"): str(args.seed), t("回合", "Episode"): "1"}
    if recorder is not None:
        recorder.add(renderer.snapshot(_state_of(env), extra=extra, policy_label=policy_name))

    steps_done = 0
    terminated = truncated = False
    record_every = max(1, int(args.record_every))
    total = max(1, int(args.steps))
    for step in range(1, total + 1):
        if policy_name == "manual":
            action = script[(step - 1) % len(script)]
        else:
            try:
                action = _safe_action(policy.act(obs, info))
            except Exception as exc:
                print("[错误] 策略 %r 执行失败：%s" % (policy_name, exc), file=sys.stderr)
                return 2
        obs, reward, terminated, truncated, info = env.step(action)
        steps_done = step
        state = _state_of(env)
        if recorder is not None and step % record_every == 0:
            recorder.add(renderer.snapshot(state, extra=extra, policy_label=policy_name))
        if terminated or truncated:
            break

    state = _state_of(env)
    summary = _print_summary("[headless]", state, env, policy_name, args.seed, steps_done,
                             map_name=map_name)
    reason = info.get("terminated_reason", "") if isinstance(info, dict) else ""
    print("  terminated=%s truncated=%s reason=%r" % (terminated, truncated, reason))
    if recorder is not None:
        path = recorder.save()
        if path:
            print("[GIF] 已保存 %s（%d 帧，丢弃 %d 帧）" % (path, len(recorder), recorder.dropped))
        else:
            print("[GIF] 没有可保存的帧")
    if args.screenshot:
        renderer.save_png(state, args.screenshot, extra=extra, policy_label=policy_name)
        print("[PNG] 已保存 %s" % (args.screenshot,))
    renderer.close()
    return 0


# ---------------------------------------------------------------------------
# 窗口模式
# ---------------------------------------------------------------------------
class DemoApp:
    """交互式演示：手动控制 + 策略自动运行 + GIF 录制。"""

    def __init__(self, env: Any, args: argparse.Namespace, obs: Any, info: Dict[str, Any]) -> None:
        import pygame
        from sweeper_rl.config import ACTION_CLEAN, CELL_SIZE
        from sweeper_rl.render import GIFRecorder, Renderer

        self.pygame = pygame
        self.env = env
        self.args = args
        self.obs = obs
        self.info = info
        self.seed = int(args.seed)
        self.episode = 1
        self.policy_name = args.policy
        self.policies: Dict[str, Any] = {}
        self.errors: Dict[str, str] = {}
        self.running = True
        self.toast = ""
        self.toast_until = 0.0
        self.last_action: Optional[int] = None
        self.done_since: Optional[float] = None
        self._last_record_key: Any = None
        self._n_actions = 5

        # 标题交给 Renderer 依据字体可用性选择中文/英文，避免无中文字体时出现方块
        self.renderer = Renderer(headless=False, cell_size=args.cell_size or CELL_SIZE)
        self.renderer.resize(self.renderer.preferred_size(_state_of(env)))
        self.clock = pygame.time.Clock()
        self.recorder = None
        if args.record:
            self.recorder = GIFRecorder(
                args.record, fps=args.fps, max_frames=args.record_frames,
                max_width=args.record_width,
            )
        # 手动模式按键
        self.move_keys: Dict[int, int] = {
            pygame.K_UP: 0, pygame.K_w: 0,
            pygame.K_DOWN: 1, pygame.K_s: 1,
            pygame.K_LEFT: 2, pygame.K_a: 2,
            pygame.K_RIGHT: 3, pygame.K_d: 3,
        }
        self.clean_keys = {pygame.K_SPACE, pygame.K_e}
        self._action_clean = ACTION_CLEAN
        self.repeat_ms = max(70, int(1000 / max(1, args.fps)))
        self.next_manual_ms = 0
        # 初始策略不可用时回退到 manual
        if self.policy_name != "manual" and self.get_policy(self.policy_name) is None:
            self.policy_name = "manual"

    # -------------------------------------------------------- 工具
    def state(self) -> Any:
        return _state_of(self.env)

    def show_toast(self, text: str, seconds: float = 2.5) -> None:
        self.toast = str(text)
        self.toast_until = time.time() + seconds
        print("[提示] %s" % (text,))

    def get_policy(self, name: str):
        if name == "manual":
            return None
        if name in self.policies:
            return self.policies[name]
        if name in self.errors:
            return None
        try:
            policy = _make_policy(name, self.env, self.seed, self.args.model)
            policy.reset()
            self.policies[name] = policy
            return policy
        except Exception as exc:
            self.errors[name] = str(exc)
            self.show_toast("策略 %s 不可用：%s" % (name, exc))
            return None

    # -------------------------------------------------------- 回合控制
    def reset_episode(self, seed: Optional[int] = None) -> None:
        self.seed = int(self.seed if seed is None else seed)
        self.obs, self.info = self.env.reset(seed=self.seed)
        self.episode += 1
        self.renderer.reset()
        for policy in self.policies.values():
            try:
                policy.reset()
            except Exception:
                pass
        self.done_since = None
        self.last_action = None
        self._last_record_key = None
        print("[回合] reset seed=%d episode=%d" % (self.seed, self.episode))

    def step(self, action: int) -> None:
        state = self.state()
        if state.done:
            return
        self.obs, reward, terminated, truncated, self.info = self.env.step(int(action))
        self.last_action = int(action)
        if terminated or truncated:
            self.done_since = time.time()

    def cycle_policy(self) -> None:
        order = list(POLICY_ORDER)
        start = order.index(self.policy_name)
        for offset in range(1, len(order) + 1):
            name = order[(start + offset) % len(order)]
            if name == "manual":
                self.policy_name = "manual"
                self.done_since = None
                self.show_toast("切换策略：manual")
                return
            policy = self.get_policy(name)
            if policy is not None:
                self.policy_name = name
                policy.reset()
                self.done_since = None
                self.show_toast("切换策略：%s" % name)
                return
        self.policy_name = "manual"
        self.show_toast("没有可用策略，回到 manual")

    # -------------------------------------------------------- 手动操作
    def manual_action(self, action: int) -> None:
        if self.state().done:
            return
        self.step(action)
        self.next_manual_ms = self.pygame.time.get_ticks() + self.repeat_ms

    def handle_keydown(self, event: Any) -> None:
        pygame = self.pygame
        key = event.key
        if key == pygame.K_ESCAPE:
            self.running = False
            return
        if key == pygame.K_t:
            self.cycle_policy()
            return
        if key == pygame.K_r:
            new_seed = self.seed + 1 if (event.mod & pygame.KMOD_SHIFT) else self.seed
            self.reset_episode(seed=new_seed)
            self.show_toast("已重置（seed=%d）" % self.seed)
            return
        if key == pygame.K_p:
            self.renderer.toggle_panel()
            self.show_toast("信息面板：%s" % ("开" if self.renderer.show_panel else "关"))
            return
        if self.policy_name != "manual" or self.state().done:
            return
        if key in self.move_keys:
            self.manual_action(self.move_keys[key])
        elif key in self.clean_keys:
            self.manual_action(self._action_clean)

    def manual_repeat(self) -> None:
        if self.policy_name != "manual" or self.state().done:
            return
        pygame = self.pygame
        now = pygame.time.get_ticks()
        if now < self.next_manual_ms:
            return
        keys = pygame.key.get_pressed()
        for key, action in self.move_keys.items():
            if keys[key]:
                self.manual_action(action)
                return
        for key in self.clean_keys:
            if keys[key]:
                self.manual_action(self._action_clean)
                return

    # -------------------------------------------------------- 策略自动运行
    def policy_step(self) -> None:
        state = self.state()
        if state.done:
            if self.done_since is not None and time.time() - self.done_since > 1.2:
                self.reset_episode(seed=self.seed + 1)
            return
        policy = self.get_policy(self.policy_name)
        if policy is None:
            self.policy_name = "manual"
            return
        try:
            action = _safe_action(policy.act(self.obs, self.info), self._n_actions)
        except Exception as exc:
            self.show_toast("策略 %s 出错，切回 manual：%s" % (self.policy_name, exc))
            self.policy_name = "manual"
            return
        self.step(action)

    # -------------------------------------------------------- 渲染 / 录制
    def extra_info(self) -> Dict[str, Any]:
        t = self.renderer.t
        extra: Dict[str, Any] = {
            t("地图", "Map"): _map_name(self.env, self.args),
            t("种子", "Seed"): str(self.seed),
            t("回合", "Episode"): str(self.episode),
            t("帧率", "FPS"): "%d FPS" % int(round(self.clock.get_fps())),
        }
        if self.recorder is not None:
            extra[t("录制", "Recording")] = t("%d 帧", "%d frames") % len(self.recorder)
        if self.toast and time.time() < self.toast_until:
            extra["__toast__"] = self.toast
        return extra

    def render_frame(self) -> None:
        state = self.state()
        surface = self.renderer.draw(
            state, extra=self.extra_info(), policy_label=self.policy_name
        )
        if self.recorder is not None:
            key = (state.steps, self.last_action, state.done, self.episode)
            if key != self._last_record_key:
                self.recorder.add(self.renderer.to_array(surface))
                self._last_record_key = key

    # -------------------------------------------------------- 主循环
    def run(self) -> int:
        pygame = self.pygame
        self.render_frame()
        while self.running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                elif event.type == pygame.VIDEORESIZE:
                    self.renderer.resize((event.w, event.h))
                elif event.type == pygame.KEYDOWN:
                    self.handle_keydown(event)
            if not self.running:
                break
            if self.policy_name == "manual":
                self.manual_repeat()
            else:
                self.policy_step()
            self.render_frame()
            self.clock.tick(max(1, int(self.args.fps)))
        return self.finish()

    def finish(self) -> int:
        state = self.state()
        _print_summary("[demo]", state, self.env, self.policy_name, self.seed, state.steps,
                       map_name=_map_name(self.env, self.args))
        if self.recorder is not None:
            path = self.recorder.save()
            if path:
                print("[GIF] 已保存 %s（%d 帧）" % (path, len(self.recorder)))
            else:
                print("[GIF] 没有可保存的帧")
        if self.args.screenshot:
            self.renderer.save_png(
                state, self.args.screenshot, extra=self.extra_info(),
                policy_label=self.policy_name,
            )
            print("[PNG] 已保存 %s" % (self.args.screenshot,))
        self.renderer.close()
        return 0


def run_window(env: Any, args: argparse.Namespace, obs: Any, info: Dict[str, Any]) -> int:
    try:
        app = DemoApp(env, args, obs, info)
    except Exception as exc:
        print(
            "[错误] 无法创建 pygame 窗口：%s\n"
            "如果当前环境没有桌面显示，请改用 --headless --steps N。" % (exc,),
            file=sys.stderr,
        )
        return 3
    try:
        return app.run()
    except Exception as exc:  # 窗口/显示创建失败时给出可执行建议，而不是堆栈
        import pygame
        if isinstance(exc, pygame.error):
            print(
                "[错误] pygame 窗口运行失败：%s\n"
                "如果当前环境没有桌面显示，请改用 --headless --steps N。" % (exc,),
                file=sys.stderr,
            )
            return 3
        raise
    finally:
        try:
            app.renderer.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.headless:
        _set_headless_env()
    env = create_env(args)
    try:
        obs, info = env.reset(seed=args.seed)
        if args.headless:
            return run_headless(env, args, obs, info)
        return run_window(env, args, obs, info)
    finally:
        try:
            env.close()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
