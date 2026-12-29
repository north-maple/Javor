"""验收：用 make_policy('dqn', model_path=...) 加载冒烟模型并跑完 1 回合。"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from sweeper_rl.env import SweeperEnv            # noqa: E402
from sweeper_rl.policies import make_policy      # noqa: E402

MAP = REPO / "data" / "maps" / "practice_01.json"
MODEL = REPO / "runs" / "dqn_smoke" / "final_model.zip"


def run_episode(policy, env, seed):
    obs, info = env.reset(seed=seed)
    policy.reset()
    policy.attach_env(env)
    total = 0.0
    steps = 0
    while True:
        action = int(policy.act(obs, info))
        obs, reward, terminated, truncated, info = env.step(action)
        total += float(reward)
        steps += 1
        if terminated or truncated:
            break
    return total, steps, info


def main() -> int:
    assert MODEL.is_file(), MODEL
    env = SweeperEnv(json_path=str(MAP), seed=7)
    policy = make_policy("dqn", env=env, seed=7, model_path=str(MODEL))
    total, steps, info = run_episode(policy, env, 7)
    print("[ok] make_policy('dqn', model_path=...) 跑完 1 回合: return=%.2f steps=%d "
          "cleaned=%.1f%% collisions=%d reason=%s"
          % (total, steps, 100.0 * float(info.get("cleaned_ratio", 0.0)),
             int(info.get("collisions", 0)), info.get("terminated_reason", "")))
    env.close()

    # 环境变量方式解析模型路径
    os.environ["SWEEPER_DQN_MODEL"] = str(MODEL)
    env2 = SweeperEnv(json_path=str(MAP), seed=11)
    policy2 = make_policy("dqn", env=env2, seed=11)
    total2, steps2, info2 = run_episode(policy2, env2, 11)
    print("[ok] SWEEPER_DQN_MODEL 环境变量解析: return=%.2f steps=%d cleaned=%.1f%%"
          % (total2, steps2, 100.0 * float(info2.get("cleaned_ratio", 0.0))))
    env2.close()
    print("[done] RLPolicy 加载与回放验收通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
