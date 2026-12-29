"""随机/规则策略在真实环境上的回放检查（各 2 回合）。"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from sweeper_rl.env import SweeperEnv            # noqa: E402
from sweeper_rl.policies import make_policy      # noqa: E402

MAP = REPO / "data" / "maps" / "practice_01.json"


def run(name, seed):
    env = SweeperEnv(json_path=str(MAP), seed=seed)
    policy = make_policy(name, env=env, seed=seed)
    for episode in range(2):
        obs, info = env.reset(seed=seed + episode)
        policy.reset()
        total = 0.0
        while True:
            obs, reward, terminated, truncated, info = env.step(int(policy.act(obs, info)))
            total += float(reward)
            if terminated or truncated:
                break
        print("[ok] %-6s ep%d return=%7.2f cleaned=%5.1f%% coll=%d steps=%d reason=%s"
              % (name, episode + 1, total, 100.0 * float(info["cleaned_ratio"]),
                 int(info["collisions"]), int(info["steps"]), info["terminated_reason"]))
    env.close()


def main() -> int:
    run("random", 1)
    run("rule", 1)
    print("[done] random/rule 在真实环境各跑完 2 回合")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
