"""验收补充：RLPolicy 加载 PPO 冒烟模型并跑完 1 回合。"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from sweeper_rl.env import SweeperEnv            # noqa: E402
from sweeper_rl.policies import make_policy      # noqa: E402

MODEL = REPO / "runs" / "ppo_smoke" / "final_model.zip"
env = SweeperEnv(json_path=str(REPO / "data" / "maps" / "practice_02.json"), seed=3)
policy = make_policy("ppo", env=env, seed=3, model_path=str(MODEL))
obs, info = env.reset(seed=3)
policy.reset()
total = 0.0
steps = 0
while True:
    obs, reward, terminated, truncated, info = env.step(int(policy.act(obs, info)))
    total += float(reward)
    steps += 1
    if terminated or truncated:
        break
print("[ok] make_policy('ppo', model_path=...) 跑完 1 回合: return=%.2f steps=%d reason=%s"
      % (total, steps, info["terminated_reason"]))
env.close()
