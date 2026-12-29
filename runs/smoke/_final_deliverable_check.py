"""Final deliverable smoke: load runs/dqn + runs/ppo via make_policy and play one episode each."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sweeper_rl.env import SweeperEnv
from sweeper_rl.policies import make_policy


def run(name, model_path, map_name="practice_01", seed=0):
    env = SweeperEnv(json_path=str(ROOT / "data" / "maps" / (map_name + ".json")), seed=seed)
    policy = make_policy(name, env=env, model_path=str(ROOT / model_path), seed=seed)
    obs, info = env.reset(seed=seed)
    total = 0.0
    while True:
        action = policy.act(obs, info)
        obs, reward, term, trunc, info = env.step(action)
        total += reward
        if term or trunc:
            break
    print(f"{name:4s} {model_path:32s} return={total:8.2f} cleaned={info['cleaned_ratio']*100:5.1f}% "
          f"steps={info['steps']:3d} collisions={info['collisions']:2d} reason={info['terminated_reason']}")
    env.close()
    return total


def main():
    a = run("dqn", "runs/dqn/model.zip")
    b = run("ppo", "runs/ppo/model.zip")
    c = run("dqn", "runs/dqn_practice/model.zip", "practice_02")
    print("DELIVERABLES OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
