import sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from sweeper_rl.env import SweeperEnv
import numpy as np
env = SweeperEnv(json_path=str(REPO / "data" / "maps" / "practice_01.json"), seed=0)
obs, info = env.reset(seed=0)
print("obs", np.asarray(obs).shape, "info keys", sorted(info))
print("action_space", env.action_space, "obs_space", env.observation_space.shape)
for _ in range(5):
    obs, r, term, trunc, info = env.step(0)
print("after steps: robot", env.state.robot, "battery", env.state.battery, "reason", info.get("terminated_reason"))
