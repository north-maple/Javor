"""验收：四个策略通过 make_policy 走同一接口。"""
import sys
sys.path.insert(0, '.')
from sweeper_rl.env import SweeperEnv
from sweeper_rl.policies import make_policy

models = {"dqn": "runs/dqn/final_model.zip", "ppo": "runs/ppo/final_model.zip"}
env = SweeperEnv(json_path="data/maps/practice_01.json", seed=0)
obs, info = env.reset(seed=0)
for name in ["random", "rule", "dqn", "ppo"]:
    policy = make_policy(name, env=env, seed=0, model_path=models.get(name))
    policy.reset()
    action = policy.act(obs, info)
    print("%-6s class=%-22s action=%s type=%s" % (name, type(policy).__name__, action, type(action).__name__))
    assert isinstance(action, int) and 0 <= action <= 4
env.close()
print("ALL FOUR POLICIES OK")
