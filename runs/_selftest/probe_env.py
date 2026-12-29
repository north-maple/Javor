"""临时探针：检测 env-core 的真实环境是否可用（非交付物）。"""
import sys
import traceback

try:
    from sweeper_rl.env import SweeperEnv
    from sweeper_rl.policies import make_policy
except Exception as exc:  # noqa: BLE001
    print("IMPORT_FAIL", type(exc).__name__, exc)
    sys.exit(2)

try:
    env = SweeperEnv(json_path="data/maps/practice_01.json", seed=0)
    obs, info = env.reset(seed=0)
    policy = make_policy("random", env=env, seed=0)
    for _ in range(5):
        action = policy.act(obs, info)
        obs, reward, term, trunc, info = env.step(action)
    print("READY", sorted(info))
    env.close()
except Exception:  # noqa: BLE001
    traceback.print_exc()
    sys.exit(3)
