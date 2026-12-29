import numpy as np

from sweeper_rl.rl.random_map_env import RandomMapEnv
from sweeper_rl.rl.multi_map_env import MultiMapEnv


def snapshot(env):
    s = env.state
    return {
        "name": getattr(s, "map_name", None) or env.map_name,
        "size": (env.width, env.height),
        "walls": np.asarray(s.walls).tobytes(),
        "dust": np.asarray(s.dust).tobytes(),
        "charger": tuple(s.charger),
        "robot": tuple(s.robot),
        "steps": s.steps,
    }


def check(factory, label, seeds=(0, 5, 123)):
    ok = True
    for seed in seeds:
        a = factory()
        b = factory()
        sa = snapshot(a)
        sb = snapshot(b)
        same = all(sa[k] == sb[k] for k in sa)
        # 再 reset 一次，确认换图后仍可复现
        ra = a.reset(seed=seed)
        rb = b.reset(seed=seed)
        same2 = all(snapshot(a)[k] == snapshot(b)[k] for k in sa)
        ok = ok and same and same2
        print("%s seed=%s first_reset=%s second_reset=%s name=%s size=%s"
              % (label, seed, same, same2, sa["name"], sa["size"]))
        a.close(); b.close()
    print("%s determinism: %s" % (label, "PASS" if ok else "FAIL"))
    return ok


ok = True
ok &= check(lambda: RandomMapEnv(seed=0), "RandomMapEnv")
ok &= check(lambda: MultiMapEnv(seed=0), "MultiMapEnv")
print("ALL PASS" if ok else "FAILED")
raise SystemExit(0 if ok else 1)
