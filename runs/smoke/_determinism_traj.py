"""--map random determinism check: same seed -> same initial map and same obstacle trajectory."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sweeper_rl.rl.random_map_env import RandomMapEnv


def snapshot(env):
    st = env.state
    return {
        "name": env.map_name,
        "size": (st.width, st.height),
        "walls": st.walls.copy(),
        "dust": st.dust.copy(),
        "charger": tuple(st.charger),
        "obstacles": st.obstacle_positions(),
        "battery": st.battery,
        "robot": tuple(st.robot),
    }


def layers_equal(a, b):
    return (a["name"] == b["name"] and a["size"] == b["size"]
            and (a["walls"] == b["walls"]).all()
            and (a["dust"] == b["dust"]).all()
            and a["charger"] == b["charger"]
            and a["obstacles"] == b["obstacles"]
            and a["battery"] == b["battery"] and a["robot"] == b["robot"])


def rollout(env, seed, steps=40):
    obs, info = env.reset(seed=seed)
    traj, acts = [], []
    for i in range(steps):
        a = [3, 0, 1, 2, 4, 4, 3, 3, 0][i % 9]
        obs, r, term, trunc, info = env.step(a)
        acts.append(a)
        traj.append(env.state.obstacle_positions())
        if term or trunc:
            break
    return traj, acts, info


def main():
    ok = True
    print("=== RandomMapEnv determinism check ===")
    env_a = RandomMapEnv(seed=0)
    env_b = RandomMapEnv(seed=0)
    sa, sb = snapshot(env_a), snapshot(env_b)
    same = layers_equal(sa, sb)
    print("[1] implicit first reset(seed=0) same map:", same, "name=", sa["name"])
    print("    size=", sa["size"], "charger=", sa["charger"], "obstacles=", sa["obstacles"])
    ok = ok and same

    traj_a, acts, _ = rollout(RandomMapEnv(seed=0), seed=0)
    traj_b, _, _ = rollout(RandomMapEnv(seed=0), seed=0)
    same_traj = traj_a == traj_b
    moved = any(t != traj_a[0] for t in traj_a[1:]) if traj_a else False
    print("[2] seed=0 same actions 40 steps obstacle trajectory identical:", same_traj,
          "(steps=", len(traj_a), ", obstacle moved=", moved, ")")
    if traj_a:
        print("    init", traj_a[0], " last", traj_a[-1])
    ok = ok and same_traj and moved

    e1, e2 = RandomMapEnv(seed=5), RandomMapEnv(seed=5)
    e1.reset()
    m1 = snapshot(e1)
    e1.reset()
    m2 = snapshot(e1)
    e2.reset()
    n1 = snapshot(e2)
    e2.reset()
    n2 = snapshot(e2)
    same_second = layers_equal(m2, n2) and not layers_equal(m1, m2)
    print("[3] seed=5 two resets: map1", m1["name"], "map2", m2["name"],
          "second maps equal=", layers_equal(m2, n2), "randomized=", not layers_equal(m1, m2))
    ok = ok and same_second and layers_equal(m1, n1)

    traj1, _, _ = rollout(RandomMapEnv(seed=11), seed=11)
    traj2, _, _ = rollout(RandomMapEnv(seed=11), seed=11)
    print("[4] seed=11 two rollouts trajectory identical:", traj1 == traj2, "(steps=", len(traj1), ")")
    ok = ok and traj1 == traj2

    print("ALL PASS" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
