"""从 runs/eval/summary.json 生成 README/docs 用的透视表（Markdown）。"""
from __future__ import annotations
import json
from collections import Counter, defaultdict
from pathlib import Path

DATA = json.loads(Path("runs/eval/summary.json").read_text(encoding="utf-8"))
episodes = DATA["episodes"]
policies = DATA["meta"]["policies"]
maps = DATA["meta"]["maps"]
by_pm = {(e["policy"], e["map"]): e for e in DATA["summary"]["by_policy_map"]}
by_p = {e["policy"]: e for e in DATA["summary"]["by_policy"]}

def fmt(e, key):
    return f"{e[key + '_mean']:.2f} +- {e[key + '_std']:.2f}"

# 1) 各策略总体
print("### A. 各策略总体（4 张地图 x 20 种子 = 80 回合）\n")
print("| 策略 | 平均回报 | 清洁率 | 成功率 | 返航成功率 | 碰撞 | 步数 | 剩余电量 |")
print("| --- | --- | --- | --- | --- | --- | --- | --- |")
for p in ["random", "rule", "dqn", "ppo"]:
    e = by_p[p]
    print(f"| {p} | {e['episode_return_mean']:.2f} ± {e['episode_return_std']:.2f} | "
          f"{e['cleaned_ratio_mean']*100:.1f}% ± {e['cleaned_ratio_std']*100:.1f}% | "
          f"{e['success_mean']*100:.1f}% | {e['returned_mean']*100:.1f}% | "
          f"{e['collisions_mean']:.2f} ± {e['collisions_std']:.2f} | "
          f"{e['steps_mean']:.1f} | {e['battery_left_mean']:.1f} |")

# 2) 透视：平均回报
def pivot(title, key, pct=False, nd=1):
    print(f"\n### {title}\n")
    print("| 地图 | " + " | ".join(policies) + " |")
    print("| --- | " + " | ".join(["---"] * len(policies)) + " |")
    for m in maps:
        cells = []
        for p in policies:
            e = by_pm[(p, m)]
            v = e[f"{key}_mean"]
            cells.append(f"{v*100:.{nd}f}%" if pct else f"{v:.{nd}f}")
        print(f"| {m} | " + " | ".join(cells) + " |")

pivot("B. 平均回合回报（按地图 x 策略）", "episode_return", nd=2)
pivot("C. 平均清洁率（按地图 x 策略）", "cleaned_ratio", pct=True, nd=1)
pivot("D. 成功率（按地图 x 策略）", "success", pct=True, nd=0)
pivot("E. 平均步数（按地图 x 策略）", "steps", nd=1)

# 3) 终止原因分布
print("\n### F. 终止原因分布（80 回合/策略）\n")
reasons = sorted({e["terminated_reason"] for e in episodes})
print("| 策略 | " + " | ".join(reasons) + " |")
print("| --- | " + " | ".join(["---"] * len(reasons)) + " |")
for p in ["random", "rule", "dqn", "ppo"]:
    c = Counter(e["terminated_reason"] for e in episodes if e["policy"] == p)
    print(f"| {p} | " + " | ".join(str(c.get(r, 0)) for r in reasons) + " |")

# 4) 与规则策略的差距（同图同种子配对）
print("\n### G. 相对规则策略的配对差距（同图同种子，positive = 更好）\n")
key = {(e["policy"], e["map"], e["seed"]): e for e in episodes}
print("| 对比 | 平均回报差 | 清洁率差 | 成功率差 | 步数差 |")
print("| --- | --- | --- | --- | --- |")
for p in ["random", "dqn", "ppo"]:
    d_ret = d_clean = d_succ = d_steps = 0.0
    n = 0
    for m in maps:
        for s in range(20):
            a = key[(p, m, s)]
            b = key[("rule", m, s)]
            d_ret += a["episode_return"] - b["episode_return"]
            d_clean += a["cleaned_ratio"] - b["cleaned_ratio"]
            d_succ += float(a["success"]) - float(b["success"])
            d_steps += a["steps"] - b["steps"]
            n += 1
    print(f"| {p} vs rule | {d_ret/n:+.2f} | {d_clean/n*100:+.1f}% | {d_succ/n*100:+.1f}% | {d_steps/n:+.1f} |")

# 5) 规则策略逐图逐种子极值（稳定性）
print("\n### H. 规则策略稳定性（每张地图 20 种子的回报极差）\n")
print("| 地图 | 最小回报 | 最大回报 | 极差 | 成功率 |")
print("| --- | --- | --- | --- | --- |")
for m in maps:
    vals = [e["episode_return"] for e in episodes if e["policy"] == "rule" and e["map"] == m]
    succ = sum(1 for e in episodes if e["policy"] == "rule" and e["map"] == m and e["success"])
    print(f"| {m} | {min(vals):.2f} | {max(vals):.2f} | {max(vals)-min(vals):.2f} | {succ}/20 |")
