# 模型与评测报告（t5：DQN/PPO 训练与评测）

> 生成时间：2026-10-23（Asia/Shanghai）。所有数字来自本仓库 runs/ 下的真实运行产物，命令见第 8 节。
> 评测使用固定种子 0–4、贪心动作（deterministic=True），环境为 CONTRACT.md 定义的 SweeperEnv。

## 1. 交付模型

| 用途 | 路径 | 来源目录 | SHA256（final_model.zip） |
| --- | --- | --- | --- |
| 主交付 DQN | runs/dqn/final_model.zip | runs/dqn_random2 | F79FA4D164DBE3540A0F7751FF42497C8BBD22F5129D0E0ACC3172925B0E418C |
| 对照 PPO | runs/ppo/final_model.zip | runs/ppo_random | F84492F1A9CD28FB3FBE65D785C30EB1157CEE9A23CC7D4E3D8797C496B5A389 |

- 每个目录同时含 best_model.zip、model.zip（兼容别名，评测脚本默认找 model.zip）、monitor.csv、train_curve.csv、train_curve.png、train_meta.json、checkpoints/。
- 加载方式：
  ```python
  from sweeper_rl.policies import make_policy
  policy = make_policy("dqn", model_path="runs/dqn/final_model.zip", env=env)
  policy = make_policy("ppo", model_path="runs/ppo/final_model.zip", env=env)
  ```
- 也支持环境变量 SWEEPER_DQN_MODEL / SWEEPER_PPO_MODEL / SWEEPER_MODEL（见 sweeper_rl/policies/rl_policy.py）。

## 2. 训练配置

| 目录 | 算法 | 训练地图 | 步数 | seed | 并行环境 | 用时 | 训练回合数 | 训练后自评（5 回合贪心） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| runs/dqn_random2 → runs/dqn | DQN | random（域随机化） | 1,500,000 | 11 | 4 | 209.4 s | 8767 | mean return 71.19 / 清洁 81.2% |
| runs/dqn_random | DQN | random | 800,000 | 7 | 1 | 322.5 s | 5055 | mean return 65.83 / 清洁 69.0% |
| runs/ppo_random → runs/ppo | PPO | random | 800,000 | 7 | 1 | 420.9 s | 7081 | mean return 2.84 / 清洁 67.5% |
| runs/dqn_practice（附录/未交付） | DQN | practice（三张练习图轮换） | 600,000 | 0 | 1 | 249.8 s | 5640 | mean return 71.03 / 清洁 100% |

- 训练曲线：runs/dqn/train_curve.png|csv、runs/ppo/train_curve.png|csv、runs/dqn_random/train_curve.png|csv、runs/dqn_practice/train_curve.png|csv；原始回合记录为各目录 monitor.csv。
- DQN 超参：学习率 1e-3（线性衰减）、gamma 0.99、batch 64、buffer 100k、target update 1000、exploration 1.0→0.05、train_freq 4；PPO：n_steps 2048、batch 256、lr 3e-4、gamma 0.99、gae 0.95、clip 0.2（见 sweeper_rl/rl/dqn.py、ppo.py）。
- PPO 自评明细：5 回合中 3 回合 100% 全清（return 146.05 / 116.55 / 133.80，步数 69/59/84），2 回合崩盘（return -225，清洁 0%，100 次碰撞；return -157.2，清洁 37.5%，81 次碰撞）。
- DQN 1.5M 用 4 个并行环境，实际吞吐约 7.2k env-step/s；PPO 800k 单环境仅约 1.9k env-step/s，样本效率明显更低。

## 3. 统一评测协议

| 数据集 | 地图 | 种子 | 回合/策略 |
| --- | --- | --- | --- |
| practice | data/maps：practice_01、practice_02、practice_03、stress_01 | 0,1,2,3,4 | 20 |
| hidden | data/maps_hidden：hidden_01 … hidden_05 | 0,1,2,3,4 | 25 |

- 结果目录：runs/eval_practice_v2/、runs/eval_hidden_v2/（含 summary.md、per_episode.csv、aggregate.csv；每策略每图 5 种子）。
- 三个 DQN 模型使用同一协议单独评测：runs/eval_dqn_random_practice/、runs/eval_dqn_random_hidden/、runs/eval_dqn_random2/、runs/eval_dqn_random2_hidden/；练习图专家模型：runs/eval_dqn_practice/、runs/eval_dqn_practice_hidden/。

## 4. practice 数据集成绩（20 回合/策略）

| 策略 | 平均回报 | 清洁率 | 成功率 | 碰撞次数 | 平均步数 |
| --- | --- | --- | --- | --- | --- |
| dqn（runs/dqn，1.5M） | 18.99 ± 18.11 | 50.4% ± 22.6% | 0% | 0.10 | 146.2 |
| ppo（runs/ppo，800k） | 12.32 ± 33.71 | 34.4% ± 37.8% | 5% | 0.10 | 145.6 |
| random | -76.21 ± 42.67 | 10.8% ± 12.3% | 0% | 26.85 | 92.2 |
| rule | 86.64 ± 27.40 | 84.0% ± 28.4% | 75% | 0.00 | 42.2 |

分地图（dqn / ppo / rule）：

| 地图 | dqn | ppo | rule |
| --- | --- | --- | --- |
| practice_01 | 14.00 / 50.0% | 34.00 / 83.3%（320 步、电池 99，充电座刷分） | 78.35 / 100% |
| practice_02 | -0.80 / 52.0% | -20.90 / 12.0% | 67.41 / 100% |
| practice_03 | 15.50 / 80.0% | -6.57 / 20.0% | 68.50 / 100% |
| stress_01 | 47.25 / 19.4% | 42.75 / 22.2% | 132.30 / 36.1% |

## 5. hidden 数据集成绩（25 回合/策略）

| 策略 | 平均回报 | 清洁率 | 成功率 | 碰撞次数 | 平均步数 |
| --- | --- | --- | --- | --- | --- |
| dqn（runs/dqn，1.5M） | 62.73 ± 46.43 | 52.9% ± 24.5% | 0% | 0.04 | 316.6 |
| ppo（runs/ppo，800k） | 55.24 ± 78.91 | 69.2% ± 28.7% | 28% | 17.64 | 92.8 |
| random | -39.15 ± 22.02 | 14.8% ± 14.4% | 0% | 12.00 | 102.6 |
| rule | 143.94 ± 37.73 | 87.2% ± 17.0% | 40% | 0.04 | 70.0 |

- dqn 分图：hidden_01 -0.00/28.6%（400 步耗尽）、hidden_02 130.00/75.0%（400 步）、hidden_03 52.20/21.7%、hidden_04 48.00/72.7%（400 步）、hidden_05 83.46/66.7%。耗时步数是它拿不到成功率的主因。
- ppo 分图波动极大：hidden_04 126.90/100%、hidden_05 133.50/96.0%，但 hidden_03 -63.00/25.0% 且 64 次碰撞、hidden_02 23.4 次碰撞 → 平均 17.64 次碰撞是安全短板。
- rule 在隐藏图最稳（87.2% 清洁、143.94 回报），说明 BFS 基线仍然是最强对照。

## 6. 三档 DQN 横评与选型

| 模型 | 训练步数/地图 | practice 回报/清洁 | hidden 回报/清洁 | hidden 碰撞 | 说明 |
| --- | --- | --- | --- | --- | --- |
| runs/dqn_random2（主交付） | 1.5M / random，seed 11，4 envs | 18.99 / 50.4% | 62.73 / 52.9% | 0.04 | 训练后自评最高，隐藏图回报最高 |
| runs/dqn_random | 800k / random，seed 7 | 46.35 / 53.4% | 52.74 / 56.7% | 3.00 | 固定练习图回报更高，但隐藏图会撞障碍 |
| runs/dqn_practice | 600k / practice 轮换，seed 0 | 57.61 / 77.8% | -18.58 / 16.9% | — | 练习图专家，隐藏图失效（过拟合） |

**为什么交付 dqn_random2（runs/dqn）：**

1. 训练后 5 回合贪心自评 mean return 71.19 / 清洁 81.2%，是三档里最高的，且训练曲线在 1.5M 步内稳定收敛。
2. 隐藏图平均回报 62.73 高于 dqn_random 的 52.74，碰撞 0.04 次 vs 3.00 次，安全性更好；4 个并行环境让 1.5M 步只用 209 s（dqn_random 800k 反而要 322 s）。
3. 训练分布是随机地图（域随机化），符合 CONTRACT.md "禁止为某张地图写死路线" 的要求；在没见过的 hidden 地图上仍能拿到 52.9% 清洁率，说明学到的是通用清扫行为。
4. 已知短板（如实记录）：固定练习图只有 50.4% 清洁率、0% 成功率，hidden 平均 316.6 步（多回合 400 步耗尽），说明它偏保守、不会收尾返航；若评测以固定练习图为主，rule 基线（84–100%）明显更强。

**为什么 PPO 不作交付（仅作对照）：**

1. 800k 步预算下训练后自评 mean return 仅 2.84，5 回合里 2 回合直接崩盘（-225 / -157.2，碰撞 100 / 81 次），方差 78.9；
2. practice 数据集 34.4% 清洁率、5% 成功率，practice_01 出现 320 步、电池 99 的"充电座刷分"行为（CLEAN 扣 1 电、充电 +5，净赚 4）；
3. hidden 上虽然清洁率 69.2%，但平均 17.64 次碰撞、hidden_03 单图 64 次碰撞，安全性不可接受；
4. 样本效率低：800k 步耗时 421 s，约为 DQN 1.5M 步（209 s）的两倍，继续加步数的性价比不如 DQN。

**为什么不交付练习图专家模型：** 练习图 77.8% 清洁率很好看，但隐藏图暴跌到 16.9%，是典型的背路线过拟合，违背泛化要求；仅保留在 runs/dqn_practice 作为对照记录。

## 7. --map random 确定性结论

- 发现并修复的 bug：RandomMapEnv/MultiMapEnv 首次 reset 之前就访问 self.np_random，gymnasium 用系统熵惰性播种，导致两个 env(seed=0) 的隐式首回合拿到不同地图（例如 s270130981 vs s882864253）。修复后 reset() 里 seed=None 且 _first_reset=True 时使用构造时的 _default_seed，之后的回合再从 np_random 派生。
- 验证脚本：runs/smoke/_determinism_traj.py，日志 runs/smoke/_determinism_traj.log（ALL PASS，EXIT=0）。
- 结论（同一 seed）：
  1. 两个独立 RandomMapEnv(seed=0) 的隐式首回合地图完全一致（random_12x11_d0.12_o2_s0，充电座 (7,5)，障碍 [(10,5),(7,9)]）；
  2. seed=0、同一动作序列 40 步，两个环境的动态障碍轨迹逐步完全一致（初始 [(10,3),(7,9)] → 末态 [(10,3),(8,9)]，证明障碍确实在移动且可复现）；
  3. seed=5 连续两次 reset 会换图（域随机化生效），但两个实例的"第二张图"相同（random_12x12_d0.08_o3_s1440510675），即第 N 回合可复现；
  4. seed=11 两次完整 rollout 障碍轨迹一致。
- 因此：显式 reset(seed=s) 与隐式首回合（构造 seed）均可复现；跨回合域随机化保留，训练不会退化成单图记忆。

## 8. 复现命令（pwsh，仓库根目录）

```powershell
$env:PYTHONIOENCODING = "utf-8"

# 主交付 DQN 1.5M（4 并行环境，约 3.5 分钟）
.venv\Scripts\python.exe -m sweeper_rl.rl.train --algo dqn --map random --timesteps 1500000 --seed 11 --n-envs 4 --out runs\dqn_random2 --save-freq 100000

# PPO 800k 对照（约 7 分钟）
.venv\Scripts\python.exe -m sweeper_rl.rl.train --algo ppo --map random --timesteps 800000 --seed 7 --out runs\ppo_random

# 评测（注意 --model 是单个逗号分隔字符串）
.venv\Scripts\python.exe -m sweeper_rl.eval.evaluate --maps data/maps --policies random,rule,dqn,ppo --seeds 0-4 --out runs\eval_practice_v2 --model "dqn=runs/dqn/final_model.zip,ppo=runs/ppo/final_model.zip"
.venv\Scripts\python.exe -m sweeper_rl.eval.evaluate --maps data/maps_hidden --policies random,rule,dqn,ppo --seeds 0-4 --out runs\eval_hidden_v2 --model "dqn=runs/dqn/final_model.zip,ppo=runs/ppo/final_model.zip"

# 确定性检查
$env:PYTHONPATH = "$PWD"
.venv\Scripts\python.exe runs\smoke\_determinism_traj.py
```

## 9. 产物清单

- 模型：runs/dqn/、runs/ppo/（交付）；runs/dqn_random2/、runs/dqn_random/、runs/ppo_random/、runs/dqn_practice/（训练记录与对照）。
- 评测：runs/eval_practice_v2/、runs/eval_hidden_v2/（四策略）；runs/eval_dqn_random_practice/、runs/eval_dqn_random_hidden/、runs/eval_dqn_random2/、runs/eval_dqn_random2_hidden/、runs/eval_dqn_practice/、runs/eval_dqn_practice_hidden/（单模型横评与专家模型）。
- 确定性：runs/smoke/_determinism_traj.py、runs/smoke/_determinism_traj.log、runs/smoke/_determinism_check.py。
- 训练曲线：runs/*/train_curve.png、train_curve.csv、monitor.csv；训练元数据 train_meta.json（超参、用时、自评）。
- 早期非正式探测：runs/eval_probe/（300k 随机图 DQN 的失败案例，说明充电座刷分问题）。

## 10. 代码改动披露（t5 期间，已在给队长的报告中说明）

- 新增 sweeper_rl/rl/multi_map_env.py：MultiMapEnv（练习图轮换环境，供 --map practice 使用）。
- 修改 sweeper_rl/rl/random_map_env.py、multi_map_env.py 的 reset()：修复首次 reset 前访问 np_random 导致的不可复现问题。
- 修改 sweeper_rl/rl/train.py：--map 支持 practice/mixed/practice_maps；make_env 对应分支。
- 上述改动均为训练侧基础设施，不改变 SweeperEnv 的观测/奖励/终止契约，也不影响 random/rule 策略与评测逻辑。
