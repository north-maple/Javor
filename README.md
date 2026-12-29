扫地机器人强化学习仿真与测试平台

一个可直接运行的二维清扫环境：Gymnasium 接口、手动试玩、地图编辑器、随机/规则/DQN/PPO 策略、自动评测与 GIF 回放。

快速开始

```powershell
# 创建环境并离线安装依赖
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install --no-index --find-links _wheels -r requirements.txt

# 键盘手动试玩
.venv\Scripts\python.exe -m sweeper_rl.ui.play --map data/maps/practice_01.json --policy manual

# 策略演示
.venv\Scripts\python.exe -m sweeper_rl.ui.play --map data/maps_hidden/hidden_05.json --policy dqn --model runs/dqn/final_model.zip

# 自动评测（4 图 × 4 策略 × 5 种子）
.venv\Scripts\python.exe -m sweeper_rl.eval.evaluate --maps data/maps --policies random,rule,dqn,ppo --seeds 0-4 --out runs/eval_demo --model "dqn=runs/dqn/final_model.zip,ppo=runs/ppo/final_model.zip"

# 训练 DQN
.venv\Scripts\python.exe -m sweeper_rl.rl.train --algo dqn --map random --timesteps 1500000 --seed 11 --n-envs 4 --out runs/dqn_demo
```

Windows 用户可直接双击 run.bat，通过菜单选择手动/规则/DQN/随机演示、编辑器、评测或训练。

环境要点

· 动作：5 个离散动作（上/下/左/右/清扫）
· 观察：5×5 局部视野 + 7 个全局标量，共 132 维
· 约束：电量、步数上限、低电量返航、充电座
· 终止：全清成功 / 电量耗尽失败 / 安全返航 / 步数截断
· 地图：练习图 4 张 + hidden 泛化图 5 张，支持随机生成与编辑器绘制

策略与实测结果

策略 练习集清洁率 hidden 清洁率 说明
random 10.8% 14.8% 下界基线
rule 84.0% 87.2% 依赖完整地图，上界参考
dqn 50.4% 52.9% 局部视野，无法保证全清
ppo 34.4% 69.2% 方差大，实验性保留

核心结论：规则策略拥有全图信息，是性能上界；DQN 只靠 5×5 局部视野学到「优先扫附近灰尘、少撞墙」，但无法保证扫完。差距与原因已量化记录在 runs/ 与 docs/ 中。

目录结构

```
sweeper_rl/    环境、策略、训练、评测、UI
data/maps/     练习地图
data/maps_hidden/  泛化测试地图
runs/          模型、评测、回放、实验记录
tests/         50 个单元测试
scripts/       评测地图生成、泛化实验
docs/          测试记录
```

测试

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
.venv\Scripts\python.exe runs\_selftest\verify_rules.py
```

文档索引

· CONTRACT.md：接口与统计口径
· runs/MODELS.md：训练记录与模型校验
· docs/test_record.md：验收项与证据
· runs/eval_practice_v2/summary.md、runs/eval_hidden_v2/summary.md：评测汇总
· runs/generalization/summary.md：泛化实验

已知限制

· DQN 无全局地图/记忆，hidden 上 0 成功率，步数接近上限；
· 规则策略依赖完整地图，不能直接用于未知环境；
· PPO 训练预算小、方差大，不作为主交付；
· 训练分布有限（10×8~16×12），超出范围的大图性能下降；
· 评测串行执行，大规模评测可改多进程。

---

一句话：环境、策略、训练、评测、可视化与文档全部可运行；规则策略 87.2% 是上界参考，DQN 52.9% 是当前学习策略的真实水平，差距与原因均已量化记录。