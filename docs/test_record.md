# 验收测试记录

> 记录日期：2026-11-04（Asia/Shanghai）
> 运行环境：Windows x64，Python 3.12.14，`.venv\Scripts\python.exe`；gymnasium 1.4.0 / numpy 2.5.4 / pygame 2.6.1 / stable-baselines3 2.9.0 / torch 2.14.1（CPU）。
> 方法：每条验收项都在仓库根目录真实执行；无窗口渲染统一设置 `SDL_VIDEODRIVER=dummy`。原始日志在 [`runs/_selftest/`](../runs/_selftest/)，正式评测产物在 [`runs/`](../runs/) 下的 `eval/`、`eval_practice_v2/`、`eval_hidden_v2/`。

## 1. 结论

全部 14 项验收通过：

- 单元测试 **50/50**（环境 32 + 评测 18）；
- 环境规则逐条自检 **20/20**；
- 四个策略（random / rule / dqn / ppo）共用同一接口；
- 任务书要求的 practice_01..03 × random,rule × 3 seeds **18 回合实跑通过**，CSV 19 行（表头 + 18 回合）；
- 练习集 80 回合、hidden 集 100 回合、补充 320 回合均实跑并生成 summary.md/csv/json；
- 同一 seed 的两次独立运行结果 **MD5 完全一致**（3 份文件）；
- 手动模式、编辑器、回放 GIF、截图、泛化实验均有产物与日志。

未覆盖/保留项见第 5 节。正式实验数字与分析见 [README.md](../README.md) 第 8–9 节。

## 2. 验收项 → 命令 → 结果 → 证据

| # | 验收项 | 命令 | 结果 | 证据文件 |
| --- | --- | --- | --- | --- |
| 1 | 单元测试 | `.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v` | Ran 50 tests in 0.126s，OK（test_env 32 + test_eval 18） | [acceptance_unittest.log](../runs/_selftest/acceptance_unittest.log)、[unittest.log](../runs/_selftest/unittest.log) |
| 2 | 环境规则 20 项 | `.venv\Scripts\python.exe runs\_selftest\verify_rules.py` | 20/20 PASS（观察/动作/奖励/电量/返航/终止/障碍/随机地图/校验/渲染） | [verify_rules.log](../runs/_selftest/verify_rules.log)、[verify_rules.py](../runs/_selftest/verify_rules.py) |
| 3 | 四策略统一接口 | `.venv\Scripts\python.exe runs\_selftest\acceptance_interface.py` | RandomPolicy / RulePolicy / RLPolicy×2；action 均为 int ∈ 0..4；ALL FOUR POLICIES OK | [acceptance_interface.log](../runs/_selftest/acceptance_interface.log) |
| 4 | T4 核心验收（练习图 × random/rule × 3 seeds） | `.venv\Scripts\python.exe -m sweeper_rl.eval.evaluate --maps data/maps/practice_01.json,data/maps/practice_02.json,data/maps/practice_03.json --policies random,rule --seeds 0-2 --out runs/_selftest/t4_accept --quiet` | 18 回合；CSV 19 行；random 9 回合 8.1% 清洁；rule 9 回合 100% 清洁、100% 成功；EXIT=0 | [t4_accept/results.csv](../runs/_selftest/t4_accept/results.csv)、[t4_accept/summary.md](../runs/_selftest/t4_accept/summary.md)、[acceptance_t4.log](../runs/_selftest/acceptance_t4.log) |
| 5 | 练习集 80 回合（4 图 × 4 策略 × 5 种子） | `.venv\Scripts\python.exe -m sweeper_rl.eval.evaluate --maps data/maps --policies random,rule,dqn,ppo --seeds 0-4 --out runs/eval_practice_v2 --model "dqn=runs/dqn/final_model.zip,ppo=runs/ppo/final_model.zip" --quiet` | CSV 81 行；每策略 20 回合；summary.md 含均值±标准差与分地图表 | [eval_practice_v2/summary.md](../runs/eval_practice_v2/summary.md)、[results.csv](../runs/eval_practice_v2/results.csv)、[summary.json](../runs/eval_practice_v2/summary.json) |
| 6 | hidden 集 100 回合（5 图 × 4 策略 × 5 种子） | 同 5，`--maps data/maps_hidden --out runs/eval_hidden_v2` | CSV 101 行；每策略 25 回合 | [eval_hidden_v2/summary.md](../runs/eval_hidden_v2/summary.md)、[results.csv](../runs/eval_hidden_v2/results.csv) |
| 7 | 320 回合补充评测 + 确定性校验 | `.venv\Scripts\python.exe -m sweeper_rl.eval.evaluate --maps data/maps --policies random,rule,dqn,ppo --seeds 0-19 --out runs/eval --record --check-determinism --model "dqn=runs/dqn/final_model.zip,ppo=runs/ppo/final_model.zip"` | 320 回合；CSV 321 行；确定性校验通过；成功清扫 88 次、返航 1 次；4 个策略回放 GIF | [eval/summary.md](../runs/eval/summary.md)、[results.csv](../runs/eval/results.csv)、[replays/](../runs/eval/replays/) |
| 8 | 同 seed 整批复现 | 三次独立进程执行 T4 命令，分别输出 `runs/_selftest/det_a`、`det_b`、`t4_accept` | 3 份 results.csv 均 19 行，MD5 均为 `837cebe23084969a78678e8ee8b18c28` | [det_a](../runs/_selftest/det_a/results.csv)、[det_b](../runs/_selftest/det_b/results.csv)、[t4_accept](../runs/_selftest/t4_accept/results.csv)、[det_a.log](../runs/_selftest/det_a.log) |
| 9 | 手动模式动作路径 + 录制 | `.venv\Scripts\python.exe -m sweeper_rl.ui.play --map data/maps/practice_02.json --policy manual --demo-script 3,3,3,3,4,1,1,1,4,3,3,4,1,2,2,4,0,0,4,3,3,3 --headless --steps 22 --record runs/_selftest/manual_demo.gif --screenshot runs/_selftest/manual_demo.png` | steps=22，return=-9.10，cleaned=20.0%，collisions=8，battery=98；GIF 23 帧；PNG 已保存 | [acceptance_manual.log](../runs/_selftest/acceptance_manual.log)、[manual_demo.gif](../runs/_selftest/manual_demo.gif)、[runs/viz/manual.png](../runs/viz/manual.png)（980×620） |
| 10 | 编辑器自检 + 截图 | `.venv\Scripts\python.exe -m sweeper_rl.ui.editor --selftest --out runs/_selftest/editor_acceptance.json --screenshot runs/_selftest/editor_acceptance.png --width 16 --height 12 --seed 0` | 保存 16×12、灰尘 19、障碍 2、电量 100、步数 320；自检 steps=100，return=-56.00，cleaned=10.5%，collisions=21，battery_depleted；截图 1280×840 | [acceptance_editor.log](../runs/_selftest/acceptance_editor.log)、[editor_acceptance.json](../runs/_selftest/editor_acceptance.json)、[runs/editor/interactive.png](../runs/editor/interactive.png)（8 滑杆 + 6 工具） |
| 11 | 四策略 headless 冒烟 | 对 practice_01 依次执行 `play --policy random/rule/dqn/ppo --headless --steps 60`（RL 加 `--model`） | random -29.50/0%；rule +78.35/100%/success；dqn +17.00/33.3%；ppo +37.00/66.7%；四个 EXIT=0 | [acceptance_policies.log](../runs/_selftest/acceptance_policies.log)、[acceptance_play_rule.log](../runs/_selftest/acceptance_play_rule.log)、[acceptance_play_dqn.log](../runs/_selftest/acceptance_play_dqn.log) |
| 12 | 回放 GIF | 评测 `--record`；`play --record` | 7 个 GIF 可解码，帧数与尺寸见 3.4 节 | [runs/eval/replays](../runs/eval/replays/)、[runs/demo](../runs/demo/)、[runs/viz](../runs/viz/) |
| 13 | 泛化实验（尺寸/密度/速度） | `.venv\Scripts\python.exe scripts/generalization.py --policies random,rule,dqn --model "dqn=runs/dqn/final_model.zip" --seeds 0-4 --out runs/generalization` | CSV 46 行（表头 + 45 条）；尺寸 10×8→20×14 时 DQN 清洁率 96.7%→48.6%，规则 100%→62.3% | [generalization/summary.md](../runs/generalization/summary.md)、[generalization.csv](../runs/generalization/generalization.csv)、[generalization.png](../runs/generalization/generalization.png) |
| 14 | 全部 CLI 帮助 | `.venv\Scripts\python.exe -m sweeper_rl.ui.play --help` 等 5 个入口 | 全部 EXIT=0，参数与 README 第 5–7 节一致 | [acceptance_help.log](../runs/_selftest/acceptance_help.log) |

## 3. 关键输出

### 3.1 T4 核心验收（18 回合）

命令见上表第 4 行，stdout 只有一行启动信息，EXIT=0（`--quiet` 抑制逐回合输出）。`results.csv` 共 19 行，等于 1 表头 + 2 策略 × 3 地图 × 3 种子 = 18 回合，字段顺序与 CONTRACT 第 10 节一致。

| 策略 | 回合 | 平均回报 | 清洁率 | 成功率 | 返航率 | 碰撞/局 | 步数/局 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| random | 9 | -99.39 ± 32.28 | 8.1% ± 9.7% | 0.0% | 0.0% | 34.00 | 105.6 |
| rule | 9 | 71.41 ± 5.23 | 100.0% ± 0.0% | 100.0% | 0.0% | 0.00 | 38.4 |

> 注：本组只用练习图，规则策略 9/9 全清；random 9/9 电量耗尽。18 回合中成功清扫 9 次、返航 0 次。

### 3.2 练习集 / hidden 集

| 数据集 | 回合 | random | rule | dqn | ppo |
| --- | --- | --- | --- | --- | --- |
| practice（4 图 × 5 种子） | 80 | -76.21 / 10.8% | 86.64 / 84.0% | 18.99 / 50.4% | 12.32 / 34.4% |
| hidden（5 图 × 5 种子） | 100 | -39.15 / 14.8% | 143.94 / 87.2% | 62.73 / 52.9% | 55.24 / 69.2% |

（单元格为「平均回报 / 清洁率」，完整标准差、成功率、碰撞、步数见两份 summary.md。）

### 3.3 确定性

评测内置校验（[runs/eval/summary.md](../runs/eval/summary.md)「确定性校验」）：

```json
{"battery_left": 0.0, "cleaned_ratio": 0.16666666666666666, "collisions": 18,
 "episode_return": -60.749999999999915, "map": "practice_01", "policy": "random",
 "returned": false, "seed": 0, "steps": 105, "success": false,
 "terminated_reason": "battery_depleted"}
```

两次完整回合逐字段一致（`identical: true`、`matches_first_run: true`）。

整批复现：三个独立进程运行同一 18 回合命令，输出目录不同，结果字节级相同：

| 文件 | 行数 | MD5 |
| --- | --- | --- |
| runs/_selftest/det_a/results.csv | 19 | `837cebe23084969a78678e8ee8b18c28` |
| runs/_selftest/det_b/results.csv | 19 | 同上 |
| runs/_selftest/t4_accept/results.csv | 19 | 同上 |

### 3.4 GIF 回放

| 文件 | 帧数 | 尺寸 | 内容 |
| --- | --- | --- | --- |
| [random_practice_01_seed0.gif](../runs/eval/replays/random_practice_01_seed0.gif) | 106 | 980×620 | random 电量耗尽 |
| [rule_practice_01_seed0.gif](../runs/eval/replays/rule_practice_01_seed0.gif) | 34 | 980×620 | rule 全清 |
| [dqn_practice_01_seed0.gif](../runs/eval/replays/dqn_practice_01_seed0.gif) | 161 | 980×620 | DQN 320 步 |
| [ppo_practice_01_seed0.gif](../runs/eval/replays/ppo_practice_01_seed0.gif) | 161 | 980×620 | PPO 320 步 |
| [rule_practice_03.gif](../runs/demo/rule_practice_03.gif) | 31 | 720×496 | rule 全清 |
| [rule_hidden_02.gif](../runs/demo/rule_hidden_02.gif) | 106 | 720×420 | rule 返航 |
| [dqn_hidden_05.gif](../runs/demo/dqn_hidden_05.gif) | 101 | 720×389 | DQN 扫到电量耗尽 |

### 3.5 headless 冒烟输出

```text
[headless] map=practice_01 policy=random seed=0 steps=60 return=-29.50 cleaned=0.0% collisions=10 battery=40.0 dust_left=6 success=False
[headless] map=practice_01 policy=rule   seed=0 steps=33 return=+78.35 cleaned=100.0% collisions=0 battery=72.0 dust_left=0 success=True
[headless] map=practice_01 policy=dqn    seed=0 steps=60 return=+17.00 cleaned=33.3% collisions=0 battery=40.0 dust_left=4 success=False
[headless] map=practice_01 policy=ppo    seed=0 steps=60 return=+37.00 cleaned=66.7% collisions=0 battery=55.0 dust_left=2 success=False
```

另两条全清/返航验证：

```text
[headless] map=practice_03 policy=rule steps=30 return=+68.50 cleaned=100.0% collisions=0 battery=60 success=True
[headless] map=hidden_05   policy=dqn  steps=100 return=+113.00 cleaned=93.3% collisions=1 battery=0 dust_left=1 success=False
```

### 3.6 编辑器

`--selftest` 保存并立即用同一套环境跑一个回合：

```text
尺寸 16×12 · 灰尘 19 · 障碍 2 · 电量 100 · 步数 320
校验：通过
自检：steps=100 return=-56.00 cleaned=10.5% collisions=21
success=False reason=battery_depleted
```

交互版截图 [runs/editor/interactive.png](../runs/editor/interactive.png) 显示 8 个滑杆、6 个绘制工具和状态栏；自检输出见 [acceptance_editor.log](../runs/_selftest/acceptance_editor.log)。

### 3.7 泛化实验

45 条配置结果，关键数字：

- 尺寸 10×8 → 20×14：DQN 清洁率 96.7% → 48.6%，规则策略 100% → 62.3%，random 29.0% → 4.1%；
- 灰尘密度 0.05 → 0.30：DQN 60.0% → 47.1%，规则 100% → 84.5%；
- 障碍速度 1 / 2 / 3：DQN 78.1% / 61.0% / 73.2%，规则 100% / 95.3% / 95.4%。

## 4. 附录 A：环境规则 20 项

脚本 [verify_rules.py](../runs/_selftest/verify_rules.py) 自带两张微型地图，逐项断言具体数值，不依赖训练模型。运行命令见上表第 2 行，结论 20/20 PASS。

| # | 检查项 | 期望 | 实测值 | 结果 |
| --- | --- | --- | --- | --- |
| 1 | 观察/动作空间与 info 字段 | obs=(132,) float32，Discrete(5)，11 个必需 info 字段 | obs (132,) float32，info 19 个字段齐全 | PASS |
| 2 | 撞墙惩罚与不移动 | 位置不变、collisions=1、reward=-0.05-2.0、电量-1 | 位置不变 (1,1)，collisions=1，reward=-2.05，battery=99 | PASS |
| 3 | 移动耗电 | 右移一格、电量-1、reward=-0.05 | robot→(2,1)，reward=-0.05，battery=99 | PASS |
| 4 | 清扫灰尘正回报 | dust_left 2→1，reward=-0.05+10 | dust_left 2→1，reward=9.95 | PASS |
| 5 | 无效清扫惩罚 | 无灰尘处清扫 reward=-0.05-0.5 | reward=-0.55，cleaned=0 | PASS |
| 6 | 非法动作惩罚 | 动作 9：reward=-1，不耗电 | reward=-1.00，电量不变，steps=1 | PASS |
| 7 | 全清终止与成功标记 | terminated、success=True、reason=all_cleaned | reward=29.95=-0.05+10+20，reason=all_cleaned | PASS |
| 8 | 电量耗尽终止 | terminated、reason=battery_depleted | reward=-20.05，battery=0 | PASS |
| 9 | 最大步数截断 | truncated=True、reason=max_steps | 3 步配置下 steps=3、reason=max_steps | PASS |
| 10 | 低电量返航标记 | 电量比例 ≤0.35 → need_return=True | battery=34.5（0.345）→ need_return=True | PASS |
| 11 | 返航充电与提前终止 | 回到充电座充满 → returned=True、+10 | reason=returned_to_charger，returned=True，reward=9.95 | PASS |
| 12 | 充电速率 | 停在充电座每步 +5 | 50 → 54（清扫 -1、充电 +5） | PASS |
| 13 | 动态障碍移动 | 每步移动/撞墙掉头 | [(2,1),(15,9),(9,5)] → [(3,1),(14,9),(9,5)] | PASS |
| 14 | 同 seed 轨迹确定性 | 两次完整轨迹逐位一致 | seed=7 7 步观测、障碍位置、累计回报 -3.30 全一致 | PASS |
| 15 | 随机地图确定性 | 同 seed 相同、不同 seed 不同 | seed=2024 两次一致（12×10，8 格灰尘），seed=2025 不同 | PASS |
| 16 | 地图校验规则 | 重复 R / 外圈非墙 / 缺灰尘 报错 | 三类错误均返回中文错误信息 | PASS |
| 17 | rgb_array 渲染 | 返回 uint8 RGB 帧 | (620, 980, 3) uint8，连续两次同尺寸 | PASS |
| 18 | 策略注册表接口 | make_policy/reset/act 可用 | random→clean、rule→down，动作在 0..4 内 | PASS |
| 19 | 观察通道编码 | 5×5×5 局部视野 + 7 标量 | 中心非墙、左侧墙=1、越界通道标记边界、battery_ratio∈[0,1] | PASS |
| 20 | 奖励配置 | 与 CONTRACT/README 表一致 | step=-0.05, dust=10, collision=-2, clean_empty=-0.5, all_cleaned=20, battery_depleted=-20, low_battery_return=10 | PASS |

补充：

- 第 7 项的 29.95 与奖励表吻合：step(-0.05) + dust(+10) + all_cleaned(+20)。
- 第 9 项用 `EnvConfig(max_steps=3)` 显式覆盖地图值，验证了「显式配置优先、否则用地图值」。
- 第 17 项帧高 620 不是「地图高度 × 42」，因为渲染器带右侧信息面板并使用最小窗口 900×620，属于渲染层的既有设计。
- 第 1 项脚本里断言的是 CONTRACT 规定的 11 个必需 info 字段；实际 `info` 还包含 battery_ratio、dust_ratio、max_steps、total_dust、cleaned、robot、charger、obstacles，共 19 个。

## 5. 未覆盖与已知限制

1. **真实键盘事件未自动化注入**：headless 用 `--demo-script` 走同一 manual 动作路径，键盘绑定由 pygame 窗口事件处理，已用人工截图 [runs/viz/manual.png](../runs/viz/manual.png) 与 t6 的交互自检覆盖；CI 环境无法模拟真实按键。
2. **PPO 是实验性策略**：0.8M 步、单种子，5 个评估回合中 2 次崩盘；不作为交付模型，也未参与泛化实验的默认策略集。
3. **hidden 集只有 5 个种子**：100 回合足以观察趋势，但不做显著性检验；320 回合补充评测使用 20 个种子，结论方向一致。
4. **评测串行**：320 回合约数十秒；更大规模建议多进程。当前产物已满足课程验收规模。
5. **训练/评测日志编码**：正式评测日志 `runs/_selftest/full_eval.log` 由 Windows 控制台重定向生成，是 GBK；已转码为 `full_eval_utf8.log`。`acceptance_*.log` 为 UTF-8。
6. **沙箱临时目录**：本机 `tempfile` 目录不可写，测试临时文件统一放在 `runs/_selftest/` 下，不影响仓库内结果。

## 6. 一键复现清单

在仓库根目录、PowerShell 中按顺序执行（无窗口环境先设 `$env:SDL_VIDEODRIVER="dummy"`）：

```powershell
$env:SDL_VIDEODRIVER = "dummy"; $env:PYTHONIOENCODING = "utf-8"; $env:PYTHONPATH = "."

# 1. 单元测试
.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v

# 2. 环境规则 20 项
.venv\Scripts\python.exe runs\_selftest\verify_rules.py

# 3. T4 核心验收（18 回合）
.venv\Scripts\python.exe -m sweeper_rl.eval.evaluate --maps data/maps/practice_01.json,data/maps/practice_02.json,data/maps/practice_03.json --policies random,rule --seeds 0-2 --out runs/_selftest/t4_accept --quiet

# 4. 练习集 / hidden 集
.venv\Scripts\python.exe -m sweeper_rl.eval.evaluate --maps data/maps --policies random,rule,dqn,ppo --seeds 0-4 --out runs/eval_practice_v2 --model "dqn=runs/dqn/final_model.zip,ppo=runs/ppo/final_model.zip" --quiet
.venv\Scripts\python.exe -m sweeper_rl.eval.evaluate --maps data/maps_hidden --policies random,rule,dqn,ppo --seeds 0-4 --out runs/eval_hidden_v2 --model "dqn=runs/dqn/final_model.zip,ppo=runs/ppo/final_model.zip" --quiet

# 5. 泛化实验
.venv\Scripts\python.exe scripts/generalization.py --policies random,rule,dqn --model "dqn=runs/dqn/final_model.zip" --seeds 0-4 --out runs/generalization
```

预期：第 1 步 50 tests OK；第 2 步 20/20 PASS；第 3 步 CSV 19 行且 MD5 为 `837cebe23084969a78678e8ee8b18c28`；第 4 步分别 81 / 101 行；第 5 步 46 行。数字若与本文档不同，先检查模型 SHA256 是否与 [runs/MODELS.md](../runs/MODELS.md) 一致。
