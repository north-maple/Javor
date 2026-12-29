# 扫地机器人强化学习仿真与测试平台

> 一个可直接运行的二维清扫环境：Gymnasium 接口、手动试玩、地图编辑器、随机/规则/深度强化学习策略、自动评测与 GIF 回放。

## 1. 项目简介

本平台把「扫地机器人覆盖清扫」抽象成一个小型、可复现的强化学习基准：

- 机器人在带墙、动态障碍、灰尘和充电座的网格地图上移动；
- 动作空间只有 5 个离散动作，观察是 5×5 局部视野 + 7 个全局标量（132 维）；
- 电量、步数上限、低电量返航和充电座共同构成一个「覆盖 + 续航」的约束；
- 同一套环境同时支持键盘手动、随机策略、规则策略和 Stable-Baselines3 训练的 DQN/PPO 策略；
- 评测脚本按「策略 × 地图 × 种子」跑满回合，输出 CSV / Markdown / JSON 和可回放 GIF。

**实测结论（细节见第 8 节）**：规则策略在 hidden 地图上平均清洁率 87.2%，DQN 为 52.9%，随机策略为 14.8%。DQN 学到的是「优先扫附近的灰、少撞墙」，但没有全局地图，因此在灰尘多、地图大的 hidden 图上无法保证全部扫完；规则策略依赖完整地图信息，强但不可直接用于无地图场景。平台如实呈现这一差距。

主要特性：

- 环境：Gymnasium 接口、确定性种子、地图校验、动态障碍、电量与返航规则。
- 可视化：pygame 窗口 + HUD，支持手动键盘控制、策略切换、截图和 GIF 录制。
- 编辑器：鼠标绘制墙/地板/灰尘/充电座/机器人/障碍，8 个参数滑杆，一键随机生成并自检。
- 策略：random / rule / dqn / ppo，统一 `reset()` / `act(obs, info)` 接口。
- 训练：DQN、PPO，支持单图、随机图和多图混合训练，CPU 单线程可跑。
- 评测：多地图、多策略、多种子批量评测，均值±标准差汇总，确定性校验，GIF 回放。
- 测试：50 个单元测试 + 20 项环境规则逐条自检。

## 2. 快速开始

### 2.1 环境依赖

- Python **3.12.14**（3.12 系列即可）
- `numpy 2.5.4`、`gymnasium 1.4.0`、`pygame 2.6.1`、`stable-baselines3 2.9.0`、`torch 2.14.1+cpu`、`pillow 13.0.0`、`matplotlib 3.11.2`

固定版本见 [requirements.txt](requirements.txt)。仓库内已带 Windows x86_64 / Python 3.12 的离线 wheel（`_wheels/`），推荐离线安装：

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install --no-index --find-links _wheels -r requirements.txt
```

如果需要重新下载 wheel（在允许联网的终端执行）：

```powershell
python fetch_deps.py
```

`fetch_deps.py` 从 USTC 镜像 `https://mirrors.ustc.edu.cn/pypi/web/simple/` 抓取 Windows x86_64 / CPython 3.12 的 wheel 到 `_wheels/`，再用上面的 `--no-index` 命令离线安装；pip 直连 PyPI 在本机沙箱会因临时目录权限报 `Errno 13`。

> **本机沙箱注意**：当前环境禁止 pip 直连 PyPI，pip 默认临时目录会报 `PermissionError: [Errno 13]`。请使用上面的 `--no-index --find-links _wheels` 离线安装；若仍报临时目录权限错误，先把临时目录指到工作区：
>
> ```powershell
> $env:TMP = "$PWD\_tmp"; $env:TEMP = "$PWD\_tmp"
> ```
>
> 本项目所有产物都在仓库目录内，不依赖用户目录写权限。

无窗口环境（CI、远程终端）运行 pygame 前设置：

```powershell
$env:SDL_VIDEODRIVER = "dummy"
```

### 2.2 五分钟跑通

> **首次在新电脑运行？** 先双击 `setup_env.bat`（或直接双击 `run.bat`，检测不到 `.venv` 时会自动调用它）：用包内自带的便携 Python 3.12（`runtime/python312/`）创建 `.venv`，再从 `_wheels/` 离线安装全部依赖（约 1 分钟），**不需要另外安装 Python**。如果只保留了源码而没有 `runtime/`，也可以安装 64 位 Python 3.12 后重试。
>
> **不想敲命令？** 直接双击项目根目录的 `run.bat`，会弹出菜单：手动模式 / 规则演示 / DQN 演示 / 随机演示 / 地图编辑器 / 自动评测 / 训练新模型，选数字回车即可。
>
> ⚠️ 不要双击 `.venv\Scripts\python.exe`（那只会打开 Python 交互解释器，提示符是 `>>>`）。所有命令都要在 PowerShell 或 cmd 里执行。

```powershell
# 1) 键盘手动试玩（方向键/WASD 移动，空格清扫，T 切策略，R 重置，Shift+R 换种子，P 面板，ESC 退出）
.venv\Scripts\python.exe -m sweeper_rl.ui.play --map data/maps/practice_01.json --policy manual

# 2) 策略演示：规则 / DQN（DQN 需显式指定模型）
.venv\Scripts\python.exe -m sweeper_rl.ui.play --map data/maps/practice_01.json --policy rule
.venv\Scripts\python.exe -m sweeper_rl.ui.play --map data/maps_hidden/hidden_05.json --policy dqn --model runs/dqn/final_model.zip

# 3) 无窗口跑批：打印统计与 JSON，不打开窗口
.venv\Scripts\python.exe -m sweeper_rl.ui.play --map data/maps/practice_01.json --policy rule --headless --steps 60

# 4) 录像 / 截图
.venv\Scripts\python.exe -m sweeper_rl.ui.play --map data/maps/practice_01.json --policy rule --record runs/demo/quick_rule.gif --screenshot runs/demo/quick_rule.png

# 5) 自动评测（4 图 × 4 策略 × 5 种子 = 80 回合）
.venv\Scripts\python.exe -m sweeper_rl.eval.evaluate --maps data/maps --policies random,rule,dqn,ppo --seeds 0-4 --out runs/eval_demo --model "dqn=runs/dqn/final_model.zip,ppo=runs/ppo/final_model.zip"

# 6) 训练（DQN，1.5M 步；PPO 见第 6 节）
.venv\Scripts\python.exe -m sweeper_rl.rl.train --algo dqn --map random --timesteps 1500000 --seed 11 --n-envs 4 --out runs/dqn_demo

# 7) 地图编辑器（8 滑杆 + 6 种绘制工具，S 保存并自动跑一回合）
.venv\Scripts\python.exe -m sweeper_rl.ui.editor

# 8) 生成评测地图 / 泛化实验
.venv\Scripts\python.exe scripts\make_eval_maps.py
.venv\Scripts\python.exe scripts\generalization.py --policies random,rule,dqn --model "dqn=runs/dqn/final_model.zip" --seeds 0-4 --out runs/generalization_demo

# 9) 查看评测结果
#    runs/eval_demo/results.csv    每回合一行
#    runs/eval_demo/summary.md     人读汇总（均值 ± 标准差）
#    runs/eval_demo/summary.json   机器可读汇总
```

### 2.3 目录结构

```
sweeper_rl/
  config.py          动作/观察/奖励/渲染常量
  state.py           EnvState 运行状态
  maps.py            地图解析、校验、随机地图生成
  obs.py             132 维观察编码
  env.py             SweeperEnv（Gymnasium Env）
  grid.py            网格、灰尘、障碍移动
  render.py          pygame 渲染器、GIFRecorder
  policies/          random / rule / dqn / ppo 策略
  rl/                DQN/PPO 超参数、训练入口、随机图与多图环境
  ui/play.py         手动/自动试玩、回放、截图
  ui/editor.py       地图编辑器
  eval/evaluate.py   批量评测 CLI
  eval/metrics.py    统计与 CSV/Markdown/JSON 输出
  eval/record.py     GIF 录制辅助
data/maps/           practice_01..03、stress_01
data/maps_hidden/    hidden_01..05（泛化测试，不参与训练）
runs/                模型、评测、回放、截图、实验记录
tests/               test_env.py、test_eval.py
scripts/             make_eval_maps.py、generalization.py
docs/                测试记录
```

## 3. 环境与任务定义

### 3.1 任务

机器人在网格地图中移动并清扫灰尘。地图最外圈必须是墙，恰好有一个机器人 `R` 和一个充电座 `C`，至少有一撮灰尘 `D`，可以有动态障碍 `O`。机器人初始电量见地图 `battery`，每移动/清扫一步耗 1 点电；电量低到阈值后必须返回充电座，否则电量耗尽即失败。

- **成功**：所有灰尘被清扫（`success=True`，终止原因 `all_cleaned`）。
- **失败**：电量耗尽（`battery_depleted`）。
- **返航**：低电量后回到充电座并充满（`returned_to_charger`），不算清扫成功，但安全结束。
- **截断**：达到地图步数上限（`max_steps`）。

### 3.2 动作空间

`Discrete(5)`：

| 动作 ID | 名称 | 效果 | 电量 |
| --- | --- | --- | --- |
| 0 | 上 | 向上移动一格 | -1 |
| 1 | 下 | 向下移动一格 | -1 |
| 2 | 左 | 向左移动一格 | -1 |
| 3 | 右 | 向右移动一格 | -1 |
| 4 | 清扫 | 清扫机器人当前格 | -1 |

- 撞墙或撞障碍：不移动、`collisions += 1`、奖励 -2，仍然耗 1 点电。
- 非法动作（`action` 不是 0..4 的整数）：奖励 -1，不耗电，不推进动态障碍，但仍计一步；步数达到上限时同样会 `truncated`。

### 3.3 观察空间

`Box(132,)`，`float32`，由「5×5×5 局部视野 + 7 个标量」通道优先展平：

| 部分 | 维度 | 含义 |
| --- | --- | --- |
| wall | 25 | 视野格是否为墙 |
| dust | 25 | 视野格是否有灰尘 |
| charger | 25 | 视野格是否为充电座 |
| obstacle | 25 | 视野格是否有动态障碍 |
| out_of_bounds | 25 | 视野格是否在地图外 |
| battery_ratio | 1 | 剩余电量 / 最大电量，[0,1] |
| cleaned_ratio | 1 | 已清扫灰尘 / 初始灰尘，[0,1] |
| dust_ratio | 1 | 剩余灰尘 / 初始灰尘，[0,1] |
| charger_dx | 1 | (充电座 x − 机器人 x) / (width−1)，[-1,1] |
| charger_dy | 1 | (充电座 y − 机器人 y) / (height−1)，[-1,1] |
| robot_x | 1 | 机器人 x / (width−1)，[0,1] |
| robot_y | 1 | 机器人 y / (height−1)，[0,1] |

视野以机器人为中心，越界格只置 `out_of_bounds=1`。**没有全局地图通道**，这是 DQN 在大地图上表现受限的根本原因。

### 3.4 奖励

| 事件 | 奖励 |
| --- | --- |
| 每个合法动作（移动或清扫） | -0.05 |
| 清扫到灰尘 | +10 |
| 撞墙/撞障碍 | -2 |
| 在无灰尘格清扫 | -0.5 |
| 非法动作 | -1 |
| 低电量后回到充电座并充满 | +10 |
| 全部清扫完成 | +20 |
| 电量耗尽 | -20 |

单回合回报由这些项累加；训练和评测使用同一套奖励，不做额外包装。

### 3.5 电量、充电与终止

- 移动、清扫各耗 1 点电。
- 机器人站在充电座上时，每步结束补充 5 点电（站上去的当步也补），不超过最大电量。
- `battery_ratio <= 0.35` 时置 `need_return=True`，该标记一旦触发就保持。
- 终止优先级：`all_cleaned` > `battery_depleted` > `returned_to_charger`。
- 未终止且步数达到 `max_steps` → `truncated=True`，原因 `max_steps`。
- 每次 `step` 返回的 `info` 含 19 个字段：`policy_name, battery, battery_max, battery_ratio, cleaned_ratio, dust_left, dust_ratio, collisions, steps, max_steps, total_dust, cleaned, need_return, returned, success, terminated_reason, robot, charger, obstacles`。

### 3.6 地图 JSON 格式

```json
{
  "name": "mini",
  "width": 7,
  "height": 6,
  "legend": {"#": "wall", ".": "floor", "D": "dust", "R": "robot", "C": "charger", "O": "obstacle"},
  "cells": [
    "#######",
    "#R...D#",
    "#..#..#",
    "#..C..#",
    "#..D..#",
    "#######"
  ],
  "obstacles": [],
  "battery": 50,
  "max_steps": 60
}
```

动态障碍写成 `{"x": 3, "y": 2, "direction": [1, 0], "speed": 1, "mode": "patrol"}`，`mode` 取 `patrol`（在两端之间往返）或 `random`；速度 ≥ 1。地图校验会检查尺寸、行宽、外圈墙、角色数量、灰尘数量、障碍位置与速度等，错误信息一次列全。

现有地图参数：

| 地图 | 尺寸 | 灰尘 | 障碍 | 电量 | 步数上限 | 用途 |
| --- | --- | --- | --- | --- | --- | --- |
| practice_01 | 14×10 | 6 | 2 | 100 | 320 | 练习图，规则策略可全清 |
| practice_02 | 18×12 | 5 | 3 | 120 | 400 | 练习图，通道更长 |
| practice_03 | 12×11 | 5 | 2 | 90 | 260 | 练习图，电量偏紧 |
| stress_01 | 18×14 | 36 | 3 | 55 | 300 | 高灰尘 + 低电量压力测试 |
| hidden_01 | 12×10 | 7 | 1 | 100 | 400 | 泛化测试 |
| hidden_02 | 16×12 | 20 | 2 | 100 | 400 | 泛化测试，灰尘较多 |
| hidden_03 | 20×14 | 36 | 3 | 100 | 400 | 泛化测试，最大地图 |
| hidden_04 | 10×9 | 11 | 1 | 100 | 400 | 泛化测试，小图 |
| hidden_05 | 18×11 | 15 | 4 | 100 | 400 | 泛化测试，障碍最多 |

随机地图生成器 `make_random_map(width=12, height=10, dust_density=0.12, n_obstacles=2, seed=0)` 生成带随机墙和通道的连通地图；同一 seed 生成结果逐格一致，用于训练和随机地图评测。

## 4. 策略

### 4.1 统一接口

所有策略实现同一接口：

```python
class Policy:
    def reset(self) -> None: ...
    def act(self, obs, info) -> int:  # 返回 0..4
        ...
```

通过 `make_policy(name, env=env, seed=seed, model_path=None)` 构造；DQN/PPO 由 `RLPolicy` 包装 Stable-Baselines3 模型，推理时使用确定性动作。

### 4.2 随机策略（random）

在 5 个动作中均匀随机采样，用作下界基线。它平均每局碰撞 26.9 次（practice）、12.0 次（hidden），清洁率仅 10.8% / 14.8%。

### 4.3 规则策略（rule）

基于完整地图的确定性规则：

1. 用 BFS 找最近的灰尘，按最短路移动过去，到达后连续清扫；
2. 把墙和当前障碍位置视为不可通行，每步重新规划（障碍会移动）；
3. 低电量时 BFS 返回充电座，站上去等充满；
4. 无灰尘可达时结束。

规则策略不需要训练，在练习图上 100% 清洁、0 碰撞；在 hidden 图上清洁率 87.2%，但遇到灰尘多、电量不足以全清的地图会选择安全返航（返航率 60%）。它是本项目的性能上界参考，不是强化学习结果。

### 4.4 DQN

- Stable-Baselines3 `DQN`，`MlpPolicy`，网络 `[128, 128]`；
- 学习率 1e-3、`buffer_size=50000`、`batch_size=64`、`gamma=0.99`、`train_freq=4`、`target_update_interval=500`、探索 1.0→0.05（前 30% 步数）；
- 训练 1.5M 步，4 个并行随机地图环境，seed 11，CPU 约 209 秒；
- 交付模型：[runs/dqn/final_model.zip](runs/dqn/final_model.zip)。

### 4.5 PPO

- Stable-Baselines3 `PPO`，`MlpPolicy`，网络 `[128, 128]`；
- 学习率 3e-4、`n_steps=512`、`batch_size=64`、`n_epochs=10`、`gae_lambda=0.95`、`clip_range=0.2`、`ent_coef=0.01`；
- 训练 0.8M 步，seed 7，CPU 约 421 秒；
- 交付模型：[runs/ppo/final_model.zip](runs/ppo/final_model.zip)。

PPO 在本任务上**不稳定**：训练后 5 个评估回合中 3 次全清（回报 146.05 / 116.55 / 133.80），2 次崩盘（-225.0 / -157.2）。因此 PPO 作为实验性策略保留，不作为主交付；文档和评测仍完整列出它的数字。

## 5. 手动模式、编辑器与回放

### 5.1 键盘手动

```powershell
.venv\Scripts\python.exe -m sweeper_rl.ui.play --map data/maps/practice_02.json --policy manual
```

| 按键 | 功能 |
| --- | --- |
| W / A / S / D 或方向键 | 上 / 左 / 下 / 右移动 |
| Space / E | 清扫当前格 |
| T | 循环切换策略（manual → random → rule → dqn/ppo） |
| R | 重置本局；Shift+R 换下一个种子 |
| P | 显示/隐藏右侧信息面板 |
| F2 | 保存截图 |
| Esc | 退出 |

窗口右侧 HUD 显示电量、已清扫比例、灰尘数、碰撞、步数、当前策略与终止原因。录 GIF：

```powershell
.venv\Scripts\python.exe -m sweeper_rl.ui.play --map data/maps/practice_03.json --policy rule --record runs/viz/rule.gif --record-frames 120
```

无窗口录制时加 `--headless` 并设置 `SDL_VIDEODRIVER=dummy`；`--demo-script 3,3,4,1,...` 可以脚本化手动动作，便于自动验收。

### 5.2 地图编辑器

```powershell
.venv\Scripts\python.exe -m sweeper_rl.ui.editor
```

- 工具（1–6）：墙、地板、灰尘、充电座、机器人、障碍；鼠标左键绘制、右键擦除；
- 8 个滑杆：宽度 5–30、高度 5–24、灰尘密度 0.02–0.45、墙密度 0–0.35、障碍数量 0–8、障碍速度 1–4、电量 30–300、步数上限 100–1000；
- 按钮/快捷键：G 生成随机地图、S 保存并自检、L 载入、C 清空、T 自检、F2 截图、Esc 退出；
- 保存前调用与训练/评测相同的 `validate_map` 校验，并在状态栏输出自检回合的步数、回报、清洁率与终止原因。

### 5.3 回放与截图

- 回放就是对同一「地图 + 种子 + 策略」重跑一遍，渲染逐帧写 GIF；
- 评测的 `--record` 为每个策略录 1 回合（默认 seed 为第一个种子）；
- `--screenshot` 保存最后一帧 PNG。

## 6. 训练

```powershell
# DQN：1.5M 步，4 个随机地图并行环境
.venv\Scripts\python.exe -m sweeper_rl.rl.train --algo dqn --map random --timesteps 1500000 --seed 11 --n-envs 4 --out runs/dqn

# PPO：0.8M 步
.venv\Scripts\python.exe -m sweeper_rl.rl.train --algo ppo --map random --timesteps 800000 --seed 7 --out runs/ppo
```

主要参数：`--map` 可以是地图路径、`random`（随机地图）、`practice`（练习图集合）或 `mixed`（混合）；`--eval-episodes` 控制训练后自评回合数；`--device cpu --threads 1` 保证可复现。训练曲线、耗时和自评结果记录在 [runs/MODELS.md](runs/MODELS.md)。

训练结果摘要：

| 模型 | 训练步数 | 随机种子 | 训练耗时 | 自评回报 | 自评清洁率 | 备注 |
| --- | --- | --- | --- | --- | --- | --- |
| DQN final | 1.5M | 11 | 209.4 s | 71.19 | 81.2% | 主交付模型 |
| PPO final | 0.8M | 7 | 420.9 s | 2.84 | 67.5% | 方差大，2/5 崩盘 |
| DQN random 800k | 0.8M | — | — | 65.83 | 69.0% | 对照 |
| DQN practice 600k | 0.6M | — | — | — | 100%（练习图）/ 16.9%（hidden） | 过拟合示例 |

## 7. 自动评测

### 7.1 命令

```powershell
.venv\Scripts\python.exe -m sweeper_rl.eval.evaluate ^
  --maps data/maps ^
  --policies random,rule,dqn,ppo ^
  --seeds 0-4 ^
  --out runs/eval_demo ^
  --model "dqn=runs/dqn/final_model.zip,ppo=runs/ppo/final_model.zip"
```

常用参数：

| 参数 | 说明 |
| --- | --- |
| `--maps` | 地图目录（默认 `data/maps`）、JSON 文件或逗号分隔列表，支持 `*` 通配符 |
| `--policies` | 逗号分隔：`random,rule,dqn,ppo` |
| `--seeds` | 种子规格：`0-19`、`0,3,7` 或混合；默认 `0-19` |
| `--episodes` | 每个策略的回合数；给定后种子取 `0..N-1`，与 `--seeds` 同时给时截断 |
| `--out` | 输出目录（默认 `runs/eval`） |
| `--model` | `dqn=path,ppo=path`；不写则找 `runs/dqn/model.zip`、`runs/ppo/model.zip` |
| `--record` | 每个策略录 1 回合 GIF 到 `<out>/replays/` |
| `--check-determinism` | 对第一个（策略, 地图, 种子）跑两遍并比对字段 |
| `--max-steps` | 覆盖单回合步数上限；默认使用地图值 |
| `--quiet` | 不打印逐回合进度 |

### 7.2 输出

**results.csv**：每回合一行，列顺序固定为 `policy,map,seed,episode_return,cleaned_ratio,collisions,steps,success,returned,battery_left,terminated_reason`，UTF-8 编码，便于 pandas/Excel 直接读取。

**summary.md**：运行配置、总体表、分地图表、确定性校验、备注；每个数值都是「均值 ± 样本标准差（ddof=1）」，比例字段以百分比展示。

**summary.json**：`meta`（命令、时间、地图、策略、种子）、`field_order`、`episodes`（全部明细）、`summary.by_policy`、`summary.by_policy_map`、`determinism`。

**replays/**：开启 `--record` 时为每个策略生成 `<policy>_<map>_seed<seed>.gif`。

评测按「策略 × 地图 × 种子」逐一运行，单策略失败会写入 `skipped` 并继续其他策略，不会中断整批。

### 7.3 复现本文数字

```powershell
# 练习集（含 stress_01）：4 图 × 4 策略 × 5 种子 = 80 回合
.venv\Scripts\python.exe -m sweeper_rl.eval.evaluate --maps data/maps --policies random,rule,dqn,ppo --seeds 0-4 --out runs/eval_practice_v2 --model "dqn=runs/dqn/final_model.zip,ppo=runs/ppo/final_model.zip" --quiet

# hidden 集：5 图 × 4 策略 × 5 种子 = 100 回合
.venv\Scripts\python.exe -m sweeper_rl.eval.evaluate --maps data/maps_hidden --policies random,rule,dqn,ppo --seeds 0-4 --out runs/eval_hidden_v2 --model "dqn=runs/dqn/final_model.zip,ppo=runs/ppo/final_model.zip" --quiet
```

## 8. 实验结果

### 8.1 总体表现

练习集（`data/maps`，4 图 × 5 种子 = 每策略 20 回合）：

| 策略 | 平均回报 | 清洁率 | 成功率 | 返航率 | 碰撞/局 | 步数/局 | 剩余电量 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| random | -76.21 ± 42.67 | 10.8% ± 12.3% | 0.0% | 0.0% | 26.85 | 92.2 | 0.0 |
| rule | **86.64 ± 27.40** | **84.0% ± 28.4%** | **75.0%** | 25.0% | **0.00** | **42.2** | 63.8 |
| dqn | 18.99 ± 18.11 | 50.4% ± 22.6% | 0.0% | 0.0% | 0.10 | 146.2 | 7.5 |
| ppo | 12.32 ± 33.71 | 34.4% ± 37.8% | 5.0% | 0.0% | 0.10 | 145.6 | 25.4 |

hidden 集（`data/maps_hidden`，5 图 × 5 种子 = 每策略 25 回合）：

| 策略 | 平均回报 | 清洁率 | 成功率 | 返航率 | 碰撞/局 | 步数/局 | 剩余电量 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| random | -39.15 ± 22.02 | 14.8% ± 14.4% | 0.0% | 0.0% | 12.00 | 102.6 | 0.0 |
| rule | **143.94 ± 37.73** | **87.2% ± 17.0%** | 40.0% | 60.0% | 0.04 | **70.0** | 88.6 |
| dqn | 62.73 ± 46.43 | 52.9% ± 24.5% | 0.0% | 4.0% | 0.04 | 316.6 | 43.8 |
| ppo | 55.24 ± 78.91 | 69.2% ± 28.7% | 28.0% | 0.0% | 17.64 | 92.8 | 10.8 |

> 成功率 = 全部灰尘清扫完成；返航率 = 低电量后安全回到充电座并充满。二者互斥，且都不含「步数耗尽」。hidden 上规则策略有 60% 的回合在电量不足时选择安全返航，所以成功率只有 40%。

### 8.2 分地图回报（练习集）

| 地图 | random | rule | dqn | ppo |
| --- | --- | --- | --- | --- |
| practice_01 | -56.50 | 78.35 | 14.00 | 34.00 |
| practice_02 | -129.80 | 67.41 | -0.80 | -20.90 |
| practice_03 | -95.10 | 68.50 | 15.50 | -6.57 |
| stress_01 | -23.45 | 132.30 | 47.25 | 42.75 |

- **rule**：前两张练习图稳定全清；practice_03 也是 100%；stress_01 电量只有 55，规则策略 100% 选择返航，清洁率 36.1%，但拿到 +132.30（返航奖励 + 步数效率），说明它正确识别了「扫不完就别送」。
- **dqn**：practice_01 每局固定 50% 清洁率、320 步耗尽；practice_03 能到 80%；stress_01 只有 19.4%。它没有全局地图，主要靠局部视野和电量标量决策。
- **ppo**：practice_01 能到 83.3%，但 practice_02/03 清洁率只有 12.0% / 20.0%，平均回报 -20.90 / -6.57，方差很大。
- **random**：平均每局撞 10–48 次，几乎不可能完成清扫。

### 8.3 320 回合补充评测

为了检查更大种子数下的稳定性，另跑了一组 4 图 × 4 策略 × 20 种子（含自生成地图 `selfgen_01`）的 320 回合评测，产物在 [runs/eval/summary.md](runs/eval/summary.md)：

| 策略 | 回合数 | 平均回报 | 清洁率 | 成功率 |
| --- | --- | --- | --- | --- |
| random | 80 | -87.42 ± 32.69 | 10.1% | 0.0% |
| rule | 80 | 90.05 ± 34.01 | 99.8% | 98.8% |
| dqn | 80 | 19.07 ± 17.81 | 60.0% | 0.0% |
| ppo | 80 | 23.44 ± 55.61 | 45.6% | 11.2% |

这一组中规则策略只有 1 次返航、其余全部全清；DQN 仍然 0 成功率，说明「能扫一半」和「能扫完」之间有明显差距。

### 8.4 结果解读

1. **规则策略是上界参考**：它拥有完整地图、精确 BFS 和手工返航逻辑，练习集 84% 清洁率、hidden 87.2%，碰撞几乎为 0。把它当成「传统规划基线」而非 RL 成果。
2. **DQN 学到的是局部清扫策略**：清洁率是随机策略的 4.7 倍（练习集 50.4% vs 10.8%），碰撞从 26.85 降到 0.10；但它没有全局地图，hidden 上平均要跑 316.6 步（接近 400 上限），仍无法全清。
3. **「成功」是严格指标**：只要剩 1 撮灰就不算成功。因此 DQN 在练习集清洁率 50.4% 但成功率 0%；这比单看回报更能说明覆盖能力。
4. **PPO 不适合作为交付**：训练预算小、方差大、hidden 上碰撞 17.64 次/局，个别回合直接崩盘。保留它是为了展示「同一评测协议下的算法对比」。
5. **压力图检验返航逻辑**：stress_01 电量 55 点、36 撮灰，任何策略都不可能全清；规则策略主动返航拿 +132.30，DQN 硬扫到没电拿 +47.25，说明奖励中的返航项在起作用。

## 9. 泛化实验

脚本 [scripts/generalization.py](scripts/generalization.py) 在固定种子 0–4 上改变地图尺寸、灰尘密度和障碍速度，分别跑 random / rule / DQN：

```powershell
.venv\Scripts\python.exe scripts/generalization.py --policies random,rule,dqn --model "dqn=runs/dqn/final_model.zip" --seeds 0-4 --out runs/generalization
```

清洁率（%）关键曲线：

| 变量 | 取值 | random | rule | dqn |
| --- | --- | --- | --- | --- |
| 尺寸 | 10×8 | 29.0 | 100.0 | 96.7 |
| 尺寸 | 12×10 | 13.1 | 100.0 | 85.1 |
| 尺寸 | 14×10 | 12.6 | 100.0 | 78.1 |
| 尺寸 | 16×12 | 6.3 | 89.4 | 81.9 |
| 尺寸 | 18×14 | 7.0 | 68.2 | 65.0 |
| 尺寸 | 20×14 | 4.1 | 62.3 | 48.6 |
| 灰尘密度 | 0.05 → 0.30 | 0.0 → 9.4 | 100.0 → 84.5 | 60.0 → 47.1 |
| 障碍速度 | 1 / 2 / 3 | 12.6 / 14.0 / 12.6 | 100.0 / 95.3 / 95.4 | 78.1 / 61.0 / 73.2 |

结论：

- **DQN 对地图尺寸最敏感**：10×8 上 96.7%，20×14 上降到 48.6%；训练分布是 10×8 ~ 16×12 随机图（灰尘密度 0.08 ~ 0.22），尺寸一超出范围，5×5 局部视野就难以覆盖全图。
- **规则策略在尺寸增大时也会下降**（100% → 62.3%），原因是电量固定 100 而大图路程变长；但它的下降来自物理约束，不是感知局限。
- **随机策略在任何设置下都接近 0**，说明分数不是「奖励噪声」带来的。
- **障碍速度**对 DQN 有明显影响（78.1% → 61.0%），规则策略几乎不受影响（95.3%+），因为规则每步重新规划。

完整数据与图见 [runs/generalization/summary.md](runs/generalization/summary.md) 和 [runs/generalization/generalization.png](runs/generalization/generalization.png)。

## 10. 确定性、安全上限与测试

### 10.1 确定性

同一「地图 + 种子 + 策略」的结果可复现：

- 地图布局、灰尘位置、障碍初始位置由种子决定；动态障碍的每一步移动使用环境内置的 `np_random`；
- 随机策略的 RNG 由回合种子初始化；DQN/PPO 推理时使用 `predict(..., deterministic=True)`，不再采样探索；
- 评测脚本的 `--check-determinism` 会把第一个组合跑两遍并逐字段比对；
- 三个独立进程先后跑同一批 18 个回合（det_a、det_b、t4_accept），`results.csv` 的 MD5 完全一致（`837cebe23084969a78678e8ee8b18c28`）；
- 规则策略 20 个种子的回报分布：practice_01 全部 78.35；selfgen_01 为 147.65–147.85（差 0.20）；practice_02 因障碍初始位置不同在 65.00–67.45（差 2.45）；practice_03 有 19 个种子落在 67.0–68.5，另 1 个种子提前安全返航（37.75）。同一 (地图, 种子) 下重复运行仍逐字段一致。

具体证据：

- [runs/eval/summary.md](runs/eval/summary.md) 的「确定性校验」：random / practice_01 / seed=0 两次结果一致（return `-60.749999999999915`、cleaned_ratio `0.16666666666666666`、collisions `18`、steps `105`、`battery_depleted`）。
- [runs/smoke/_determinism_traj.log](runs/smoke/_determinism_traj.log)：随机地图环境的轨迹复现 ALL PASS。
- [tests/test_env.py](tests/test_env.py)、[tests/test_eval.py](tests/test_eval.py)：覆盖单环境、随机地图、评测统计与同种子重复。

已知修复：`RandomMapEnv` / `MultiMapEnv` 在首次 `reset` 前访问 `np_random` 会得到不确定状态，已改为在 `reset` 内初始化；修复记录见 [runs/MODELS.md](runs/MODELS.md) 第 7 节。

### 10.2 安全上限

- 电量耗尽即终止，不会出现负电量继续移动；
- 每回合最多 `max_steps` 步，防止死循环；
- 地图校验保证外圈墙、唯一机器人/充电座、至少一撮灰、障碍不越界；
- 动态障碍只在回合未终止时移动，不会把机器人「推」进墙里；
- 评测对每个组合独立 `reset(seed)`，不会把上一局状态带入下一局。

### 10.3 测试

```powershell
# 全部单元测试（环境 32 + 评测 18 = 50）
.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v

# 环境规则逐条自检（20 项）
.venv\Scripts\python.exe runs\_selftest\verify_rules.py

# 四策略统一接口冒烟
.venv\Scripts\python.exe runs\_selftest\acceptance_interface.py
```

验收命令与逐项结果见 [docs/test_record.md](docs/test_record.md)。

## 11. 已知限制与后续改进

1. **DQN 无法保证扫完**：观察是 5×5 局部视野，没有全局地图或记忆；hidden 上 0 成功率，步数接近上限。改进方向：加入访问计数/全局覆盖图、用 LSTM/Transformer 做记忆、改成分层策略（先全局规划再局部执行），或加 invalid action mask 避免无效动作。
2. **规则策略依赖完整地图**：它在本项目中是上界参考，但不能直接迁移到「未知环境」。若要对比学习策略，应明确「规则可见全图、RL 只看局部观察」这一信息差。
3. **PPO 不稳定**：0.8M 步、单种子，评估中出现崩盘回合。需要更多种子、更长训练、奖励整形/归一化和并行环境；当前不作为交付模型。
4. **训练分布有限**：随机地图域随机化的范围是 10×8 ~ 16×12、灰尘密度 0.08 ~ 0.22、障碍 0 ~ 4 个（`sweeper_rl/rl/random_map_env.py` 的 `size_range/dust_range/obstacle_range`），因此 18×14、20×14 这类超出范围的大图清洁率明显下降（第 9 节）。后续可用课程学习逐步扩大尺寸与密度范围。
5. **评测是串行的**：320 回合约数十秒，但更大规模（如 100 种子）会变慢；可改成多进程，每个进程独立环境。
6. **奖励可能存在「充电座刷分」**：站在充电座上反复清扫无灰尘格会得到 -0.5/步，理论上不会正收益，但策略仍可能学会绕充电座；当前未观察到，可在后续加入「重复清扫同格」惩罚。
7. **未做 sim-to-real**：本平台是纯仿真，不包含真实机器人噪声、打滑、传感器误差。

## 12. 演示、产物与文档索引

### 12.1 GIF / 截图

| 文件 | 内容 | 规格 |
| --- | --- | --- |
| [runs/demo/rule_practice_03.gif](runs/demo/rule_practice_03.gif) | 规则策略全清 practice_03 | 31 帧，720×496 |
| [runs/demo/rule_hidden_02.gif](runs/demo/rule_hidden_02.gif) | 规则策略在 hidden_02 返航 | 106 帧，720×420 |
| [runs/demo/dqn_hidden_05.gif](runs/demo/dqn_hidden_05.gif) | DQN 在 hidden_05 清洁 93.3% 后电量耗尽 | 101 帧，720×389 |
| [runs/viz/manual.gif](runs/viz/manual.gif) | 手动动作序列回放 | 23 帧，640×405 |
| [runs/viz/rule.gif](runs/viz/rule.gif) | 规则策略回放 | 34 帧，640×405 |
| [runs/viz/replay.gif](runs/viz/replay.gif) | 通用回放 | 51 帧，640×405 |
| [runs/eval/replays/](runs/eval/replays/) | 320 回合评测的 4 个策略回放 | 980×620 |

截图：[runs/viz/manual.png](runs/viz/manual.png)（手动 HUD）、[runs/editor/interactive.png](runs/editor/interactive.png)（编辑器 8 滑杆 + 6 工具）、[runs/editor/selftest.png](runs/editor/selftest.png)（编辑器自检）、[runs/generalization/generalization.png](runs/generalization/generalization.png)（泛化曲线）。

### 12.2 数据与记录

| 文件 | 说明 |
| --- | --- |
| [runs/eval_practice_v2/summary.md](runs/eval_practice_v2/summary.md) | 练习集 80 回合汇总（第 8.1 节数据源） |
| [runs/eval_hidden_v2/summary.md](runs/eval_hidden_v2/summary.md) | hidden 集 100 回合汇总 |
| [runs/eval/summary.md](runs/eval/summary.md) | 320 回合补充评测 + 确定性校验 |
| [runs/generalization/summary.md](runs/generalization/summary.md) | 尺寸/密度/速度泛化实验 |
| [runs/MODELS.md](runs/MODELS.md) | 训练记录、模型 SHA256、确定性 bug 修复 |
| [docs/test_record.md](docs/test_record.md) | 验收项 → 命令 → 结果 → 证据文件 |
| [CONTRACT.md](CONTRACT.md) | 项目契约（接口、目录、统计口径） |

### 12.3 团队分工

| 角色 | 负责内容 |
| --- | --- |
| lead（队长） | 任务拆分、接口契约、集成、验收 |
| env-core | 环境、地图、观察、状态、测试 |
| viz-ui | pygame 渲染、手动模式、编辑器、回放 |
| rl-trainer | DQN/PPO 训练、随机图/多图环境、模型交付 |
| qa-eval | 评测框架、统计汇总、测试记录、README |

---

**一句话总结**：环境、接口、策略、训练、评测、可视化与文档全部可运行；规则策略 87.2% hidden 清洁率是上界参考，DQN 52.9% 是当前学习策略的真实水平，差距与原因均已量化记录。
