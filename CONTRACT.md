# 扫地机器人强化学习仿真与测试平台 — 开发契约（团队共享）

本文件是团队并行开发的唯一接口约定。所有成员开工前必须先完整阅读本文件。
修改接口需要先在团队消息里与 lead 确认，不能单方面改契约。

## 1. 项目目标

按《07_RL1_扫地机器人强化学习仿真与测试平台》要求，实现：

1. 可视化二维清扫地图：墙壁、地面、灰尘、充电座、清扫机器人、动态障碍；左侧实时显示地图与机器人位置，右侧显示累计回报、剩余电量、清洁率、碰撞次数、当前策略。
2. 电量与任务规则：移动耗电、清扫灰尘正回报、碰撞/无效动作惩罚、低电量返航充电。
3. Gymnasium 风格环境：reset(seed) / step(action) / render()，从 JSON 读取不同尺寸地图，相同随机种子得到相同初始地图、障碍轨迹与测试结果；观察为 5x5 局部视野 + 电量 + 已清扫比例。
4. 键盘手动模式；确认环境规则后再训练。
5. 至少一种 DQN 或 PPO 策略 + 随机策略 + 简单规则策略，三种策略走同一环境接口，禁止为某张地图写死路线。
6. 自动测试程序：多地图 × 多随机种子，统计平均回报、清洁率、碰撞次数、耗步数、返航成功率，保存可回放动画或测试日志。
7. 提高项：地图编辑器 / 可视化配置界面；不同地图尺寸与灰尘密度下的泛化实验与曲线。

## 2. 运行环境（重要）

- Python 解释器：.venv\Scripts\python.exe（Python 3.12.14），已安装 gymnasium 1.4.0、pygame 2.6.1、numpy 2.5.4、stable-baselines3 2.9.0、torch 2.14.1、pillow、matplotlib。
- 不要再用 pip 安装新包（外网下载受限，已验证的可行路径是离线 wheel）。确实需要时先发消息给 lead。
- bash 工具在本机沙箱不可用（报 EXECUTOR_UNAVAILABLE / CreateFileMapping 错误），执行命令请用 pwsh 工具。

```
& ".venv\Scripts\python.exe" -m sweeper_rl.ui.play --map data/maps/practice_01.json
```

- 运行 Python 时若需临时目录，把 $env:TMP 指到工作区内的 _tmp（沙箱下用户 Temp 目录受限）。
- 所有程序默认在仓库根目录下运行。
- 不要删除 _wheels/、.venv/、data/maps/。

## 3. 目录结构与写作用域

| 路径 | 负责人 | 说明 |
|---|---|---|
| sweeper_rl/config.py | lead（已写，勿改） | 常量：动作、格子编码、观察维度、奖励、颜色 |
| sweeper_rl/state.py | lead（已写，勿改） | EnvState / ObstacleState 数据结构 |
| sweeper_rl/policies/base.py | lead（已写，勿改） | Policy 基类 |
| sweeper_rl/policies/__init__.py | lead（已写注册表） | make_policy() |
| sweeper_rl/maps.py | env-core | 地图 JSON 读写、校验、随机生成 |
| sweeper_rl/grid.py | env-core | 网格与动态障碍移动逻辑 |
| sweeper_rl/env.py | env-core | SweeperEnv 主环境 |
| sweeper_rl/obs.py | env-core | 观察编码 |
| tests/test_env.py | env-core | 环境规则单元测试 |
| sweeper_rl/render.py | viz-ui | pygame 渲染器 |
| sweeper_rl/ui/play.py | viz-ui | 手动/策略演示界面 |
| sweeper_rl/ui/editor.py | viz-ui | 地图编辑器（提高项） |
| sweeper_rl/policies/random_policy.py | rl-trainer | 随机策略 |
| sweeper_rl/policies/rule_policy.py | rl-trainer | 规则策略 |
| sweeper_rl/policies/rl_policy.py | rl-trainer | RL 模型包装 |
| sweeper_rl/rl/*.py | rl-trainer | DQN/PPO 训练 |
| sweeper_rl/eval/*.py | qa-eval | 自动评测与统计 |
| README.md、docs/ | qa-eval | 文档与测试记录 |
| runs/ | qa-eval / rl-trainer | 模型、日志、曲线、回放 |

不要修改别人负责的文件；需要对方改东西时发团队消息。

## 4. 动作空间（Discrete(5)）

0=up, 1=down, 2=left, 3=right, 4=clean，定义见 sweeper_rl/config.py 的 ACTION_* 与 ACTION_DELTAS。
clean 清扫机器人当前所在格的灰尘。

## 5. 观察空间（Box，float32）

由 obs.py 的 encode_observation(...) 生成，维度 config.OBS_DIM：

- 5 通道 × 5×5 局部视野（以机器人为中心，越界补 out_of_bounds 通道）：wall, dust, charger, obstacle, out_of_bounds，取值 0/1。
- 7 个全局标量：battery_ratio, cleaned_ratio, dust_ratio, charger_dx, charger_dy, robot_x, robot_y（位置与相对方向归一化到 [-1,1] 或 [0,1]）。

鼓励在基线之上增加特征，但必须保持 OBS_DIM 不变或与 lead 同步后统一修改。

## 6. 环境接口

```
class SweeperEnv(gymnasium.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(self, map_spec=None, json_path=None, config=None,
                 render_mode=None, seed=None): ...
    def reset(self, seed=None, options=None) -> tuple[np.ndarray, dict]
    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]
    def render(self) -> np.ndarray | None
    def close(self) -> None
    @property
    def state(self) -> EnvState
```

step 返回的 info 至少包含：
policy_name, battery, battery_max, cleaned_ratio, dust_left, collisions, steps, need_return, returned, success, terminated_reason。

终止条件（terminated 或 truncated 其一）：
- 全部灰尘清扫完成 → terminated，success=True，给 all_cleaned 奖励；
- 电量耗尽 → terminated，负奖励；
- 达到 max_steps → truncated；
- 低电量后回到充电座并充满 → 可提前 terminated 并记 returned=True。

确定性：reset(seed=s) 后，地图（若随机生成）、灰尘布局、障碍初始位置与轨迹完全由 s 决定；两次相同 seed 的完整轨迹必须逐位相同。

## 7. 地图 JSON 格式

```
{
  "name": "practice_01",
  "width": 14, "height": 10,
  "legend": {"#": "wall", ".": "floor", "D": "dust", "C": "charger", "R": "robot", "O": "obstacle"},
  "cells": ["##############", "#.R....#.....#", "..."],
  "obstacles": [{"pos": [11, 1], "direction": [-1, 0], "speed": 1, "mode": "patrol"}],
  "battery": 100,
  "max_steps": 320
}
```

- cells 每行长度 = width，行数 = height；最外圈必须是墙。
- 必须恰好一个 R、一个 C，且至少一个 D。
- mode: patrol（往返巡逻，撞墙掉头）或 random（随机转向）。
- speed: 每步移动格数。
- 现有练习地图：data/maps/practice_01.json、practice_02.json、practice_03.json。

## 8. EnvState（渲染/评测用）

见 sweeper_rl/state.py：walls[H,W] bool、dust[H,W] bool、charger、robot、obstacles、battery、steps、collisions、total_dust、cleaned、cumulative_reward、need_return、returned_to_charger、done、policy_name，以及 cleaned_ratio 等属性。

## 9. 策略接口与注册表

```
from sweeper_rl.policies import make_policy
policy = make_policy("random" | "rule" | "dqn" | "ppo", env=env, seed=42, model_path="runs/dqn/model.zip")
policy.reset()
action = policy.act(obs, info)
```

- make_policy 定义在 sweeper_rl/policies/__init__.py，任何模块都通过它拿策略。
- 规则策略可以 attach_env(env) 使用全局地图做 BFS 规划（作为对照基线，需在 README 说明）。
- RL 策略加载 SB3 模型；模型文件路径通过 model_path 或环境变量传入。

## 10. 评测输出字段

自动评测（sweeper_rl/eval/evaluate.py）对每个（策略 × 地图 × 种子）回合统计：

policy, map, seed, episode_return, cleaned_ratio, collisions, steps, success, returned, battery_left, terminated_reason

汇总输出：均值/标准差表（Markdown + CSV + JSON），以及每个策略一段可回放 GIF 或日志。
命令行：python -m sweeper_rl.eval.evaluate --maps data/maps --policies random,rule,dqn --episodes 20 --out runs/eval

## 11. 代码规范

- 中文 docstring/注释，public 函数写 type hints。
- import 不做重活（不要 import 时建窗口/训练）。
- 训练/评测都要有最大步数与保存间隔，避免无限运行。
- 所有随机性走 numpy.random.default_rng(seed) 或 random.Random(seed)，禁止用全局随机状态。
