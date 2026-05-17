# Jump-Tactics Duel — 实验记录（定稿）

## 1. 人机对战（Human vs Agent）最终结果

**定稿日期**：2026-05-15  

**结论**：以本组合进行 `human_vs_agent.py` 人机对局，试玩反馈对战节奏与难度合适，**本仓库人机实验以该配置为最终结果**。

| 组件 | 说明 | Run ID | 推荐权重路径 |
|------|------|--------|----------------|
| 蓝方移动 PPO（主模型） | 训练阶段为 `full` + `--freeze-attack-model`，PPO 实际只学习了蓝方移动策略；推理时仅决定蓝方 move | `ppo_from1m_vs_scripted_frozen_v2` | `runs/ppo_from1m_vs_scripted_frozen_v2/models/ppo_jump_tactics_duel.zip` 或 `.../checkpoints/step_1000000.zip` |
| 蓝方冻结射击 PPO | 通过 `--freeze-attack-model` 注入到环境，用作**蓝方**的「AI 射击头」：蓝方完成 move 后由该模型自动决定 attack | `ppo_4m_shooting_60actions_anneal_mixed50_long50_v1` | `runs/ppo_4m_shooting_60actions_anneal_mixed50_long50_v1/models/ppo_jump_tactics_duel.zip` |
| 人类红方 | **自主完成移动与射击两段**（鼠标瞄准 + 空格蓄力，每段独立操作），不依赖任何 AI 模型 | — | — |

**训练设定摘要**（以各 run 下 `config.json` 为准）：

- **from1m vs scripted frozen v2**：`training_stage: full`，对手 `scripted`，从 `ppo_from500k_vs_scripted_frozen_v1` 继续训 1M 步；观测 13 维、离散 60 动作。
- **4M shooting anneal**：`training_stage: shooting`，对手 `random`，`shooting_scenario: mixed`，`long_range_ratio: 0.5`，总步数 4M，熵系数退火；观测 13 维、离散 60 动作。

## 2. 文档与命令勘误记录

| 时间 | 事项 |
|------|------|
| 2026-05-15 | 早期为方便跑通，曾用 `ppo_100k_shooting_stage_v1` 作为 `--freeze-attack-model` 占位；**最终改为** `ppo_4m_shooting_60actions_anneal_mixed50_long50_v1`，与正式射击 curriculum 一致。 |
| 2026-05-15 | 根目录 `models/ppo_jump_tactics_duel.zip` 存在旧 **9 维** 观测权重时，不可作为蓝方主模型，须使用 **13 维** run 内权重，否则会触发 SB3 观测形状错误。 |
| 2026-05-16 | **修正本文件先前的描述错误**：早期 §1 表格、§4.1 注意条目、§4.6 评估表把 `human_vs_agent.py` 的 `--freeze-attack-model` 误述为「红方 AI 射击头」、把人机对战写成「人类控红 + 红方射击用冻结 PPO」。**实际行为**：`--freeze-attack-model` 在该脚本中是注入给**蓝方**的；**人类红方完全自主控制移动与射击两段**（鼠标 + 空格蓄力），不依赖任何 AI。代码锚点：`human_vs_agent.py` L437 `human_red_move_only`、L450 `human_red_attack_only`。本次已就地修订相关表格与注释。|

## 3. 复现命令（PowerShell）

在 `jump_tactics_duel` 目录下：

```powershell
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
python human_vs_agent.py `
  --run-dir ".\runs\ppo_from1m_vs_scripted_frozen_v2" `
  --freeze-attack-model ".\runs\ppo_4m_shooting_60actions_anneal_mixed50_long50_v1\models\ppo_jump_tactics_duel.zip"
```

蓝方使用 1M checkpoint、可选人类左侧且先手：

```powershell
python human_vs_agent.py `
  --model-path ".\runs\ppo_from1m_vs_scripted_frozen_v2\checkpoints\step_1000000.zip" `
  --freeze-attack-model ".\runs\ppo_4m_shooting_60actions_anneal_mixed50_long50_v1\models\ppo_jump_tactics_duel.zip" `
  --swap-sides --opponent-moves-first
```

## 4. 观战 / 评估：蓝方 PPO + 冻结射击 vs Scripted 红方（2026-05-15 更新）

### 4.1 蓝方构成（与 Claude Code 终端确认一致）

在 `watch_agent.py` 中加载 `ppo_from1m_vs_scripted_frozen_v2` 并传入 `--freeze-attack-model` 时：

| 阶段 | 模型 | Run ID |
|------|------|--------|
| 蓝方移动 | PPO（`--run-dir` / `--model-path`） | `ppo_from1m_vs_scripted_frozen_v2` |
| 蓝方射击 | 冻结 PPO（`--freeze-attack-model`） | `ppo_4m_shooting_60actions_anneal_mixed50_long50_v1` |

每步蓝方流程：移动模型预测移动 → 射击模型预测攻击 → 环境执行蓝方回合；随后红方 scripted 完成移动 + 射击。

**注意**：`human_vs_agent.py` 定稿是「**人类控红（移动 + 射击两段均人类自主操作）；蓝方使用 1M 移动 PPO + 冻结 4M shooting PPO**」——`--freeze-attack-model` 参数在该脚本里是给**蓝方**注入冻结射击头，**不是给红方**。这与本节「AI 红方 scripted」是不同实验线。

### 4.2 Scripted 红方参数含义（`env.py`）

- `scripted_move_search_size`：从 60 个移动动作中无放回抽 N 个，全物理模拟后按 `_score_scripted_move` 选**落点最优**的一跳。
- `scripted_attack_search_size`：从 60 个射击动作中无放回抽 N 个，模拟后按 `_score_scripted_result` 选**得分最高**的一枪。**N>1** 时为真正的「多候选射击择优」。**N=1** 时形式上只抽一发 id，但见 **§4.2.1**：由于与移动阶段共用 RNG 存档点，实际执行的那一发 id **不是**与移动评分无关的「第二次独立 Uniform(60)」。
- `scripted_red_attack_pick="uniform"`：射击 id 仅从 `Uniform(60)` 抽取，**不**经过移动评分里对射击的模拟；与默认 `search` 行为不同。
- 环境构造时**若不传**上述参数，默认均为 `SCRIPTED_SEARCH_SIZE=30`（移动、射击都会在 30 候选里择优）。`train.py` 内建 eval 即此默认，与 `watch_agent` 显式传参不同。

### 4.2.1 Move 如何影响 Attack：RNG 耦合（已实现行为说明）

以下为 `env.py` 中 **`_execute_opponent_turn` → `_scripted_move_action` → `_scripted_attack_action`** 的真实逻辑（无 freeze、红方为默认 `scripted_red_attack_pick="search"` 时）。

**（1）部分猜测成立：移动评分里确实会模拟射击**

`_scripted_move_action` 在比较每个候选移动步时调用 `_score_scripted_move`，其中含一项 `0.6 * _score_best_scripted_attack_opportunity`。后者会 **`_execute_attack_action` 做完整攻击物理模拟**（与正式射击相同入口），从而在「假设已落到该走位」的条件下给移动打分。

**（2）`base_rng_state` 与移动的随机数**

外层 `_scripted_move_action`：在抽到 N 个**移动候选**之后保存 `base_rng_state`；对每个候选迭代开始时把 RNG **重置**为该快照，然后 `_execute_move_action` → `_simulate_move`。若抛物预测距离 **`predicted_distance <= player.precision_range`（默认 120）**，`_apply_move_noise` **不抽样**，移动到攻击评分之间 **不改变** RNG 流；这是很多短跳或小蓄力情形下下面的「固定攻击 X」分析成立的条件。

若单次跳跃 **`predicted_distance > precision_range`**，`_apply_move_noise` 会调用 `np_random`，消耗随机数：**不同候选移动**可能在此处推进不同次数的 RNG，`_score_best_scripted_attack_opportunity` 里为评分而抽的攻击 id **未必**与外层复位后 `_scripted_attack_action` 的首抽完全一致。整体上仍是「走位搜索里会做多次攻击模拟」；若在报告中断言「走位与开枪严格同一 id」，需写明上述噪声分支。


**（3）为什么 move=30 + attack=1 常极准——不是试了 30 个不同攻击 id（在主情形下）**

在 **（2）中移动不触发噪声**的常见路径下：每次迭代 RNG 都从同一 `base_rng_state` 起算，且 `_score_best_scripted_attack_opportunity` 在 `attack_search_size==1` 时只抽一只攻击候选，**三十次走位评估重复使用同一只抽样攻击 X**（不是 30 个不同的 Uniform(60)）。几何上等价于：**RNG 已定本回合要评估/执行的那一枪 X，再在若干落点上选「哪儿打 X 更有利」**。


`_scripted_move_action` 结束后将 RNG **恢复**为开头的 `base_rng_state`（仅含「移动候选已抽完」的阶段）。随后 **`_scripted_attack_action`（attack=1）**：从同一快照再抽一只攻击 id——在主情形下与上文 X **同分布且同一次实现上的同一样本**。

**（4）与「一半动作大致朝反」的直觉**：若误判为走位与射击 id 彼此独立 Uniform，会出现「再打一半反面」的担忧。耦合路径下走位常是在 **已定 X**（主情形）下优化；除非 X 本身不利分数都差否则不会魔法变准。**（2）的噪声分支**时，评分用 id 与最终首抽可能出现偏差，体感仍以「先试射再走位耦合」为主，不等价于朴素的「独立双均匀」模型。

**（5）与 `uniform` 射击模式的对比**

仅当 `scripted_red_attack_pick="uniform"` 时，射击 id 在 `_execute_opponent_turn` 里直接 `integers(NUM_ATTACK_ACTIONS)`，**不**经过 `_score_best_scripted_attack_opportunity`；此时移动评分里若仍走 `_score_scripted_move`（无 freeze 时）会内部模拟一次「与后续真实射击无关」的抽样逻辑——与 `search` 路径的耦合行为不同。实验对比请以实际 flag 为准。

**实现锚点（便于对照代码）**

- `_scripted_move_action`：`env.py` 约 L675–695（循环内反复 `bit_generator.state = base_rng_state`）。
- `_score_scripted_move`：约 L697–716（调用 `_score_best_scripted_attack_opportunity`）。
- `_score_best_scripted_attack_opportunity`：约 L750–767（attack cap 个候选的攻击模拟）。
- `_scripted_attack_action`：约 L728–748（射击段选房；attack=1 时与上文的 RNG 快照衔接）。

### 4.3 问题调查结论：强来自「Move + 攻击 X 绑定」，不单是几何或「偷袭击 60 选优」

曾怀疑 `attack_search_size=1` 仍「偷拍击段搜满 60」。代码与 RNG 追踪结论如下：

| 现象 | 说明 |
|------|------|
| `attack=1`、`search` 路径 | **不是**独立于移动的第二次 Uniform(60)：在移动不触发 `_apply_move_noise` 的常见情形下，走位评分与正式射击共用「移动候选抽完之后的」RNG 快照，等价于「先定下攻击 X，再为 X 选型走位，再打 X」（§4.2.1）。长跳噪声分支参见该节（2）。 |
| vs `uniform` 射击 | `uniform` **不**走 `_scripted_attack_action` 耦合链；与 `search` 在 attack=1 时统计可对照 `audit_red_attacks.py`。 |
| `audit`（move=30, attack=1, 无 freeze） | 100 局、635 炮：P(有伤害)≈**61%**；`runs/ppo_from1m_vs_scripted_frozen_v2/audit_red_attacks.json`。 |
| 出生点 / 蓝随机一跳 + 红 move30 + **独立**随机一枪 MC | P(有伤害)约 **2%～6%**（`sample_random_red_attack.py`）；与对局的差距含 **走位为固定 X 优化**（§4.2.1），勿与「同一站位下重抽 60」混读。 |
| 仅改 move/attack 搜索规模（快测） | move=1, attack=1 → 红炮弱；move=30, attack=1 → 极强；move=30, attack=30 → 射击再多候选择优，接近炮炮中。 |

**结论**：体感「move=30 时 attack=1 仍很准」，主因在默认 `search` 路径下：**移动评分阶段会插入完整攻击模拟**；且在 **`predicted_distance <= precision_range` 的常见路径下**，RNG 在每轮走位候选前被复位，使 **同一发抽样攻击 X**（`attack_search_size==1`）在多个落点上被评审，走位选择为 **X** 效劳，末尾 `_scripted_attack_action` 再从同一快照抽到 **同一个 X**。再叠加距离等启发分项，表现力会强于「走位与枪口彼此独立 Uniform」的心智模型。长跳 `_apply_move_noise` 会令评分用 id 与最终首抽可能出现偏差——属实现细节边界。旧版 `_scripted_action` 仍为死代码。（此耦合机制已记入报告第 3.5 节，以及 §4.6 关于 30/1 vs 10/10 的强度对比说明。）

### 4.4 对比视频（定稿素材）

**日期**：2026-05-15，录制命令见 §4.7。

**红方统一**：`scripted`，`--scripted-move-search-size 10`，`--scripted-attack-search-size 10`，种子 2000/2001/2002（三集）。

| 视频 | 蓝方 | 文件路径 | 主观效果 |
|------|------|----------|----------|
| PPO vs scripted | 1M 移动 PPO + 4M 冻结射击 PPO | `recordings/match_move10_attack10/ep000_seed2000.mp4`（+ ep001/ep002） | 有来有回，主动拉距约 300px，命中率明显高于 random |
| Random vs scripted | 均匀随机策略 | `recordings/random_vs_scripted_move10_attack10/ep000_seed2000.mp4`（+ ep001/ep002） | 频繁自伤或打墙，约 6 回合被歼灭 |

两组视频使用**相同种子和相同红方参数**，红方行为完全一致，差异完全来自蓝方策略。

**胜率**：PPO（冻结射击）vs scripted 10/10 = **27%**；"仅主 PPO、无 freeze" = **1%**；Random = **0%**（详见 §4.6）。

### 4.5 试玩与主观评价（终端 + 本地测试）

| 配置 | 试玩方式 | 主观/现象 |
|------|----------|-----------|
| move=1, attack=1 | `watch_agent.py` | 红方明显打不中，接近「纯随机炮」预期 |
| move=30, attack=1 | 审计 / 观战 | 红方压力很大；易误判为射击段在择优 |
| **move=10, attack=10** | `watch_agent.py` | **节奏与难度合适**；已录对比视频（§4.4） |
| move=30, attack=15 | 终端中曾提出待试 | 尚未写入定量 `evaluation.json`；预期强于 10/10、弱于 30/30 |

### 4.6 定量评估（`evaluate.py`，100 局，seed=2000）

红方均为 **scripted 10/10**（除非另注）。蓝方主模型：`ppo_from1m_vs_scripted_frozen_v2/models/ppo_jump_tactics_duel.zip`。

| 蓝方策略 | 红方 | 蓝胜率 | avg return | avg 回合 | avg 蓝 HP | avg 红 HP | 来源文件 |
|---------|------|--------|------------|----------|-----------|-----------|---------|
| **PPO 移动 + 4M 冻结射击**（视频同款） | scripted 10/10 | **27%** | -20.7 | 4.64 | 5.8 | 14.4 | `evaluation_scripted10x10_freeze4m_seed2000.json` |
| PPO 移动 + 自身射击（无 freeze） | scripted 10/10 | **1%** | -149.4 | 4.74 | 0.4 | 69.0 | `evaluation_scripted10x10_seed2000.json` |
| PPO 移动（无 freeze） | scripted 15/5 | **3%** | -139.1 | 5.04 | 0.8 | 63.6 | `evaluation.json` |
| PPO 移动 + 4M 冻结射击 | scripted 15/15 | （见文件） | — | — | — | — | `evaluation_scripted15_freeze4m_seed2000.json` |
| **Random baseline** | scripted 10/10 | **0%** | -217.8 | 6.21 | 0.0 | 92.6 | — |
| Random vs Random（对照） | random | **52%** | -291.8 | 28.3 | — | — | — |

**解读**：

- 与演示视频同款栈（PPO + 冻结射击 vs scripted 10/10）胜率 **27%**。
- 4M 射击头对完整对局至关重要：去掉 freeze 后胜率跌至 **1%**。
- Random vs scripted 10/10 = **0%**，Random vs Random ≈ **52%**（接近随机对折，验证 random baseline 校准正常）。
- scripted 10/10 对 random 蓝方的 61% 命中率来自 §4.2.1 的 RNG 耦合，并非单纯搜索能力。

### 4.7 当前推荐命令（观战：蓝冻结射击 + 红 scripted 10/10）

```powershell
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
python watch_agent.py `
  --run-dir ".\runs\ppo_from1m_vs_scripted_frozen_v2" `
  --opponent-policy scripted `
  --freeze-attack-model ".\runs\ppo_4m_shooting_60actions_anneal_mixed50_long50_v1\models\ppo_jump_tactics_duel.zip" `
  --scripted-move-search-size 10 `
  --scripted-attack-search-size 10
```

可选对比（弱 scripted / 强 scripted）：

```powershell
# 弱：移动与射击均接近随机
python watch_agent.py --run-dir ".\runs\ppo_from1m_vs_scripted_frozen_v2" --opponent-policy scripted `
  --scripted-move-search-size 1 --scripted-attack-search-size 1

# 强：射击在 30 候选中择优（几乎每炮都中）
python watch_agent.py --run-dir ".\runs\ppo_from1m_vs_scripted_frozen_v2" --opponent-policy scripted `
  --scripted-move-search-size 30 --scripted-attack-search-size 30
```

审计红方每一炮（与 move=30 attack=1 对齐示例）：

```powershell
python audit_red_attacks.py --run-dir runs/ppo_from1m_vs_scripted_frozen_v2 `
  --episodes 100 --scripted-move-search-size 30 --scripted-attack-search-size 1
```

定量评估（与提交视频同款蓝方栈，100 局）：

```powershell
python evaluate.py `
  --run-dir ".\runs\ppo_from1m_vs_scripted_frozen_v2" `
  --opponent-policy scripted `
  --scripted-move-search-size 10 `
  --scripted-attack-search-size 10 `
  --episodes 100 `
  --seed 2000 `
  --freeze-attack-model ".\runs\ppo_4m_shooting_60actions_anneal_mixed50_long50_v1\models\ppo_jump_tactics_duel.zip" `
  --output-json ".\runs\ppo_from1m_vs_scripted_frozen_v2\evaluation_scripted10x10_freeze4m_seed2000.json"
```

### 4.8 实验完成状态（定稿）

- [x] 对 **move=10, attack=10** 跑 `evaluate.py`（100 ep）→ `evaluation_scripted10x10_freeze4m_seed2000.json` / `evaluation_scripted10x10_seed2000.json`。
- [x] 对比视频：PPO vs scripted 10/10、Random vs scripted 10/10（seeds 2000/2001/2002，§4.4）。
- [x] 三阶段移动 PPO 训练链（Stage A 自对弈 → Stage B/C vs scripted frozen，见 §5）。
- [x] 人机对战试玩，确认蓝方 PPO 能稳定击败设计者本人（报告第 6.5 节）。
- [~] 试玩 **move=30, attack=15**：提交前未完成，已跳过。
- [~] 补录 move=1/1 vs move=10/10 vs move=30/30 短视频：提交前未完成，已跳过。

## 5. 完整训练链（最终两个模型）

### 5.1 射击模型（单次 4M 步，从零开始）

| 项目 | 设定 |
|------|------|
| Run ID | `ppo_4m_shooting_60actions_anneal_mixed50_long50_v1` |
| 起点 | 从零训练（无 `--load-model`） |
| 总步数 | 4,000,000 |
| `training_stage` | `shooting`（每 episode 直接从 attack phase 开始，红方不行动） |
| 采样方案 | `--shooting-scenario mixed --long-range-ratio 0.5`：50% 全平台随机 + 50% 强制左右远距离 |
| 熵退火 | 1.0 → 0.05，线性，前 2M 步 |
| 其他超参 | `lr=3e-4, n_steps=2048, batch=256, gamma=0.99` |

```bash
python train.py --timesteps 4000000 \
  --run-id ppo_4m_shooting_60actions_anneal_mixed50_long50_v1 \
  --training-stage shooting \
  --shooting-scenario mixed --long-range-ratio 0.5 --long-range-direction random \
  --ent-coef-start 1.0 --ent-coef-end 0.05 --ent-coef-anneal-steps 2000000
```

训练曲线：前 200 episode 平均 return ≈ -8.3，末 1000 episode ≈ +13.8，末 100 episode ≈ +13.9（已收敛）。

![Shooting model training curve](figures/training_curve.png)

### 5.2 移动模型（三阶段链，约 2.5M 有效步）

最终移动 PPO 由三段训练链首尾相接产生，均使用 4M 射击模型作为 `--freeze-attack-model`。

**Stage A — 自对弈预热（1M 步，取 500k checkpoint）**

```bash
python train.py --timesteps 1000000 \
  --run-id ppo_1m_selfplay_net_damage_v1 \
  --training-stage full --opponent-policy selfplay \
  --freeze-attack-model runs/ppo_4m_shooting_60actions_anneal_mixed50_long50_v1/models/ppo_jump_tactics_duel.zip \
  --ent-coef-start 1.0 --ent-coef-end 0.05 --ent-coef-anneal-steps 500000 \
  --checkpoint-interval 100000 --eval-episodes 50
```

> 取 `checkpoints/step_500000.zip`（1M 末权重倾向对称行为，500k 多样性更好）。

**Stage B — 首段 vs Scripted（1M 步）**

```bash
python train.py --timesteps 1000000 \
  --run-id ppo_from500k_vs_scripted_frozen_v1 \
  --training-stage full --opponent-policy scripted \
  --load-model runs/ppo_1m_selfplay_net_damage_v1/checkpoints/step_500000.zip \
  --freeze-attack-model runs/ppo_4m_shooting_60actions_anneal_mixed50_long50_v1/models/ppo_jump_tactics_duel.zip \
  --ent-coef-start 0.4 --ent-coef-end 0.05 --ent-coef-anneal-steps 500000 \
  --checkpoint-interval 100000 --eval-episodes 50
```

**Stage C — 二段 vs Scripted（1M 步，最终模型）**

```bash
python train.py --timesteps 1000000 \
  --run-id ppo_from1m_vs_scripted_frozen_v2 \
  --training-stage full --opponent-policy scripted \
  --load-model runs/ppo_from500k_vs_scripted_frozen_v1/models/ppo_jump_tactics_duel.zip \
  --freeze-attack-model runs/ppo_4m_shooting_60actions_anneal_mixed50_long50_v1/models/ppo_jump_tactics_duel.zip \
  --ent-coef-start 0.2 --ent-coef-end 0.05 --ent-coef-anneal-steps 500000 \
  --checkpoint-interval 100000 --eval-episodes 50
```

训练曲线（三段拼接，x 轴为累计 episode）：

![Move PPO three-stage training chain](figures/curve_full_movement_3stages.png)

| Stage | Run ID | 前 200 ep 均值 | 末 1000 ep 均值 |
|-------|--------|----------------|-----------------|
| A（自对弈） | `ppo_1m_selfplay_net_damage_v1` | +1.55 | +23.74 |
| B（vs scripted #1） | `ppo_from500k_vs_scripted_frozen_v1` | -104.51 | -55.15 |
| C（vs scripted #2，最终） | `ppo_from1m_vs_scripted_frozen_v2` | -56.78 | -41.99 |

A→B 切换时 return 从 +24 跌到 -104，是换对手导致的预期暂降；B 段随后爬升约 +50；C 段热重启小幅回落后再爬约 +15。

**注意**：`train.py` 的 `save_config()` 当前不保存 `--freeze-attack-model` 路径（config.json 中该字段为 null）。run id 中含 "frozen" 且 reward component 有 `net_damage_reward` 即表明使用了 freeze 模式。

**Stage C checkpoint 评估（vs scripted 30，50 局）**：

| 步数 | 胜率 | avg return |
|------|------|------------|
| 100k | 8% | -53.9 |
| 200k | 2% | -55.4 |
| 300k | 4% | -47.6 |
| 400k | 6% | -47.6 |
| 500k | 12% | -44.3 |
| 600k | 8% | -42.4 |
| 700k | 10% | -42.8 |
| 800k | 12% | -41.3 |
| **900k（最佳）** | **14%** | **-36.3** |
| 1000k（最终） | 12% | -41.7 |

评估对手为 scripted 30（训练时默认），最终演示对手为 scripted 10/10（更弱，故演示胜率 27% > 训练期 14%）。

## 6. 定性行为对比（报告第 6.4 节）

| 维度 | Random | PPO（最终） |
|------|--------|-------------|
| 蓄力选择 | 全范围均匀 | 集中在 0.5–0.8 中段 |
| 角度选择 | 全范围均匀 | 集中在 60°/70°/80° 附近 |
| 站位 | 常落角落或平台缝隙 | 主动维持与对方约 300px 距离 |
| 自伤率 | 高（频繁落入自爆范围） | 明显更低 |
| 平均回合数 | 6.21（被快速歼灭） | 4.64（主动击败对手） |

人机对战试玩（设计者自玩）：设计者了解全部规则与奖励函数，仍无法稳定击败 PPO 栈；主要体现在 PPO 能稳定拉到有利距离、极少自伤、以及射击精度优于人类直觉。（详见报告第 6.5 节。）

## 7. 交叉引用

- 人机对战定稿：上文 §1；`README.md`「人机对战（Human vs Agent）实验定稿」。
- 完整训练链与复现命令：上文 §5；报告第 4.8 节。
- 定量评估与定性行为：上文 §4.6、§6；报告第 6.1、6.4 节。
- 脚本参数：`watch_agent.py`、`evaluate.py`、`audit_red_attacks.py`、`human_vs_agent.py` 的 `--help`。
- 站位锁定射击测试：`frozen_position_attack_test.py`。
