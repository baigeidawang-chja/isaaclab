# Cobra Flex 4G-1R6 | 20261221_101620_4G1R6

[中文实验报告](../../../experiments/2026-12-21_cobra_flex_4G1R6.md) · [逐位置](positions.csv) · [同位得失](paired_changes.csv) · [关闭凭据](receipt.json)

**在 V6 停止。** 监督 B 是唯一提名，不是通过的 R6。V6 标称新增长带复驱，联合短停由 2 降为 1；未准入，H6、获胜模型回载、R5 同位独立比较均未运行。Y 仍为主参照。不要将文件夹中的开发成绩称为盲测。

## 数据索引

外盘只读复核根目录：`/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_4g1r6/20261221_101620_4G1R6`。以下相对原始文件路径均从该根开始；R5 的 fixedY 为同盘 `cobra_flex_4g1r5/20261220_224640_4G1R5/fixedY`。um 为有符号起点偏移微米，时刻为任务秒，j/k 从 0 数；NA 是不适用或缺测，不是 0。

- `preregistration.json`：原始指令摘要哈希、环境与 Git 状态、32 个新位置和 5 个固定开发位置、槽位、历史排除集合、几何、输入及初始源码清单。H6 位置仅登记。原文备份见外盘 task.md。supplement.json 为唯一补样清单。
- `launch_index.csv`：30 个受管阶段、子进程实际 argv、起止、秒数、退出码、原始配置和日志路径。每阶段 `launch.json` 还记录准确 cfg 和当次脚本哈希；依文件映射在 `snapshots/<sha>.py` 查当时版本。配置中 cases 按槽位，不是训练标签。独立绘图、封存和导出命令见下。lease 是过程文件，已撤销。
- `vehicles.csv`：732 条本轮确定性/分叉记录 + 25 条固定 Y 复用。每行按 stage、slot 找 `vehicles.json` 和对应 record.path；micro1 确定性复跑在 pure_00/ 下，随机采样另存 batch_00/update.json，不混在验收中。fork 中的 twin 也不计自主。原始记录有 385 条可逐物理端点复算，其余为开发精简记录。replay.csv 是接收、网络及发包复算，C_pre/C_post 按第一保护派发，旁路另列。
- `positions.csv`、`rates.csv`、`paired_changes.csv`：分别按同一面板、模型、时序格、起点配对。phase_set 是开发/选模，clock 是 nominal / phase / delay / joint。joint 列是同位自主联合，非通信格。safe 为有效保轴，stop 为完整短停；shared_hold 分母限两模型均保轴。restart/lost/false 为代价型，gain 表示新增坏例。S06_active 表示通过且已接管并真实量化降速。数据按完整路面条件计数，通信不是新增起点。
- `branches.csv`、`legacy_branches.csv`、`legacy_excluded.csv`：实际覆盖、交还、前缀资格、原续控权重或摘要。prefix.csv 中 first_wire 是首次不同实发拍，physical_difference 为首次累计物理指纹分歧的控制边界，跨通信不比较接收。它与同批干预车对原始双生父车的动作前逐字段 checks 不同。
- `entry_release.csv`：围绕首停、恢复或失守提取各自真实历史，proposed 与 applied 分别为 j 提案和 j+1 实际采用比例，wire 为后者对应轮速 rad/s。受控车的前者可能被替换。确认后超限和净位移在 vehicles.csv；未确认不补零。
- `learning.csv`、`choices.csv`、`comparisons.csv`、`sources.csv`：分项梯度及在同一输入上预测发包变化、关键监督、分叉比较、来源与原轨迹哈希。按 fit、sample/idx 关联，实际闭环看车辆表。完整掩码统计和逐步优化轨迹见 fitA、fitB 的 done.json。ppo.csv 是唯一一次更新的两个 epoch。
- `roundA.json`、`development.json`、`micro.json`、`candidates.json`、`winner.json`、`models.csv`：决策链、模型路径和 SHA-256。B 额外使用小型局部 MOVE 读出，加载请用 `policy_cobra_r6.load_net`，不是单独用旧 R3 加载器。
- `outcomes` 和 `decision` 各有 PNG 和矢量 PDF，源表 figure_outcomes.csv、figure_decision.csv。时序表 t 为当前控制拍，proposal 属于该拍；wire 属于该拍实际下发，来自上一拍，k 字段存产生该实发的 issued 索引，旁路为 -1。图不用于替代端点评分。

## 只读复核

仓库根目录，使用本机原环境和原数据挂载。不启动 Isaac Sim 或续租，不需要再次训练。

```bash
export COBRA_R6_ID=20261221_101620_4G1R6
PY=/home/chja/miniconda3/envs/env_isaaclab/bin/python
"$PY" -B scripts/user/verify_cobra_4g1r6_review.py
```

核对 manifest、输入、分组排除、训练预算、全部 56 条 V6 原始端点及冻结评判。封存时固定的脚本若已经变化，需在独立副本按候选代码哈希复原，不覆盖现工作区。切勿对已关闭 ID 再调用 prepare 或仿真。实际一次性调用顺序如下，**仅作日志**：

```text
run_cobra_r6.py prepare 1797819380 650538.557638 "/home/chja/Downloads/CobraFlex_4G-1R6_长带停车保持与短带自主通行_Codex完整指令.md"
run_cobra_r6.py <stage> '<launch.json 的 cfg 原文>'  # 顺序见 launch_index；每次独占锁，人工检查 status
seal_cobra_r6.py roundA fitA/trained.pt             # auditSA 后
seal_cobra_r6.py development                        # auditSB 后
seal_cobra_r6.py micro                              # auditP 后
seal_cobra_r6.py candidates fitB/trained.pt         # auditAnchor 后
seal_cobra_r6.py winner VY V0                       # auditV 后
export_cobra_4g1r6_review.py
plot_cobra_r6.py V6 Y B
finalize_cobra_r6.py
```

导出预检发现旧 summarize 未返回单列 est。封存后只加读取适配器，逐车断言 x 后 8 维与 est 完全一致，不改评分或选模；见 export.json。该适配器及关闭后核查脚本独立于封存的训练和评分代码。无异常退出、无重训或重跑。完整 SHA 清单见外盘 manifest.json，关闭时锁已释放。
