# Cobra Flex 4G-1R5 复核索引

[中文报告](../../../experiments/2026-12-21_cobra_flex_4G1R5.md) · [主图](outcomes.pdf) · [时序](decision.pdf) · [配对结果](paired_changes.csv) · [收据](receipt.json)

**结论：不替换 Y。** H5 标称 12 位置，保轴 9→11、完整短停 3→5；共同保轴 9 位置短停 3→3。S06 真接管通行 10→9，B06 2→2，J06 0→0。通信子组新增 +7.40 mm 失守；严格接触不合格。不以开发集替代 H5。

## 数据位置

外置盘 UUID CE54D158C9599027。本轮唯一目录 `/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_4g1r5/20261220_224640_4G1R5`。每个 stage 的 launch.json 内 cmd 是实际子进程命令，cfg 是完整输入，sources 对应 snapshots/<sha>.py；exit.json 保存起止、退出与原文件哈希。物理数据、开发示范、网络与优化器仅在外盘，旧批次只读。

|本轮相对路径|SHA-256|用途|
|---|---|---|
|frozenY/policy.pt|475482113ada85e1de72e26fcc4f222dae682fe7b5ee1b68896b2f3c946e0f3e|同期对照，保留|
|fitA/trained.pt|38ee120ea9d455d060ebb105ed0a7a4afa59334632ed60b85e9fff0e42dfe034|A 代表，B 首测前锁定|
|fitB/trained.pt|cd0a0e1832d878c9d474094bdf09bd0ae3b2298889413c9c76ba234c8a87b5fb|V0，Y 上监督纠偏|
|micro1/policy.pt|2ac08d7ab3954a4817d9d3967630a6533b0b64aa3827e5aceb6009eb037750ee|V1，B 后第 1 次 PPO，H5 唯一新策略|
|micro2/policy.pt|d4ffdf232766ca2d1efbdeb993cbfe58f0769140b68921c5fcc895d76a64159b|回退至 B 后另采样，不提名|

## 读表

- [common_panels.csv](common_panels.csv) 同 21 位置和子组开发回归；[rates.csv](rates.csv) 全部面板；[positions.csv](positions.csv) 位置；[paired_changes.csv](paired_changes.csv) 各指标四格和变化位置，单位为整数微米。restart、lost 等负指标增加代表变差。active06=自主联合，real06=真接管 S06，active_safe=真接管 S06 且 L 保轴。Y 在 VY，R5 在 V1；H1/H2 后缀 Y/R。
- [vehicles.csv](vehicles.csv) 非分叉逐车记录，含旁路、失守时序、上游支撑、首次实发、首次新反馈、轮速超限、漂移与 C。HU、proposal、limit、zero、redrive 是从 0 开始的 50 ms 拍号；confirm、first_break、loss_s 为秒。L 的 margin_mm 只用于离线；其他路面的跨线不是失守。NA 表示未发生或不可计算，不能当零。[common_prefix.csv](common_prefix.csv) 76 对沉降、首个差异报文前真值和对应接收历史相等。
- [historical_pairs.csv](historical_pairs.csv) 只读 R4 复核。新 [branches.csv](branches.csv) 包括全部覆盖，父车由 stage/parent_slot 索引外盘 vehicles.json；[diagnoses.csv](diagnoses.csv) 分开计划与交还。now=立即持续零；native=原 MOVE 一拍后持续零；p1、p3=0.12 一拍或三拍后持续零；s/m/go=STOP/0.12/1 单拍后交还。passed_prefix=False 不进入训练。受控轨迹不能计入自主验收。
- [models.csv](models.csv)、[learning.csv](learning.csv)、[sources.csv](sources.csv) 实际继承、梯度、样本与位置。fitA/fitB 的 *_choices 只列分级决策，*_preferences 记录有序比较与屏蔽原因，*_distance 为持续计划实测及样本内回归；整数 sample/chosen/alternative/source 索引相应外盘 fit*/sources.json。完整监督逐项输出为 learning.json，PPO 批次更新为 micro*/batch_00/update.json，纯策略为 pure_00。
- 图源为 [figure_outcomes.csv](figure_outcomes.csv) 和 [figure_decision.csv](figure_decision.csv)，时序图第 4 行实发指令比例，已量化轮速在 wire，端点原信号用于评分；横轴按各车实际结束时间，不补尾。图中预测与真实不混用。
- [launch_index.csv](launch_index.csv) 包括失败启动；[replay.csv](replay.csv) 中 recomputed 为完整端点复算车数，其余检查逐拍策略链。结果为确定性开发与闭环观测，不是独立随机成功率。

## 启动与只读复算

从仓库根目录用原 Python。下列复算不启动 Isaac Sim，不重新生成权重，也不重开会话：

```bash
/home/chja/miniconda3/envs/env_isaaclab/bin/python -B agent/results/cobra_flex/20261220_224640_4G1R5/review.py --all-hashes --replay
```

检查分组、动作与物理前缀、候选哈希、V5、回载和 H5 逐拍复算及 1614 个清单文件。去掉两个长选项可仅检查配对表与前缀。实际执行链（记录用途，绝不向封存 ID 重发）：

```bash
export COBRA_R5_ID=20261220_224640_4G1R5
PY=/home/chja/miniconda3/envs/env_isaaclab/bin/python
"$PY" -B scripts/user/run_cobra_r5.py prepare 1797778000 609158.557638 "/home/chja/Downloads/CobraFlex_4G-1R5_保轴与停车保持分开训练_Codex完整指令.md"
"$PY" -B scripts/user/run_cobra_r5.py status
"$PY" -B scripts/user/run_cobra_r5.py STAGE '<launch.json 中的 cfg 对象>'
"$PY" -B scripts/user/seal_cobra_r5.py roundA fitA/trained.pt
"$PY" -B scripts/user/seal_cobra_r5.py candidates fitB/trained.pt micro1/policy.pt
"$PY" -B scripts/user/seal_cobra_r5.py winner VY V0 V1
"$PY" -B scripts/user/seal_cobra_r5.py reload anchor1 reload5
"$PY" -B scripts/user/report_cobra_r5.py
"$PY" -B scripts/user/plot_cobra_r5.py
```

按 launch_index 的实际顺序穿插封存，roundA 在 baseB 前，candidates 在 VY 前，winner 在 reload5 前，reload 在 H1Y 前。由监督器按需启动 ./isaaclab.sh -p scripts/user/sim_cobra_r5.py --headless --out <阶段目录>。不能绕过活动会话、分组和 240 s 租约；本次 ID 已关闭，未来复跑需另行授权、新起点和独立登记。R3、R4 引擎及评分源码保持原样，R5 绑定仅限进程内。

## 工程例外与封存

1. 离线初检曾将布尔 stop 当作概率，已改为核对 proposal 的原始 logit 和均值。首次 firstB 被开跑前的保守空间预检拒绝，未启动；B 组已有 1500 拍满长记录，按实测逻辑大小 55.095 MiB 采用原 58 MiB 满长预留路径。未扩大磁盘上限。
2. repairY 在租约到期后以 -15 退出，无完整结果。保留原目录；repairY2 用同一模型、原 41 个槽位和原动作重做缺失批次（仅批次标识改变）。Omniverse 有 UsdPreviewSurface.mdl 提示；物理和材质另有 runtime、filters 和各 audit 的 geometry.json 核验。
3. 原收尾器对失败批次报告哈希不符。仅该批次退出后的 console.log 与 kit.log 分别追加 54 和 88 字节，原始前缀与退出回执完全匹配。保留原回执、文件和原封存代码；本目录 close_reviewed.py 仅在收尾执行，逐字节限定追加段、原哈希、-15 与无车辆结果，其他文件照常检查。receipt.json 记录两段差异，最终 manifest 按完整文件复核，不得重开。封存后 lease 不存在，active=null，锁可独占获取，受管进程全部结束。
