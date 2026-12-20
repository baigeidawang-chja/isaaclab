# 4G-1R4 审阅包 · 20261220_151149_4G1R4

[中文实验记录](../../../experiments/2026-12-20_cobra_flex_4G1R4.md)。本目录是轻量索引，不含权重或训练集。V4 无候选合格，R4 为预登记回退排序选出的唯一**诊断**候选，不替换 Y。H4 新增 3 次完整短停、丢失 1 次，但多失守 4 个位置并损失 1 次 S06；不是整体提高。

## 先看什么

- [同起点变化](paired_changes.csv)：nominal 为 12 个位置，communication 是其中 4 个的通信复核，不是另外 4 次独立抽样。gain 是仅 R4 成功，drop 是仅 Y 成功；restart 是不利事件，不能作成功理解。
- [图一](outcomes.png) / [PDF](outcomes.pdf) / [源表](outcomes.csv)，[图二](decision.png) / [PDF](decision.pdf) / [源表](clock.csv)。图二只展示 5.00 到 9.90 s，竖虚线为长带首次失守，横零线不是在线阈值；短带穿越入口后后轮余距自然为负。保持和通行评分以整窗为准。
- [分母与行为](rates.csv)：VY、V0、V1 只供选模；reload4 是开发锚；H1、H2 是分批明细；nominal 与 communication 已合批，不能和明细重复相加。出口、恢复时间均值只对有该事件的记录计算，另列 n。C 是通过的车数，J06 还是要求行为联合。
- [逐车](cars.csv)、[逐对](pairs.csv)、[逐对展开](pair_events.csv)、[事件与失守前六拍](failure_clock.csv)。车辆主键为 (stage,slot)，同位置按 (um,phase,delay) 配对。um 为沿坡微米。每个 L 可与三种短带配对，计车只算一次。V4、回载、H4 标称和通信的车不能混算。表中 NA 不是零。
- [开发回归](common_panels.csv)：A13 = fixed+A，B13 = fixed+B，additional13 = fixed+A，all21 = fixed+A+B，均为标称。L 列是完整短停；fixed 是历史已开放的 5 个开发位置。单批拆分见 [dev_panel](dev_panel.csv) 和 [开发逐车](development.csv)。含被否决的 superA，不能用于选模。
- [受控分叉](branches.csv) 只看 passed_prefix=True；无论继承了什么 driver 等字段，controlled 均不是自主。按 parent、slot 追溯到 [已测选择集](options.csv)，空列表不等于所有拍均不可行。开发与留出不能相互补标签。[接缝](seam.csv) 不进训练或成绩。
- [配对决策](decisions.csv) 的 release 是短带已恢复，非“首拍交还”标志；按 decision_key 区分因果历史，跨轮有重用。before_p/after_p 是该轮重估特征固定后、策略纠偏前后的 STOP 概率。[拟合](fits.csv) 排除 rejected_engineering=True。[PPO](courses.csv) 的 n 是有效派发数，total_credit 是奖励总和，不是样本数；epoch 列指标为该批最后一个优化 epoch。分道路数组是 [车数, 行为通过数, 含 C 通过数]。
- [指令与退出码](ledger.csv)、[回放](replay.csv)、[权重](models.csv)、[最终收据](receipt.json)。receipt 的 reload.winner 是 winner.json 文件哈希，不是权重哈希，权重见 model_hash。权重中的 estimator.* 是估计器。子集哈希按键名排序，逐张量串联名字、dtype、形状及连续字节，算法见 [review.py](review.py)。

## 时钟与字段

以正式任务起点为零，控制拍从 0 开始，j × 0.05 s 作提案；k=j+1 由当拍 B1 执行。hu 为第一次接管，limit 为首个非零降速包，zero 为第一个保护零包，proposal 为首个 STOP 提案；first_normal_k 是降速后首次恢复到同拍导航量化报文，非体速恢复。front、rear_geom、rear_tile、loss_s、confirm、first_break、exit、recovery 均为秒；后四者分别为停稳确认、确认后首次中断、共同出口、体速恢复确认。margin_mm 为整窗最小后轮几何余距。后轮过入口是短带通行的自然过程，不把短带 lost 列当作失守。

alert/at_max/at_stop 为 HU、描述窗最高恢复估计、首停提案对应的预测。failure_clock.csv 中 peak_* 则严格只看 HU 到首停提案或最后能在失守前派发的提案（取较早者）；last_prior_dispatch_proposal 是时间上的最后机会，不是保证可停的截止。新包三元组是轮序索引、采样秒、接收秒；本拍收到不代表样本在上次实发后采得。cars.receipts 专看首次非零降速实发后新采且已收到的包。轮速单位 rad/s，距离 mm，confidence 不等于恢复概率。原始数值缺档不补零。H4 中旁路另计，不是接管成功。

## 只读复核

原始根为外盘 UUID CE54D158C9599027。以下只读原始数据，在内存中逐文件验签并逐字节核对四张派生表，不调用仿真器。使用原仓库及原环境，在仓库根运行：

```bash
export COBRA_R4_ID=20261220_151149_4G1R4
ROOT=/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_4g1r4/$COBRA_R4_ID
PACK=agent/results/cobra_flex/$COBRA_R4_ID
PY=/home/chja/miniconda3/envs/env_isaaclab/bin/python
"$PY" -B "$PACK/review.py" "$ROOT"
```

逐车重放已在关闭前运行，见外盘 replay/done.json；读取逐拍记录使用 scripts/user/record_cobra_r3.py 的 restore，先用 cobra_r4_config.bind() 绑定本批，只取本车 record。原始 *.npz 物理部分按块保存，不能只读 raw_0 代表全程。受控与紧凑采样不一定都有原始物理块，replay.csv 的 recomputed 给出可从物理重算条数。原目录已关闭，不再运行任何写命令。

## 实际执行索引（非复跑授权）

- 工作目录 /home/chja/IsaacLab，解释器及 COBRA_R4_ID 同上。run_cobra_r4.py prepare 1797750709.917035 581867.89627 "/home/chja/Downloads/CobraFlex_4G-1R4_长带保护与短带通行_Codex完整指令.md" 预登记；后续由 run_cobra_r4.py 按 stage、该 stage/launch.json 的 cfg 对象序列化为 JSON 启动。ledger.csv 的 command 为实际子进程 argv，顺序、时间、返回码、配置及回执哈希均在表中。各阶段目录保留 launch.json、exit.json、done.json、日志及实际轨迹文件。
- 监督链 fitA/superA（否决）→ repairA/fixedSuperA → repairB/superB → lastRepair/lastSuper；PPO 的先后与恢复点以 courses.csv 和 integrity/done.json 为准。两次优化回退分别调用 rollback_cobra_r4.py rollA courseA/batch_00 finishA/batch_00 和 rollback_cobra_r4.py rollB repairB courseB/batch_01。不是重跑留出组。
- 独立封存命令的参数顺序：seal_cobra_r4.py roundA courseA/batch_00/updated.pt；seal_cobra_r4.py candidates fixRollB/batch_00/updated.pt lastPPO/batch_01/updated.pt；seal_cobra_r4.py winner VY V0 V1；seal_cobra_r4.py reload anchor1 reload4。外盘 candidates.json / winner.json / reload.json 保存相应证据。
- 回放后运行 plot_cobra_r4.py（调用 report_cobra_r4.export），再运行本目录 review.py、finalize_cobra_r4.py；分析脚本与封存脚本均由上述 PY -B 运行。关闭后应使用上面的只读复核，不得重用批次 ID 训练或改写原表。
