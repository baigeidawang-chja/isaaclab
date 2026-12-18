# 4G-1 V2 审核入口

**首版网络自主完成了标称分流，未通过新接近条件的联合验收，也没有实现危险长带的可靠长期保持。** 这是有实际轮端执行的三动作监督模仿学习，不是二分类的改名，不是无条件用上层锁零代替网络。冻结 HU 只负责启动。标称条件下传统反馈对照也能分流，不主张学习方法独有或已全面优于对照。

ID 20261218_210900_4G1V2。版本 fc437bce。完整物理和模型文件在 `/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_4g1/20261218_210900_4G1V2`。报告见 [实验记录](../../../experiments/2026-12-18_cobra_flex_4G1V2.md)。冻结 F0 的 `fit0_01/history42.pt` SHA-256：`386d23fb433ab0a77ad60a2ef79ba24e4a5e1993a13ec75a8af4836b13c7b6bb`。

## 建议先看

- [主车去重表](checked/unique_policy.csv)、[关键收包、决策和发包](checked/keyframes.csv)、[实发动作到轮端](checked/effects.csv)。以 batch + id + task 认车。动作代码 0/1/2 为 GO/PROBE/STOP；触发前的默认 0 不能记作模型投 GO。时间戳取观测边界，M1…M4 为该行实际发包。部署提案的后果看下一行。
- [所有完整车槽](case_data/evidence/all.csv)、[压缩动作](case_data/evidence/actions.csv)、[工况汇总](case_data/evidence/groups.csv)、[严格对照分母](case_data/evidence/paired_counts.csv)、[逐车配对](case_data/evidence/pairings.csv)、[前缀核验](case_data/evidence/prefix.csv)。行为、行为含本车承载、对照资格和长期保持互不替代。L 有效分母空缺时不报告优势。
- [原始物理确认和保持](checked/windows.csv)、[逐次越限](checked/exits.csv)、[轮端](checked/wheels.csv)、[仍未具备的交接](case_data/evidence/handoff.csv)。检查是否已首确认，未确认时确认后中断次数不定义。S05 等可通行路即使停稳仍记误停。
- [示范选择与配方](development.md)、[训练模型清单](case_data/evidence/models.csv)、[修复与回退](checked/corrections.csv)、[首次离开有支持的选择](case_data/evidence/first_errors.csv)。没有覆盖并非证明所有后续失败。
- [持续探测的对齐依据](case_data/evidence/probes.csv)、[实发前信息差异](case_data/evidence/divergence.csv)、[遮罩](case_data/evidence/occlusion.csv)、[物理 IMU 单位核对](checked/imu_units.csv)。遮罩只是离线诊断。
- [方法](methods.md)、[复算](reproduction.md)、[可编辑论文增量](chapters.md)。[启动前登记](case_data/registry/preregistration.json)、[V 排序](case_data/registry/rank.csv)、[冻结](case_data/registry/freeze.json)、[独立回载](case_data/registry/verified_reload.json)、[测试](case_data/tests/unittest.txt)、[监督时间线](case_data/registry/progress.jsonl)、[收尾](case_data/registry/closure.json)。

## 工程例外与数据层级

- reload_01 的 5 条 V-F0Task 实际 task=false，哈希等同 V Pure，只是命名错误的技术重复。[异常原表](checked/mislabeled_repeats.csv)保留。V 任务协同分析仅用 vtask_01，见[补充清单](case_data/registry/vtask_amendment.json)。该物理进程退出 0；监督器在写进度时报错，日志、当时版本和恢复收据均保留。
- external_01 在 100 拍后收到信号，部分运行不评分。external_02 从出生重跑；[相同前缀](case_data/registry/external_01/prefix.json)。中断与重跑都不作为新增独立路况。原始按车明细始终保留技术重复，主表先核对相同 id、权重、轨迹和报文再去重。
- 成功批次从 [jobs.csv](case_data/evidence/jobs.csv) 定位其目录；汇总本身、监督故障和异常时间读原始 exit、registry 和 [closure.json](case_data/registry/closure.json)。[统计](case_data/evidence/statistics.json) 中 epochs 为拟合模型文件数，非优化器步数；trajectory 为逐车原始物理哈希。确定性重放不提供统计置信度。
- 核心脚本在 scripts/user：run、design、study、schedule 管理监督与分批；analyze、branch、coherent、learn 构建历史示范、真实分支、相容整轨和拟合；cobra_triad 接管物理循环；audit、hold、signal、rank、qualify、finalize、archive、verify、test 做复核与封存，均以 cobra_triad 命名。独立推理接口位于研究模块 cobra_flex/triad.py。repair_cobra_vtask 只用于 V 纠错，不能再执行。论文导出脚本在本目录。

## 出版图

同名 PNG 为 300 dpi，PDF 为矢量图，CSV 为曲线或矩阵源表。图 01 至 08 分别为[标称闭环](case_data/charts/01_nominal.pdf)、[逐拍纠偏](case_data/charts/02_corrections.pdf)、[对照矩阵](case_data/charts/03_gate.pdf)、[训练](case_data/charts/04_learning.pdf)、[H1](case_data/charts/05_H1.pdf)、[H2](case_data/charts/06_H2.pdf)、[V](case_data/charts/07_V.pdf)、[收包延迟](case_data/charts/08_receipt.pdf)。曲线图截取分流或通行过程展示，计分始终覆盖各自完整时域。

## 收尾与待合并进度

2026-12-18 21:09:00 至 23:11:45 上海时，耗时 7,365.35 秒。24 份拟合、9,900 步、13 次物理启动（12 次完成），744 完整槽，368 种物理轨迹与实发组合、7 个物理接近前缀。151/346 项对照具有双方资格，L 无有效双方分母。357 项测试均通过，实发不一致 0。summary_01 输出完整、回执重复 id 报错，独立重核后封入 summary_02；详情见复算文档。旧况 24 对照见 checked/legacy.csv，唯一前缀失配见 checked/prefix_exception.csv。保留所有工程与策略负例。

已关闭所有本轮许可，无恢复交接。下一项仅建议验证首次不确定决策处继续一拍探测的真实信息收益和制动可行性，未启动。独立索引不改写旧共享阶段说明。
