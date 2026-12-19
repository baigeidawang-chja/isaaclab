# Cobra Flex 4G-1R 独立审核包

[中文实验报告](../../../experiments/2026-12-19_cobra_flex_4G1R.md) | [方法](methods.md) | [开发与纠偏](development.md) | [复现和逐槽复算](reproduction.md) | [论文增量](thesis_increment.md) | [技术交底素材](technical_disclosure.md)

冻结 M2 只在已见条件上显示出部分按反馈分流的能力。Vnew 0/4、Hnew 0/6、Hdelay 0/4。不要用 Sensors 的个案换掉选中模型，也不要把短窗 J 写成可靠保持或严格配对比较。末次检验后未回训。

- 仓库：`/home/chja/IsaacLab`。本包：`agent/results/cobra_flex/20261218_235045_4G1R`。从仓库根运行 `sha256sum --quiet -c agent/results/cobra_flex/20261218_235045_4G1R/SHA256SUMS`。
- 原始根：`/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_4g1r/20261218_235045_4G1R`。只读；各阶段实际目录见时间线的 folder。物理和命令数据、轮询、部署输入、训练状态及批次日志未复制进 Git。最终三动作权重为原始根下的 `fit5_01/M2.pt`，SHA-256 为 `35f247ad2ec8242686174515aad0af7ccf0eaf0a9524e52e7e57fe66a52c9206`；独立消融为 `fit5ablation_01/Sensors.pt`。其它权重哈希见 [models](case_data/training/models.csv)。
- 运行预算和关闭状态：[closure.json](closure.json)，[监督记录](case_data/registry/supervision.txt)。外盘的 instructions.md、preregistration.json、state.json、cpu.json、两个 progress.jsonl 和各批 launch.json 供核对。已关闭的许可不可复用。V2 旧包仍在 `../20261218_210900_4G1V2/`。

## 怎样从论文数字回到原始记录

以下路径均相对于本目录。批次、slot、id、weight、task 和 teacher 一起核，不只看方法名。车槽从零起，拍号乘 50 为 ms。CSV 空值/NA 不等于零。

| 需要核对 | 位置及用法 |
|---|---|
| 试验与分组 | [登记](case_data/registry/preregistration.json)、[分组](case_data/registry/groups.csv)、[采样与合并](case_data/registry/plans.csv)、[阶段命令日志](case_data/registry/timeline.csv)；每批复算统计见 [receipts](case_data/registry/receipts.csv)。 |
| 完整索引 | [全部 4441 个车槽](case_data/registry/all_vehicles.csv)、[汇总断言](case_data/registry/validation.json)。registry 下 manifest、clocks、sequences、duplicates、repeats、independence、same_motion_distinct_outcome 对应场景、时钟、行动、重复、隔离与异任务同运动。 |
| 学习依据 | [首错](case_data/evidence/errors.csv)、[真实分支](case_data/evidence/branches.csv)、[前缀](case_data/evidence/prefix.csv)、[实测切换](case_data/evidence/switches.csv)、[等待层](case_data/evidence/strata.csv)、[轮次](case_data/evidence/rounds.csv)、[旧例回退](case_data/evidence/changes.csv)。 |
| 监督与遮蔽 | [新增](case_data/training/increment.csv)、[入选整轨](case_data/training/paths.csv)、[配对](case_data/training/paired_demonstrations.csv)、[相近异标签](case_data/training/opposing.csv)、[训练贡献](case_data/training/data5/contribution.csv)。外盘 summaryinspections5_01/per_proposal.csv.gz 存完整候选冲突，fit5_01/*_labels.csv 存实际标签。配方按 case_data/registry/rounds，末轮曲线按 training/fit5、fit5seeds、fit5ablation 查。 |
| 先选后验 | [候选](case_data/registry/candidates.json)、[V 排序](case_data/registry/ranking.csv)、[冻结](case_data/registry/freeze.json)、[独立回载](case_data/registry/verified_reload.json)、[浮点差异](case_data/evidence/reload_delta.csv)。开发复测见 [dev_M2](case_data/evidence/dev_M2.csv)，并非留出。 |
| 闭环 | [逐车](case_data/sealed/vehicles.csv)、[逐对](case_data/sealed/pairs.csv)、[总表](case_data/sealed/totals.csv)、[按路面](case_data/sealed/by_road.csv)、[短停](case_data/sealed/short.csv)、[长窗](case_data/sealed/long.csv)、[撤权对照](case_data/sealed/pure_task.csv)、[严格配对](case_data/sealed/strict_pairs.csv)。pairs 的 short/long 是 S09/L 两路结果，不是两个观察窗。短窗复驱用配对表的 redrive，不用全程次数。 |
| 机制复核 | [关键拍](case_data/sealed/keyframes.csv)、[选中模型](case_data/sealed/winner_events.csv)、[可见响应](case_data/sealed/visible.csv)、[末帧交换](case_data/sealed/swap_last_imu.csv)、[通行代价](case_data/sealed/traffic.csv)、[额外路面](case_data/sealed/extra_roads.csv)。 |
| 测试与保留问题 | [末次测试](case_data/registry/tests_final_01/console.txt)、[迁移记录](case_data/registry/relocation.json)、[未派发计划](case_data/registry/withdrawn.json)。170 项受监督任务中 51 项物理、118 项 CPU 成功；原始根 audit_challenge2_01 保留唯一 CPU 失败，修复后仅复算。 |

早期三批物理通过当时的独立参数接入旧入口，随后按 relocation 记录迁至 cobra_probe_physics.py，历史文件已验还。通信单列清单 comm2 至 comm5 纳入 mixed2 至 mixed5，pilotBranches 纳入 pilotPlus，未执行不平衡的 timer，改为 clockdev；不能把旧清单重复计为启动或漏跑。七批最终登记检验全数完成。Sensors 只测 Hnew；Hdelay 不含 S05；未测动作、未满足观察窗与严格分母为零的比较均不补算。

## 图表索引

每图均附同名 CSV、300 dpi PNG 和矢量 PDF。按图复查了坐标、时标、量纲、图例和实际离散点。图 3 另附 rounds.csv 和 changes.csv。

1. [不同起点的反馈与提案](figures/01_timing.pdf)
2. [离散探测和制动实测点](figures/02_discrete.pdf)
3. [纠偏增益与回退](figures/03_learning.pdf)
4. [独立起点结果](figures/04_held.pdf)
5. [早晚两段历史与不同错误](figures/05_history.pdf)
6. [去命令消融的短窗成功和长窗复驱](figures/06_sensors.pdf)
