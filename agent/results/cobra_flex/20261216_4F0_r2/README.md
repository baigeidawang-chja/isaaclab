# Cobra Flex 4F-0 审核索引

[中文记录与复现步骤](../../../experiments/2026-12-16_cobra_flex_risk_stop.md)。
只作开发观察；原有接触资格限制仍然有效。原始数据根目录：/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_risk_stop/20261216_4F0_r2。

1. 看 method_review.csv 的方法×结果、four_media.csv 的 24 个主条件、false_stops.csv 的通行反例。
   conditions.csv 覆盖 59 条；brakes.csv 的 29 个给定时刻不是学习样本，localization_ablation.csv
   同时列出直接指令和原 B1/H。H0 使用 H 权重但没有导航纠偏。H-Z 在 H 未请求时不能锁停。
2. prefixes.csv 记录首个报文差、斜坡、力矩和车体响应；direct.csv 比对 H/H-Z。
   windows.csv 与 breaks.csv 记录首次确认及其后的每次中断；near.csv 是另一种近停口径。
   不发令时，严格制动确认和保持为 NA，不能用自然近停代替。时间以沉降结束为 0 s。
   geometry.csv 是轮心，support.csv 是接触视图的分块 Z 分量，原始缺口在外盘 analysis/gaps.csv。
3. distinguishability.csv 是每个诊断发令时刻**之前**的可见差，不是检测分数。
   samples.csv 统计每轮不同样本；reports.csv 记录请求上升沿，非连续请求会产生新序号。
   shadow.csv、reconstruction.csv、invariance.csv、history_ablation.csv 为离线诊断。
4. training_H/S.csv 区分完整回合和末尾截断片段，episodes_H/S.csv 逐片段；reward_H/S.csv
   为有效转换各项累加，不是不同训练长度下的性能排名。case_data 保存批次配置、命令、回载探针结果、
   训练更新与压缩控制表。控制行先取传感帧和决策，执行上一拍决定，pos/dx 是区间末状态。
5. raw_index.json 指向外盘 raw_hashes.json。按各批 runtime.json 的 cases 顺序从 raw_*.npy
   取 [物理步, 槽, 43]，按 conditions.csv 的 n 裁剪；并行槽结束后的填充无效。
   0:3 质心 XYZ、3:7 轮心沿坡、7:10 世界线速、10 航向、11:15 轮速、15:19 轮角、
   19:23 接触 Z、23:27 斜坡目标、27:31 请求、31:35 限幅、35:39 提交、39:43 积分力矩项。
   yaw 文件为车体横摆率；tiles 末维为上游/中央/下游。训练 physics 的第 44 列为横摆率。
   均为 SI 单位，内部轮序 FL/FR/RL/RR。真实 Iq 不可用。
6. 图见 figures，矢量 PDF 在同名外盘目录。launches.json 含工程失败；不按 OS 退出码单独判成功。
   manifest.json 校验本审核包的其他文件；source_hashes.json 校验最终代码，实际分阶段源码以 launch.json 为准。
