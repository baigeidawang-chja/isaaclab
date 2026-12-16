# Cobra Flex 4B–4D 直行开发审核包

本包对应论文《基于本体状态反馈的轮式机器人局部地形适应与恢复策略研究》。
结果限于五体仿真、原始线性包络和当前开发条件。原有 218 次历史运行只作开发资料。
保留的起点、带位置与指令时刻组合写在 preregistration.json，尚未采集独立盲测。

## 读取顺序

1. [中文实验记录](../../../experiments/2026-12-16_cobra_flex_patrol_rl.md) 说明口径、判断与命令。
2. conditions.csv 为 18 个条件。deltas.csv 使用本组减 B0 或 B1，负的缺额差表示少损失。
   pairs.csv 记录初态、入口前 60 mm 共同前缀和两组接触闸门。
   dry_audit.json 与 oil_audit.json 记录每段不足事件。NA 表示无对应事件。
3. historical.csv 复核原始 3C-1 四次独立单车回放与并行 B0 的共同物理时间。
   benchmark.csv 给出五档实测及相同比例 1 的 B1 复现误差。
4. learning.csv 每行一次 PPO 更新，train_curves.csv 与 play_curves.csv 按需求、地面、控制拍汇总。
   learner_contact.csv 使用未降采样载荷。replay_comparison.csv 每行一槽，对照 B1 的 0–30 s 缺额。
   delta_m 为回放减 B1。contact30 仅评价回放窗口接触。相同的并行槽不构成独立重复。
   replay_freshness.csv 按运动期间每拍新轮速数列出动作分布。reward_audit.csv 使用已冻结的奖励
   离线复算导航方案的 30 s 总分及自 15 s 起的有限窗折扣分，不输入学习器。
5. launches.json 保留各次启动及退出状态。第一版接收器遗漏控制区间末样本，首轮五档和 dry 仅留作排错。
   dry_correction.csv 核对修复前后有效控制和原始物理轨迹。正式结果采用后缀 _v2 与 train、play。
   各阶段 runtime.json 副本含 USD、实际 PhysX 材质、轮序、伺服和反馈时钟。
6. 图在 figures 下，PNG 为 300 dpi，PDF 为矢量。archive_manifest.json 使用相对路径与 SHA-256，
   清单自身不参与哈希。Git 可跟踪状态与远端是否已提交分别记录。

## 外置盘

原始根目录为 /media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_patrol_rl/20261216_4B4D_r1。
原始批次保存在 dry_v2、oil_v2。每个批次保留启动命令、控制台、源码、运行时审核、沉降末状态与九组日志。
每个条件的控制 CSV 中 t 是指令时刻，ref 是原始任务，raw_nav 是未限幅导航量，nav 是本方案采用的导航速度，
B0 直接采用 ref。error 为期望累计进展减实际累计进展。action 是执行比例，v 是报文量化前速度，
sent 是四轮共同下发的 T=11 解码值，单位 rad/s。pos 和 dx 是执行后的质心坡程与区间进展，单位 m。
_driver.csv 为 t 时刻的前一拍命令与当时可见反馈，按轮区分采样、接收、保持与更新。
模型派生电流不进入网络，真实 Iq 无效。轮速时序为仿真假设。

raw_XXXX.npy 是按末控制拍累计数命名的 0.5 ms float32 数组。按文件名排序并沿第 0 维拼接，
维度为物理步、场景、字段。正式第 k 行执行后时刻为 (k+1)×0.0005 s。initial.npy 为沉降末行。
场景顺序取 preregistration.json，先 V2 的 B0/B1/B2/A1/A2/A3，再 V1 的 B0/B1/B2。
仅取各组 done.json 中 steps×100 个物理步，精确描述窗再截到四轮驶出后 2 s，至少 30 s，最多 75 s。
余下同步等待样本不得拼接为该车的正式轨迹。下表采用 Python 半开区间，轮序 FL、FR、RL、RR。

|列|执行后量，力矩与目标对应刚完成的物理步|
|---|---|
|0–2|基座质心世界 XYZ，m|
|3–6|四轮轮心沿坡位置，m|
|7–9|质心世界速度，m/s|
|10|航向，rad|
|11–14|轮速，rad/s|
|15–18|轮角，rad|
|19–22|逐轮接触合力世界 Z 分量，N，审核用大于 0.01 N|
|23–26|斜坡目标，rad/s|
|27–30|PI 请求，N·m|
|31–34|线性包络限幅结果，N·m|
|35–38|实际提交力矩，N·m|
|39–42|更新后积分项，N·m|

训练和回载进程分别保存 steps.csv、actor.npy、normal_z.npy 和 summary.json。
训练还保存 updates.csv、agent.pt 及独立回载核验 probe.npz。
原始高频数据和权重留在外置盘。复现命令以仓库当前目录为工作目录，使用全新 run ID。
