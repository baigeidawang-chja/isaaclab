# 4I-1 V2 | 20261222_175248_4I1V2

[中文实验报告](../../../experiments/2026-12-23_cobra_flex_20261222_175248_4I1V2.md) · [冻结清单](evidence/freeze.json) · [对照统计](paired/totals.csv) · [并行吞吐](summary/capacity.csv)

**仅限隔离仿真行为证据。** 118 条正式与对照轨迹全部未通过严格接触 C，其中 36 条命中严重筛查。新点 N 五项 C24=12/15，联合 1/3。对 C0 救回/损失 2/2；对旧系统 1/2。S5/S6 各 0/3，无实际支路试通，二次处置条件成功率 NA。已见开发例和随机训练例不得当成冻结成绩。

## 先看这些文件

|文件|用途|
|---|---|
|[evidence/audit.json](evidence/audit.json)、[weights.csv](evidence/weights.csv)、[epochs.csv](evidence/epochs.csv)|28 次新鲜采样训练、112 步 Adam；另列所选 C24 的祖先和样本数。epoch 0 为更新前，最后行为评估，无额外反传。|
|[evidence/split.json](evidence/split.json)、[access.csv](evidence/access.csv)|起点单位 μm。网络访问钩子审计 C 及非旧系统组；historic 是单独启动的旧系统，不应把它的未挂钩当成“未加载旧模型”。|
|[summary/launches.csv](summary/launches.csv)、[updates.csv](summary/updates.csv)|每批 argv、日志、时间、退出与更改原因；完整训练命令、轮包类别、奖励分项、梯度与参数改变量。命令为历史记录，不允许在封存目录重启。|
|[summary/vehicles.csv](summary/vehicles.csv)|每启动槽一行，包含拒绝批空行和截断。task 是行为，invalid 是严重异常，C 是接触资格，qualified 需要三者同时合规。|
|[selection.csv](selection.csv)、[development_counts.csv](development_counts.csv)、[development.csv](development.csv)|仅开发/训练；selection 只列完整 28 车面板，未发出的第二次保护不计成已保轴，见 [risk27](risk27.json)。|
|[paired/paired.csv](paired/paired.csv)、[rear.csv](paired/rear.csv)、[braking_axles.csv](paired/braking_axles.csv)、[movement.csv](paired/movement.csv)|逐对前缀、危险路段整程后轮暴露、保护后两侧后轮前扫、状态与控制权。first_packet 和 first_rx 为 50 ms 拍号，first_physics 为零起算物理索引，样本结束时刻为 (index+1)×0.5 ms。|
|[dispatch.csv](dispatch.csv)、[requests.csv](requests.csv)、[identifiability.csv](identifiability.csv)、[reentry.csv](reentry.csv)|逐拍观测与报文重建、提案读出、命令时序对照、首次再入附近原始值。请求读出的 argmax 限于实际已走前缀。|
|[mirror/](mirror/)、[clocks/](clocks/)|试通、二次处理、不同规划时序与脚本机会诊断；脚本和探索倾斜均未部署至正式策略。|
|[figures/](figures/)、[frozen_arcs/](frozen_arcs/)|新点的 C0/C24/B1、后轮与退出、镜像失败；按相同位置与开发成功轨迹对照。|
|[development_C18](development_C18/)、[development_C19](development_C19/)、[sample25](sample25/)|开发点真实 S5 回线、S6 二次保护受阻；带随机探索的训练样本二次退出。不是同一冻结模型。|

## 复核说明

原始根目录：`/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_4i1v2/20261222_175248_4I1V2`。正式批 `test_core`、`test_long1`、`test_long2`、`historic`、`test_t`。子目录中 slot 对应 launch.json.cases 的零基索引，物理批按每 100 个控制区间分块，控制事件为 control.jsonl。compact 和训练车保留 steps.gz、sensor.npz 及原 2 kHz 在线评分，不虚构压缩后已不存在的物理步。src/ 按哈希保存不同批次实际使用的代码。C0、主版本 C24、末版 C28 均在 weights/。

容量表：all_steps_s 统计所有活动控制区间，effective_s 是训练车决策量或评价中网络决策量除以墙钟，optimized_actor_s 仅训练梯度样本。分母为采集进程加成功 fit 进程的内部计时，不包括独立离线评分、人工诊断、被拒批和 OOM 故障时间。training_episodes_h 包含提前失败与有限子任务，不含 cut。旧系统的独立推理不计入 C 的 inference_s；最早两批缺测项留空。

已用环境复核命令见中文报告。首次仿真前的 init、训练、提交物理动作、重载等按独立文件分离。inspect_iv.py 会校验已有 replay.json 不变且追加访问日志，不把复核计为新的物理样本。没有下一阶段授权。
