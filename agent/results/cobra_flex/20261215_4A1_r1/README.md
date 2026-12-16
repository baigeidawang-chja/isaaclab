# Cobra 4A-1轻量审核包

2026-12-16归档补正：历史结果不变，原本地被忽略的`runs/`复制到可跟踪的`case_data/`，
日志另存`.txt`，清单保留历史版本字段并注明归档补正。未提交或推送此次修复。

2026-12-15预登记并开跑，2026-12-16完成。实际基线
`main@442673666d95ea56a69bb55784b3f7a30af277ca`，本轮未提交或推送。

[完整中文报告及18项回答](../../../experiments/2026-12-16_cobra_flex_differential_diagnosis.md)
包含研究问题、冻结参数、精确运行/分析命令、逐图分析、局限和下一轮候选方案。
本包只读审核使用，不是已经验证的正常转向训练集。

## 完成情况

13次真实Isaac Sim启动，全部退出0；4悬空+9落地，无额外冒烟、重试或调参。
每组907控制区间、90700物理步、362800逐轮行；预运行另计1s。
173项离线测试通过，0跳过；18张PNG及同源矢量PDF已检查。
各组一次，没有独立随机重复；平台前缀窗口不是独立实验。

悬空末2s差速实现约100%；落地八组仅.533%–1.995%，均未形成稳定转向。
九组全程接触审核失败（最长低载荷5.5ms），转向子阶段通过。
六组首次停车确认后仍有轮速容差退出，原始尖峰保留。
目前.080N·m限矩、PI与速度包络是仿真假设，不是DDSM400标定值。
结论不能外推真实Cobra不能转向。4A-1结束，等待审核；后续方案未实施。

## 先看哪些文件

| 文件 | 用途 |
|---|---|
|summary.csv|13组主结果；NA不等于0|
|phase_metrics.csv|各阶段、前1/3/5/10/15s、末2s响应及接触门槛|
|wheel_metrics.csv|逐轮RMSE、角增量、PI、限矩、变号、载荷、失配|
|response_events.csv|10/50/90%持续响应首次及确认；未达到为NA|
|pi_decomposition.csv|参考/报文/斜坡积分、实际轮速及AW修正|
|cap_time_estimates.csv|常误差限矩时间近似与实际首限矩时刻，不是辨识模型|
|contact_moment_metrics.csv|按前后/左右/逐轮分解的接触横摆力矩|
|dynamic_capacity_bounds.csv|共享附着及方向包络量级；不是实测启动阈值|
|support_balance.csv、contact_anchor_distribution.csv|静力支撑、法向点/摩擦锚点分布|
|contact_gap_events.csv|低载荷间隙与几何间隙；不直接代表实际离地|
|received_feedback_metrics.csv|已收到轮速/IMU及异步时标，模型电流另列|
|kinematic_consistency.csv、body_frame_audit.csv|位姿与速度积分差异及独立坐标核查|
|prefix_audit.csv、ground_shared_prefix.csv|新旧及九组落地共同历史一致性|
|protocol_pair_audit.csv、command_transition_audit.csv|空地同报文及连续时钟/实际报文时刻区别|
|mirror_audit.csv|悬空和落地左右镜像误差，单次观察非随机统计|
|history_audit/|只读重算4A原始PI、接触与哈希|
|figures/|全部18张PNG、manifest；完整PDF在外置盘|
|timeseries/|13组50ms抽样展示数据，不可替代.5ms变号/接触验收|
|G-L03_hold_exit_window.csv、G-R09_hold_exit_window.csv|两例保持退出原始.5ms局部窗口|
|case_data/|逐组参数、资产、协议、初态及实际运行源码哈希；修复全局runs忽略遗漏|
|run_inventory.csv、*_launch.json、*_exit.json|实际目录、完整命令、开始结束及退出码|
|complete_raw_hashes.json|每组原始文件SHA-256|
|input_audit.json、preregistration.json|实际HEAD、原有修改、GPU及冻结登记|
|physical_validation.json、validation.json、tests.log|工程验收与完整测试记录|
|visual_review.json|逐张PNG视觉检查、PNG/PDF哈希及尺寸|
|runtime_warnings.csv|实际运行警告/错误文本，不隐藏Kit告警|
|primary_source_index.json|官方资料/论文下载及失败索引，原文不复制入Git|
|analysis_source_snapshot/、analysis_source_hashes.json|最终离线分析源码及哈希|

## 已登记的只读审计修正

原v1 `geometry_audit.json`包围盒查询未包括不可见guide碰撞体，相关空盒数值不可用。
实际物理运行结束后仅修正查询并加断言，原USD、接触、执行器和运行数据未改。
`geometry_audit_corrected.json`为独立USD schema审计，`geometry_audit_current.json`
为修正函数的离线结果。`post_run_readonly_audit_fix.json`保存旧/新哈希和范围。
各组实际执行源码仍匹配预登记；不要把运行后只读审计修正误认为改变了实验物理条件。

## 原始数据与重定位

外置盘根D：`/media/chja/CE54D158C95990271/IsaacLabTrainingData`。
本轮R：`D/cobra_flex_differential_diagnosis/20261215_4A1_r1`。
13组原始.5ms轮/车体CSV、10ms详细接触/五体状态、50ms部署日志和完整PDF均在R。
本包不复制大体积物理CSV。归档名使用开始日期，报告使用完成日期。

离线程序用`--root`指定R；历史对照目录按运行器DATA根解析，需要重定位时先核对
`run_cobra_differential_diagnosis.py`的DATA与历史目录索引，再检查文件哈希。
不要重跑物理去替代缺失文件，不要向已完成目录写新试验。
本机已验证，跨机器待验证；不安装新环境或升级Isaac依赖。

主要量：实际差速=右均轮速−左均轮速；PI/转矩半差=(FR+RR−FL−RL)/4。
车速m/s，轮速/横摆rad/s，力N，力矩N·m，时间s，角度列按名区分rad/deg。
动力学估计Fx=(提交转矩−轮惯性项)/schema半径，忽略未知损失，仅用于离线量级检查。
真实Iq始终无效，模型力矩/.30派生量不能冒充实机电流。
