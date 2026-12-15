# 3C-2整改与3C-3轻量审核包

完整中文记录：[实验报告](../../../experiments/2026-12-15_cobra_flex_strip_length.md)。
原始大文件位于外置盘`IsaacLabTrainingData/cobra_flex_strip_length/20261215_3C3_r1`，
两个2m运行以`run_index.json`实际来源复用。历史数据不复制覆盖。
本包由`finalize_cobra_strip_length.py`进行内容检查后同步，最终看`validation.json`。

## 优先阅读

- `results.csv`：12条结果，任务结局、P/N/U、数值资格、几何事件与15s状态分列。
- `run_inventory.csv`、`commands.jsonl`、逐组`*_exit.json`：实际步数、10次新启动及退出码。
- `remediation/pnu.csv`、`geometry_audit.json`：O07改U及逐确认窗几何证据；原标签未改。
- `geometry_audit.json`、`geometry_states.csv`：四轮进出、再进入、81状态覆盖。
- `failure_events.json`：原始不足、确认与恢复；未触发不等于缺数据。
- `pair_audit.json`：同长度D/O输入、初态、物理/队列/部署前缀。
- `length_prefix.json`、`length_dry_geometry_prefix.json`：不同地块长度在出口影响前的真实差异。
- `causal/visibility.csv`、`sensor_sets.csv`：固定阈值、两时序、四相位的完整结果。
- `causal/recovery_feedback_opportunities.csv`：前轴恢复至首后轮入带的新鲜样本机会。
- `potential_false_stops.csv`：反事实候选，不是闭环误停率。
- `contact_windows.csv`、`*_audit.json`、`dynamics_summary.csv`：接触、绑定材质和力学量级；反算力非真值。
- `tests_final.txt/json`：可追踪的全部测试日志，真实CSV测试已启用。
- `figures/`：PNG预览与逐图检查记录；外置盘保存高分辨率PNG和矢量PDF。
- `preregistration.json`、`input_audit.json`、`complete_raw_hashes.json`、`final_analysis_hashes.json`、`checksums.json`：冻结参数与来源。

`L05/L09/L10/L11/L20`分别是0.5/0.9/1.0/1.1/2.0倍轴距，`LONG`是2m，
不要把L20误读为2m。D为同几何全干地，O只改变中央材质。
区域码按FL、FR、RL、RR，0上游、1中央、2下游；轮心不等于接触点。
空白/NA表示不可计算，不用零代替。几何提前时间不是安全停车预算。
四采样相位来自同一物理轨迹；每工况一次，不计算独立随机置信度。

位置和地速等真值只在离线分析；没有保护、主动探测、训练或节点4运行。
P/N/U是项目判据适用性，不是实机危险认证。工程完成不等于接触数值收敛或坡道保持可靠。

本轮10次新启动均退出0；L11-O启动日志仍有两条CPU接口/插件依赖Error，
后续完整采集并通过数据审计；详见`runtime_warnings.json`，未额外重试。
全部短带干地接触审计不通过，短带U不是任务未通行。
全干地不同长度在共同入口附近也分化，不能把长短带早期差异称为已验证带长识别。
