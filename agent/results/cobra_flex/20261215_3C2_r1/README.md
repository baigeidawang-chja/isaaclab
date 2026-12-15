# Cobra 3C-2 轻量审核包

2026-12-15，main@11a9849892f6dde3543f7bb2be8e3670185ae05f及未提交任务实现。
4次新增Isaac Sim启动全部成功，2条核验复用；每组一次，不作随机统计。
[中文实验报告](../../../experiments/2026-12-15_cobra_flex_traction_margin.md)。

## 先看这些文件

- `results.csv`：六组完整指标，NA/右删失保留，记录窗/有效窗/判据窗分开。
- `failure_events.json`、`geometry_events.json`：全部不足/恢复及逐轮正反向边界事件。
- `run_inventory.csv`、`run_index.json`、`commands.jsonl`：实际来源、步数、启动和退出。
- `dry_acceptance.json`、`pair_audit.json`、`G*_audit.json`：原严格干地检查、原始前缀和PhysX材质读回。
- `theoretical_margins.csv`、`dynamics_summary.csv`、`phase_metrics.csv`：理论与固定时间窗实际响应。
- `boundary_residence.csv`、`geometric_material_phases.json`：入口停留及几何材质分期，不能代替接触点真值。
- `cross_evaluation.csv`：同一实际0–30s轨迹用三种评价需求重算，非新增运行。
- `causal/visibility.csv`、`sensor_sets.csv`、`causal_relationships.csv`：配对早期证据、时序和通信敏感性。
- `causal/normal_confounds.json`：正常运动也可能使绝对残差越限，不能把配对差异当单车报警。
- `history_review/`、`causal_history_acceptance.json`：6+20历史回归、有效窗修正和前缀内容验收。
- `validation.json`、`tests_final.log`：工程验收、133项离线测试；不表示数值收敛或实机安全。
- `figures/01.png`至`19.png`：压缩预览；图表清单记录原全尺寸PNG/PDF哈希和实际查看结果。
- `preregistration.json`、`input_audit.json`、`usd_mass_audit.json`、`complete_raw_hashes.json`：冻结来源和原始文件哈希。
- `research_sources/access_receipts.json`：原文访问/归档成功或失败，不以搜索结果冒充全文。

## 必须保留的限制

O07在13.35s确认不足，75s未驶出；末段后轮轮心仅入入口约0.3mm，
实际接触斑是否完全低附着未证实。O08自行恢复并在36.1365s驶出。
O09/7O08在24.878/24.870s通过，但2.5/5ms零力记录超过原2ms接触审核。
早期轴差有程度相关探索性证据，标准通信部分相位漏掉较轻组早期确认。
没有新控制器、训练、实机实验、已认证危险场景或可靠坡道停车保证。

## 数据定位与复算

大体积逐物理步CSV在外置数据根`IsaacLabTrainingData`：
`cobra_flex_traction_margin/20261215_3C2_r1`。
两个复用路径见`run_index.json`；不假设原数据复制到本轮目录。
迁移机器时将`data_location.json`的根替换为当地挂载位置；源路径是出处记录。
完整200dpi PNG、矢量PDF、物理/部署日志及源码快照留外置盘；本机已验证，跨机器待验证。
复算命令见实验报告第10节。不要把已完成的运行批次再次启动；需要新物理授权。

`checksums.json`是本包实际文件的SHA-256。`figures/inventory.json`内的哈希
对应外置盘全尺寸图，不是仓库压缩预览；预览自己的哈希见`checksums.json`。
本包用于后续用户自行同步Git，当前没有提交或推送。
