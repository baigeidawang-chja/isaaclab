# Cobra Flex 4G-0 审核包

[中文主报告](../../../experiments/2026-12-18_cobra_flex_4G0.md) · [方法与字典](methods.md) · [恢复实验](recovery.md) · [论文章节](chapters.md) · [本地交底素材](disclosure.md)

## 快速定位

- 物理全表：[正向车辆](case_data/evidence/all.csv)、[全宽十组合](case_data/ledger/full10.csv)、[镜像十组合](case_data/ledger/mirror10.csv)、[恢复 72 行含 8 行旧对照](case_data/margin_compare/regression.csv)。不要把 72 当作本轮新跑数。
- [可用信息](case_data/evidence/information.csv)、[各轮采收](case_data/evidence/samples.csv)、[离散窗口](case_data/evidence/budget.csv)、[真实分叉](case_data/ledger/forks.csv)、[影子分叉](case_data/fork_test/fork_probe.csv)、[分块力](case_data/evidence/force_map.csv)、[前缀](case_data/evidence/prefix.csv)、[干地](case_data/evidence/dry_prefix.csv)、[桥接](case_data/evidence/bridge.csv)。
- [配对资格](case_data/evidence/qualifications.csv)、[镜像比较](case_data/evidence/paired.csv)、[计数](case_data/evidence/paired_counts.csv)、[平均目标回放](case_data/evidence/matched_uniform.csv)、[误停](case_data/ledger/counterparts.csv)、[风险上报](case_data/evidence/risk_events.csv)、[新图交接](case_data/ledger/handoff.csv)。各批 score_*/wheels、holds、violations、progress 表按 id 连接，未发生的事件不造行。
- [训练输入冲突](case_data/fit_probe/labels.csv)、[模型](case_data/fit_probe/models.csv)、[首次预警](case_data/ledger/shadow.csv)、[分组](case_data/ledger/shadow_groups.csv)、[CPU 独立网络重建](case_data/ledger/shadow_cpu.csv)、[同史](case_data/ledger/common_history.csv)。外盘 shadow*/shadow_trace.csv 是全部逐拍影子分数，不是控制指令。
- [批次](case_data/batches.csv)、[实际命令和退出码](case_data/execution.csv)、[预登记](case_data/registry/preregistration.json)、[修复说明](case_data/registry/correction.json)、[封存](case_data/registry/freeze.json)、[开发选择](case_data/registry/selection.csv)、[测试](case_data/tests/unittest.txt)、[失败记录](case_data/failures/)、[图及源数据](case_data/figures/)。末次成功尝试见各 latest_*.json。外盘记录为主，仓库不含原始大数组、完整授权、模型二进制和历史轨迹。

## 复算

从仓库根目录、现有 env_isaaclab 运行以下**只读**校验。第一条无需物理数据；第二条以本机外盘为输入，仅临时生成 CSV 与封存版逐文件比对。桥接批已实际验证。复算不调用物理引擎、不发许可、不训练。

```bash
PY=/home/chja/miniconda3/envs/env_isaaclab/bin/python
"$PY" scripts/user/archive_cobra_grid.py verify
"$PY" scripts/user/archive_cobra_grid.py replay bridge
```

replay 批名可改 main、scout、combined、vbase、repair、uniform、held、margin4G、marginSeeds。依赖保持同一代码、原始数组、匹配历史及权重。vbase 留存一条被排除记录，repair 完整替代，不拼接。新批输入的旧模型索引见 registry，实际调用见 execution。下列为**本轮执行脉络，不是继续运行许可**；各阶段从不同进程调度，保留先后依赖，部分 CPU 分析与独占 GPU 批次重叠。prepare 的 T0 和输出 ID 为本轮绑定，不能原样重启或复用旧授权，监管需先检查控制拍、资源和日志再手动 ping，240 s 过期暂停。需要新物理实验必须重新授权、另立时间和批次。

```bash
R=scripts/user/run_cobra_grid.py
D=scripts/user/design_cobra_grid.py
C=scripts/user/analyze_cobra_grid.py
"$PY" "$R" prepare
"$PY" "$R" main bridge
"$PY" "$R" ping
"$PY" "$C" score_main score_bridge evidence
"$PY" "$D" register
"$PY" "$R" scout
"$PY" "$C" margin_fit
"$PY" "$C" fit_probe shadowA
"$PY" "$D" refine
"$PY" "$D" combine
"$PY" "$C" score_scout
"$PY" "$R" margin4G
"$PY" "$R" combined vbase
"$PY" "$C" margin_check
"$PY" "$D" uniform
"$PY" "$C" tests score_main score_bridge score_scout shadowA
"$PY" "$C" score_combined fork_test
"$PY" "$R" marginSeeds uniform
"$PY" "$D" repair
"$PY" "$C" score_vbase shadowV
"$PY" "$C" tests
"$PY" "$C" margin_compare
"$PY" "$R" repair
"$PY" "$C" score_uniform score_repair
"$PY" "$D" freeze
"$PY" "$R" held
"$PY" "$C" score_held shadowH evidence ledger plots
"$PY" scripts/user/archive_cobra_grid.py export
"$PY" scripts/user/archive_cobra_grid.py close
```

执行记录的子进程命令、阶段内代码哈希和完整报错优先于这里的简化编排。combine 封装实际的 fine/release/rules 合并，不另启动三次。累计时间按各进程真实起止记录，不能直接加成墙钟。归档包 manifest.json 自身不纳入自身哈希。

## 边界

没有打开历史盲测，没有安装、修改软件栈，没有实车通信、原任务重放行、绕行规划或无条件许可。新地图资格不足时只上报，不能硬接后撤。原严格 S 失败、未验证动力学和未完成的学习控制必须保留。4G-0 至此停止，不自动运行后续任务。

## 论文配图与复核范围

图号在 [章节](chapters.md) 中引用。目录中的同名 CSV 为图源数据，PDF 为矢量版，PNG 为 300 dpi。图 7 原始彩色图例未能区分各组，论文采用同一批数据的数字矩阵版，保留原图供核查。运行本目录 `render_ablation.py` 可由原图 CSV 和 ledger/shadow_groups.csv 再生成该版；复核时只在副本运行，避免封存 PDF 时间戳变化。

| 图 | 内容 | 使用限制 |
|---|---|---|
| [01](case_data/figures/01_geometry.pdf) | 带长、轴距和轨迹 | 轮心过线不是承载切换 |
| [02](case_data/figures/02_support.pdf) | 各轮地块支撑和接收差 | Z 载荷不是切向牵引力 |
| [03](case_data/figures/03_window.pdf) | 分层可发拍 | 空洞不插值，时序不跨起点迁移 |
| [04](case_data/figures/04_mirror.pdf) | 左低、右低下轮速和车体响应 | 保留轮询非对称 |
| [05](case_data/figures/05_paired.pdf) | 反馈投影、横移与航向 | 黑叉为配对资格不足 |
| [06](case_data/figures/06_history.pdf) | 完整历史 42 逐拍输出 | 分数未发给车轮 |
| [07](case_data/figures/07_ablation_print.pdf) | 消融、训练和冻结误报 | 驶出车作分母，不按帧计 |
| [08](case_data/figures/08_forks.pdf) | 原速和探测后的真实分支 | 预设分叉不是自主决定 |
| [09](case_data/figures/09_recovery.pdf) | 后撤及再停车初始化对照 | 只在已验证旧入口，非新图交接 |

[收尾与时间](closeout.json) · [轻量文件 SHA-256 索引](manifest.json)。外盘 review.sha256 指向该索引。恢复与当前主实验分开计数。除失败重试外，不需要从中断点续跑；本轮任务止于归档。
