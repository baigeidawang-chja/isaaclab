# Cobra Flex 4H-2A｜直坡风险标记与 4H-0 联合离线回放

2026-12-21　批次 20261221_120332_4H2A　synthetic_offline　未接线

## 研究问题和结论

当车辆无停车地通过一段异常地面，或在保护上报、撤权、获准后撤及关闭之间切换，上层能否只据已经到达的证据保留可查记录，并区分“有观测”“有推断”和“没有证据”？假设是新增标记器能记录这两类交互，且标记开关、定位失效或记录故障不会改变任何一拍的控制或 M3 输入。任何有差异的控制拍、跨域合并、误报成功或非空正例丢失均否决验收。

**所测离线接口符合假设。** 4H-0 原有 49 项、4H-2A 独测 30 项、组合联测 13 项通过，0 失败，0 跳过。四种控制对照没有找到差异拍。短带没有 STOP、ACK 或撤权仍能记录异常通行。未获得独立通行确认时保持待核。一维标记没有控制输出。物理定位精度、误标率、承载、接触、停稳、退净、再入、任务成功、实际覆盖率均未评估。

## 基线与变更

- 固定参考 a08b3447d0345a2ab9b729983bfca67f9cedd458。reference.zip 与上一轮归档 SHA-256 一致，注释及 22 个 Git blob ID 已复核。只静读包内文本，没有导入或运行。旧 4H-0 清单 SHA-256 为 1b910651825e677d632e7b8c5b62d2c9057d2d45e380b6761ebbc85e5a7608ed，旧补丁 SHA-256 为 c4bcc45a7b22c7bc1ecaaa348f559ad8531e47328aac6145a31efe9f443ca7e8。
- 按旧清单独立复制 17 项。临时副本先复跑 49 项和四条原始轨迹，与旧汇总及 JSONL 逐字节一致。旧控制、初始化、测试、报告、结果和补丁未作改动。两阶段一起从空基线交付，单独的旧补丁仅留档。
- 新增包 `source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/cobra_flex/flow4h/risk_marking/` 包含初始化、adapter、events、geometry、ledger 和 query。新增 `scripts/user/flow4h_offline/risk4h2a/` 含初始化、预期、夹具、驱动、统一入口及三份测试。另有本报告及 `agent/results/cobra_flex/20261221_120332_4H2A/` 的 summary.json 和 short.json。合计本轮 17 个文件。
- 本轮只写独立 B 新目录，临时副本、打包验证、审计日志和交付文件均位于该处。A 线仓库、锁、进程、训练与留出数据、GPU、仿真和真实设备均未访问。未探测同机争用。没有训练、模型推理或实车逻辑。

## 已核实接口与新增约定

|来源|字段与语义|边界|
|---|---|---|
|4H-0 Coordinator.step 返回值|完成控制后，adapter.snapshot 将 scope=(车,原前进任务代次,运行)、tick、raw.frame.hu_active/active、row.event.event_id 和 sequence 投影为冻结的 ControlView|每个来源拍只读一次。新事件用 row.event，持续关联用 risk.event。不能以重复 STOP 当新接近|
|4H-0 回执与处置|只取 risk.ack_id、received、effective、first_zero、revoked，连同 handoff、已接受 permit.task、authorized、sent.plan、sent.wire、sent_zero、m3、ended|response 和 offer 可能被拒绝，不能据它们确认授权。首次后撤授权冻结前进定位，M3 的 H、模拟发零、上层关闭与真正退净分列|
|固定 distance_gru.py 第 11、85–88 行|估计顺序为 anomaly、recovered、rho、brake_B、margin_B、confidence、running_peak_B、movement_B|4H-0 没有这八列。由独立 Estimate 替身提供，S 形输出不代表在线真值。confidence 只作局部标签可用性信号|
|固定 sim_cobra_r3.py 第 216–218、254、264 行和 coordination_env.py 第 69 行|est[k] 在推进前保存，pos[k] 在推进后保存，中间相隔 50 ms|不用仿真 pos 作导航。只接受独立 Location。按实际采样时刻等时配对，禁止用同一行索引直接对齐|
|本轮提供的 targets 语义|ρ 预测自任一前轮轮心首次到达入口以来的质心沿坡有符号净位移除以 B|score_cobra_r3.py 不在固定包内，此项来自任务说明，未另取源。不能把 HU 当位移零点，不累计 ρ，也不用峰值、制动距离或裕度代替|
|合成上层|Start 证明新前进任务。Rebase 切换路径或坐标版本。Result 必须是同域 synthetic_upper 的 progress、passed 或 false_stop|单独进展、恢复、MOVE 和任务关闭都不等于通过。来源字段是本轮模拟契约，未验证真实通信认证、地图或传感器|

独立回放用旧 Coordinator、原夹具和原策略替身。每拍先完成控制，再向 Observer 交付只含基本类型和元组的不可变快照。接收器不持有控制器，任一返回值均不用于后续决策。输入、标记和写入错误可分别追溯，写入在回放后执行。这里验证了异常隔离，未评估在线实时调度。联测逐拍比较整个旧返回字典，包括原始和协调视图、已发来源拍、候选、待发、否决、回执、净空、授权和结束。另在替身实际调用边界保存不可变的 x、full、anchor 和 p，结束后按拍计算 SHA-256 比较。没有重写旧协调器。

## 证据、修订与坐标

1. `Journal.push(message, now)` 接收有类型的合成证据，时间以秒表示。日志保存采样或发生、到达和记录生效三时刻、修订号、身份、来源、负例原因与原始字段。每个日志使用共同单调时间轴，控制快照以 tick/20 作为当拍发生及到达时间。多时钟来源先要显式对齐。采样≤到达≤生效，严格按整数微秒同刻配对，不作未来插值。估计和位置的合成年龄上限为 0.20 s。迟到证据产生新修订，`view(as_of=...)` 与 `query(..., as_of=...)` 仍能复原旧视图。
2. 同一运行、车辆和原任务有一个 attempt_id。坐标段和首次异常依据的 ID 进一步标识片段。HU 仅取上升沿并记待核，显式异常或保护事件补充证据，恢复后再次出现异常建立新片段。接近次数只由新 Start 增加。关联后撤任务不可另起一次接近。同一域、相同 ID 和内容重发幂等，保留首次到达。相同 ID 内容不同记 id_conflict。拒绝无来源、错误身份或没有前进尝试的结果。相反证据追加并报告冲突，保留原记录。
3. 仅当定位有效、前进异常估计有效、时间和路径一致、近似直线且几何投影有依据时反推。优先前轮轮心沿坡投影。车体位置需要带来源的有符号前轮偏置。没有默认 B/2 或整轴距平移。偏航、转向、轮间差异等破坏假设时由输入方将 straight 置假。单一投影不能判定左右轮同时受影响。
4. `s_entry_hat = s_front - 0.154 × rho`，单位 m，轴距 0.154 m。合成指示量 anomaly、recovered、confidence 分别用严格大于 0.5 表示异常、恢复迹象、本地估计可用。保守接受 ρ 和预测峰值在 [0,1.6] 内，不能解释的负值、非有限值、无单位依据、错误参考点及过期量均拒绝，不裁剪成位置。没有使用真实入带条件。第一组有效配对作为该片段首估，后续逐项留存。误差闭区间不相交时记冲突，未知误差时采用合成的 0.02 m 一致性检查。冲突候选也能被单独查询。
5. 有来源的误差绝对上界为 `e_front + 0.154 × e_rho + e_geom + e_sync`。e_rho 无量纲，其余为 m。已含几何误差时不重复加。缺依据保留点、区间为 null 并标明 bounds_unknown。所有年龄、阈值、误差及跳变参数都只为确定性夹具设置，没有实机标定或统计置信含义。
6. 实测轨迹只连同一域中相隔 50 ms 的有效投影，静止点保留且计长为零。缺测断段。超过合成跳变限 0.12 m/拍的测量拒绝，等显式 Rebase 换域再建段。迟到位置同时核对已收到的前后相邻样本。授权后坐标单列为后撤轨迹。没有当拍定位的保护事件在 unlocated 保留，不能借用其他时刻的位置，也不设默认零点。

### 只读查询与归档

`Journal.dumps()` 输出严格 JSON，含版本、单位、原始事件序列和派生视图。非有限数字拒收为定位依据，保存 null 与原因。重载用 `Journal.loads(text)` 重算核对。以下代码假设已经按统一入口定位 flow4h 包，archive_text 来自 short.json。

```python
from flow4h.risk_marking.events import Journal, Route

journal = Journal.loads(archive_text)
route = Route("ramp", "slope_local", "v1", "up", "straight_test", "center")
answer = journal.query("A", route, 1.0, 1.5)
```

车辆、路径、坐标系、版本、方向、任务条件、候选通道必须全匹配。查询和轨迹覆盖统一为左闭右开 [lo,hi)，误差界为闭区间。observed_m 是前进轨迹交集的并集，anomaly_m 要求相邻端点均有同片段异常证据。inferred_m 只列反推范围内未直接观测部分，仍计入 uncovered_m。retreat_m 独立列示。返回提示、冲突、片段、原始 ID、独立尝试数及修订号。无匹配为 UNKNOWN。只探中线时左右候选均未知，二维位姿、左右轮轨迹和不确定性接口置空。不输出路线建议、转向或放行。

## 回放和判据

|合成链|控制拍数|通过记录|标记证据|接近 / 有效更新 / 轨迹段|反向模拟实发拍|
|---|---:|---|---|---|---|
|normal|6|NORMAL_ONCE|PASS_RECORDED|1 / 20 / 5|无|
|short|6|ANOMALY_PASSED|PASS_RECORDED|1 / 20 / 5|无|
|pending|6|UNKNOWN|PENDING|1 / 19 / 5|无|
|expiry|187|UNKNOWN|PROTECTION_PENDING|1 / 315 / 24|181、183|
|cancel|187|UNKNOWN|PROTECTION_PENDING|1 / 313 / 21|无|
|close|187|UNKNOWN|PROTECTION_PENDING|1 / 315 / 24|181|
|missing_ack|187|UNKNOWN|PROTECTION_PENDING|1 / 315 / 21|无|

七份相互独立的合成样例共 766 拍，各自一次接近。合计 7 条有证据的坐标段标记，含 1 条正常记录、6 个异常片段，94 个入口候选、1317 次有效更新、105 个非零长度相邻轨迹段。更新包括 Start、控制快照、接收观测与明确的上层结果。合计仅用于夹具审计，不能把平行变体当成同一路段的独立验证。两条后撤链各拒绝一次 forward_frozen，取消链拒绝两次 after_end。其他负例覆盖错域、未知来源、跳变、不可用估计、复用 ID、错误量纲、缺失定位、时序与非标准 JSON。

- 手算预期先写在 expected.py。相隔 50 ms 的三个前轮位置 1.4770、1.4847、1.4924 m 与 ρ 0.50、0.55、0.60 各得 1.4000 m。第二拍 HU 不重置。错配将偏 7.7 mm，实际错拍未生成 1.4077 m。补到同刻位置后按新生效时刻补记。独立上界 0.003 + 0.154×0.020 + 0.001 + 0 = 0.00708 m，得 [1.39292,1.40708] m。
- [1.00,1.50) m 内三段 [1.10,1.20)、[1.15,1.25)、[1.40,1.45) 并集覆盖 0.20 m，空白 0.30 m，保留 [1.25,1.40)。归档重读与重放一致。
- 100 拍申请并接受 ACK，101 撤权并模拟发零，180 交接仍发旧零，181 反向，182 M3 再发零，183 再反向，184 许可到期。181 出队前取消时为零次反向。缺 ACK 时无交接。保护、再停、退行、关闭均不增加接近次数，退净始终未知。第二个新前进任务成功通过同一风险位置时查询为 CONFLICT_REVIEW。
- 旧四条 187 拍输入在关闭标记、正常开启、定位失效和写入故障四种模式下对照。旧返回值与 M3 实际输入差异拍为 0。单独注入冻结对象改写、标记器异常和写入异常，错误均可见。取消与到期共享的 0…180 拍控制、标记和 M3 前缀相同。在线标记接口拒绝真值和未来字段。

### 首个失败与复核

首轮旧测 49/49、标记独测 27/27、联测 9/10，退出码 1。missing_ack 在第 181 拍预期保护待确认，却出现冲突。夹具错误地在无后撤交接的链注入退行阶段 ρ=0.02 与位置 1.6337 m，得到相冲突的 1.63062 m。定位推断正确保留了首候选 1.4000 m。修正新增夹具只向实际退行变体提供这组挑战，同时将原反例保留为独立测试，要求冲突仍可见。未变更旧判据。复核后再增加五项边界用例，最终 92 项全部通过。

## 命令与资源

Python 3.10.12。以下为从 overlay 或迁入仓库根执行的标准库只读入口。上行为保留的原命令，下行为统一复测，后者已包含旧测。

```bash
python3 -I -B -S scripts/user/flow4h_offline/run.py
python3 -I -B -S scripts/user/flow4h_offline/risk4h2a/run_all.py
```

定稿两轮在 B 新目录的 overlay 根使用下面的执行环境。每次只启动一个测试进程。日志保留于新目录 audit。默认运行不写文件，只有显式传入 --export 才在回放结束后创建指定的新临时目录。导出文件在定稿比对后随补丁提供。

```bash
base="$(dirname "$PWD")"
export TMPDIR="$base/tmp" XDG_CACHE_HOME="$base/tmp" CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
/usr/bin/time -f 'elapsed=%e maxrss_KiB=%M exit=%x' timeout 60s nice -n 19 ionice -c 3 python3 -I -B -S scripts/user/flow4h_offline/risk4h2a/run_all.py --export "$base/tmp/run1"
/usr/bin/time -f 'elapsed=%e maxrss_KiB=%M exit=%x' timeout 60s nice -n 19 ionice -c 3 python3 -I -B -S scripts/user/flow4h_offline/risk4h2a/run_all.py --export "$base/tmp/run2"
diff -qr "$base/tmp/run1" "$base/tmp/run2"
```

2026-12-21 上海时间 12:14:52 至 12:14:55，两轮耗时 1.57 s、1.58 s，峰值 RSS 26668、26480 KiB。两轮及 diff 均退出 0，summary.json 与 short.json 逐字节一致。summary.json 包含全部方法名、旧摘要、合成链统计、关键处置、逐拍 M3 输入摘要。short.json 是六拍无停车交互的可重放归档。打包后的空目录复测、重复安装与冲突验证记录见独立验收摘要。

## 交接和停止点

4H-1 另行核对冻结 R6 的八维估计语义、显式 STOP 与重规划、ACK、控制权、实发时钟、M3 完整前缀、真实有符号后端、连续车体与电机状态以及上层通行确认。保留 4G 原评分和 4F 恢复评分。4H-2B 需要用独立的真实仿真定位样本测量参考点、时钟误差、直线假设、入口定位、覆盖、误标、漏标和误差界是否可靠。4H-3 的探索、主动换位和绕行未开始。无物理成功结论，本次停止在联合离线交付。
