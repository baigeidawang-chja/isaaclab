# 4E-0 直行临界通行实验审核包

本包只收录仿真开发证据，不是训练标签或独立盲测。
[中文报告](../../../experiments/2026-12-16_cobra_flex_critical_passage.md)说明判据、复现顺序与结论。
外置盘目录为 `/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_critical_passage/20261216_4E0_r1`。

## 读表顺序

- preregistration.json、input_audit.json、clock.json 和 commands.csv 为预登记、版本、D-H 时钟推导和统一任务表。
  逻辑拍从 0 开始，正式物理步按执行后时刻从 1 开始。H 不提速，H 中的切换指标为同一时间对照。
- index.json 为实际启动索引与碰撞材料。conditions.csv 一行一车，时间 s、沿坡距离 m、速度 m/s，
  rollback 为 mm。NA 表示未观察到或不适用。recovery_confirm_s 是提速后在目标带内满一秒的确认时刻，
  post_exit_confirm_s 是仅使用驶出后完整拍重新计时。status_at_switch 按 FL、FR、RL、RR，U/I/D 表示上游、带内、下游。
- prefix.csv 核对同材料与跨材料共同历史，actions.csv 分开核对限速、报文、斜坡、力矩和轮速的首个差异。
  visible.csv 记录首个动作差异时实际可用输入。early.csv 记录各 B1 相对参照的离线差异，符号为 medium 减 base。
  at_switch.csv 对应第 149 拍。comparisons.csv 中各差值为干预减 B1。
  qualified 为条件级或比较级资格，不能用无工程报错代替。legacy.csv 为 4B–4D 原命令离线回归。
- gaps.csv 逐次列出每轮载荷缺口，包括极短缺口。geometry.csv 每轮为一行，记录入口回穿、贴边和回退。
  point_audit.csv 用 PhysX 按轮和地块过滤的法向力投影，不是纵向切向力或实物轮胎接触斑。
  events.csv 含所有不足串，只有确认时刻非空的串才满足原持续判据。
- traces 下每个条件一个 CSV，t 为动作下发时刻，采样/接收时间、IMU 均截至 t，轮位、轮速、质心坡程为
  t+dt 时刻，末尾可能不足 50 ms，仅供描述，不能确认恢复。sent 是各轮共同 T=11 目标，单位 rad/s。
  单轮 encoder 是收到的量化轮速，omega 是物理真值，ramp 为斜坡后目标，mismatch 是轮周减轮心坡向速度。
  lateral 是质心横向世界 Y。后轮 approach_N、strip_N、exit_N 为该区间在各地块报告的平均法向力 Z 分量。
  电流均为模型派生值，真实 Iq 无效。模型电流、地块、接触点和真值不作为限速决策输入。

## 需要单独处理的记录

- O075-B1/R/W 出现侧向离场，edge_limited 不是 75 s 右删失。side_boundary.csv 的 0.20 m 是
  离场后追加的保守评价余量，另列多档敏感性。conditions.csv 的有效窗截止于触及余量的前一物理步。
  30 s 指标保留 NA，任何分析禁止使用之后的悬空或落体数据。未驶出但完整观察到 75 s 才为 censored75。
- analysis_amendment.json 与 analysis_error.txt 记录 D-R 限速复算错误及修复。
  boundary_amendment.json 和 boundary_error.txt 记录 O075 几何核验中止原因。
- O070_incomplete_143 为外层进程中断的独立尝试，原件保留，不参与评分。
  interruption.json 记录重跑与中断前共有窗口的逐块比对。条件数不包含技术重启。

## 原始数据

批次 anchor、dry、O080、O075、O070。每批 settling.npy 是单独保存的前 2000 个物理步。
raw_XXXX.npy 的 XXXX 是累计控制拍数，维度依次为物理步、批内槽、43 个字段，沿用
[4B–4D 字段字典](../20261216_4B4D_r1/README.md)。严格按每组 effective_steps 截断，不使用同步等待数据。
points_XXXX.npy 对应同编号物理块。每行是块内零起点物理步、槽号×4+轮序、地块号、法向力 N、
世界坐标接触点 XYZ、世界法向 XYZ、分离距离 m。地块号 0/1/2 为上游/中央/下游。零力点也保留。
points_settling.npy 单列沉降期，contact_source.json 保存轮名与过滤地块路径。
原始记录、控制台、各批 seal.json 和源代码快照留在外置盘。
