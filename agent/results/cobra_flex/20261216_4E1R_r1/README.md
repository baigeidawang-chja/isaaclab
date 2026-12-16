# 4E-1R 开发证据索引

[中文实验记录与复现命令](../../../experiments/2026-12-16_cobra_flex_wheel_coordination.md)。
原始根目录：/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_wheel_coordination/20261216_4E1R_r1。
本包不含模型文件和高频物理数组。仿真数据不是实车证据或盲测结果。

## 如何查一条记录

1. 从 conditions.csv 按 id 查找，例如 O070-H4-E4。stage 是原始进程目录，slot 是数组第二维的零基索引。
   end_s 为有效截止秒，n 为 0.5 ms 有效步数。原始文件会保留批内等待及越界拍的末尾数据，任何物理
   诊断必须只取 [:n,slot]。原始时钟 t=0 在落地沉降后。每个条件全新运行，不拼接旧轨迹。
2. 原始目录下 stage/id.csv 记录每拍开始时 t、需求 ref、导航 nav、逐轮已收编码器及新鲜度、
   *_previous、*_candidate、*_ratio、*_v、*_sent、T=11 四个整数和该拍末的 pos、dx。
   FL、FR、RL、RR 对应 M1、M2、M4、M3。*_sent 是 rad/s，*_v 是量化前 m/s；
   电流为仿真模型派生量，真实 Iq 无效，不用于决策。
3. 同目录 settling.npy 独立保存 2,000 步沉降，raw_XXXX.npy 为正式分块（XXXX 表示累计控制拍）。
   每步 43 列按 [4B–4D 字段字典](../20261216_4B4D_r1/README.md)。tiles_XXXX.npy 为各槽
   四轮 × 上游/中央/下游的接触法向力世界 Z 分量（N），不能解释成切向力。
4. 分析目录 analysis/stage/id.csv 是有效 50 ms 轻量轨迹，最后区间可能不完整，不能用于确认事件。
   id.npy 是该车仅有效窗的逐物理步数组。early/step 分段载荷不得替代全窗门槛。

## 表与口径

- conditions.csv：同一行的 outcome=success 表示同拍四轮驶出且不再入带，保持在路线内且有足够后窗，
  出带后 20 个完整控制区间均达到 0.20±0.01 m/s。exit_only 只代表驶出；no_exit 只限观察满 75 s；
  route 是边界截断，short_tail 后窗不足，reentry 为再次入带。recovery_confirm_s 可在带内，
  不能代替 post_exit_confirm_s。时间单位 s，坡程、横向和进展缺额 m，航向 rad，rollback_mm 为 mm。
- wheel_timeline.csv：相对同材料 B1 的每轮首次不同候选、权限后比例、速度、报文、斜坡后目标、
  请求/施加力矩、实际轮速、质心速度和进入时刻；position_first_packet 为本车第一条不同报文时各轮坡程。
  effect_s 为目标和施加力矩两者首次差异的较晚者；lead_rear_s 为本车首后轮入带减 effect_s。
- contrasts.csv：case 减 control；cross 表示跨材料历史核对，不是干预收益。effective 表示量化后且轮端
  实际分化。动作尚未分化时不认定同维度对照有效。prefix_ok 不要求执行分化之后依然同轨。
  first_imu 与 first_nav 按绝对差大于 1e-7 首次出现计算，仅作离线差异检查。
  ratio_phases.csv 把实际权限后的比例按 3 s 起步至首前轮进入、首前至首后、首后至结束分段，
  边界落在拍内则按真实时长分摊。mean_spread 为各拍四轮最大值减最小值的时间加权平均。
  timing.csv 是主材料相同维度的 E/L 对照；T 的 L1、L2 不在本次矩阵内。
- validity.csv 分开列接触、干地、几何及单车资格；成对比较资格见 contrasts.csv。
  contacts.csv 给出 pre、early、step、common、full 五个窗口，分别为 0–5.75、5.75–7.45、
  7.45–9.45、0–30 和完整有效区间。共同窗不足不补数据。gaps.csv.gz 为各轮所有缺口索引；
  geometry.csv 是轮心入口与回穿，tiles.csv 是实际地块支撑。events.csv 包括不足 20 拍的短串。
- training.csv 按模型和材料统计有效样本、已终止和超时的完整回合以及奖励触发数。
  training_contacts_*.csv 按训练槽与回合分别计算接触，complete=False 为训练截止时的未结束片段。
  收集结束时仍可能有未结束的回合，故驶出次数不等于已完成回合数。updates.csv 的 grad 为裁剪后范数。
  各 train_*/steps_XX.csv、frames_XX.npy、loads_XX.npy 分别为逐拍结果、原始可见帧、逐步接触，
  agent_12.pt、agent_16.pt、agent_24.pt 分别为共同预算点，只回放第 24 次。
- preregistration.json 与 audit.json 记载开跑前冻结项；budget.json 由首次吞吐推算，不看学习收益。
  index.json 是真实进程命令、时间及退出码。raw_index.json 指向原始哈希清单，manifest.json
  覆盖本包内除自身外所有文件。b1_regression.csv 为相对 4E-0 有效窗口的原始回归，
  actor_reconstruction.csv 为按日志逐帧重构网络输入后对实际候选动作的 CPU 独立核验。
  NA 不是零，也不是推断成功。
