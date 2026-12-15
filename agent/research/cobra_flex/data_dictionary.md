# 3A 数据字典、时间审核与论文量映射

2026-12-14。原始根目录为`D/cobra_flex_slope_strip/20261210_slope_r1`，D为现有外置盘`IsaacLabTrainingData`。新输出为`D/cobra_flex_preentry/20261214_3A_r2`。8组均实读CSV，不用汇总代替原始输入。

## 两条路径

**路径A**：`deployment_view`先选白名单，再从首包开始逐条处理；不接收文件名、运行阶段、seed、材质、几何、真值、未来命令或planner_status。运行标识只在特征完成后添加作索引。时间戳用于对齐和质量，不作为地面预测特征。

**路径B**：`analyze_cobra_slope_strip`独立读取物理真值、轮心及初态，保持原进展失效判据。完成A后才合并离线分窗和配对。B的轮心入带、干地响应、前后轴信息不返回A。

| 输入/输出字段 | 单位及含义 | 角色和最早可用时刻 |
|---|---|---|
| `reference_speed_m_s/reference_yaw_rate_rad_s` | 当前已收到任务请求 | 部署允许；不读取15s之后的未来参考来提前预测 |
| `*_command_rad_s/command_time_s` | 实际发出的量化四轮报文目标 | 部署允许；按反馈采样时刻查已发历史，不能把旧轮速与新目标直接相减 |
| `*_ramped_command_rad_s` | 驱动内部斜坡后值 | 当前特征白名单排除；仅物理执行核验 |
| `*_encoder_rad_s` | 前进正方向，0.1rpm对应0.0104719755rad/s | 部署允许；标准版整包到达时获得保持值，不假设四轮同时刷新 |
| `*_sample_time_s/*_receive_time_s` | 单轮采样/接收时间 | 增强模拟扩展；仅已到达且年龄≤0.2s可用。不是原厂T1001保证的字段 |
| `*_fresh/*_feedback_valid/*_age_s` | 刷新/有效/年龄 | 增强输入由原采样重算刷新；相同样本重复出现不增计。标准版剔除隐藏精确时间/刷新 |
| `imu_ax_m_s2` | 车体纵向比力，包含重力投影 | W+I候选；按IMU接收时间。不得用真实俯仰扣重力 |
| `imu_yaw_rate_rad_s` | 横摆角速度 | W+I候选；与当时已收横摆参考构造残差；实际独立IMU驱动仍待接入 |
| `*_model_equivalent_current_a` | 仿真提交力矩/0.30N·m/A，按轮询采样 | 候选扩展C，不是实测Iq；与同一执行器状态强相关 |
| `*_iq_a/*_iq_valid` | 真正Iq的占位及有效性 | 当前全程无有效Iq，`iq_valid=0`；特征不使用 |
| `front/rear/left/right_held_error` | 各轮采样时刻目标−编码器，再轴内平均 | 最近值保持版本；仍可能混合不同采样时刻 |
| `front/rear/left/right_error` | 已收到历史插到共同过去时刻后的误差 | 增强版；共同时间取各轮最近采样时间最小值，不向未来插值 |
| `axle_residual/lateral_residual` | 后误差−前误差／右误差−左误差 | rad/s；已扣除已知指令差。与直接目标−轮速分别保存 |
| `imu_short_change_m_s2` | 最近0.2s均比力−此前0.2s均比力 | 新量无旧阈值，仅报分布；坡度变化/俯仰仍可混淆 |
| `wheel_inertial_raw_m_s` | 同一过去0.2s窗的轮周速度增量−比力积分 | m/s，一致性诊断代理，不是地速/滑移估计 |
| `wheel_inertial_detrended_m_s` | 上式加此前不重叠0.2s比力积分 | 因果高通式诊断，不等于姿态补偿；正常提速也会产生大响应 |
| `proxy_valid/proxy_latest_receive_s` | 算术与样本是否齐全/最后可用数据到达时刻 | `proxy_valid=1`仅表示可计算。物理可解释性另用`slip_estimate_status=unknown...`，不拿数值作有效滑移 |
| `earliest_send_s` | 当前观测之后下一50ms发送拍 | 仅调度上界候选：假设计算能在下一拍前完成；不含已测硬件下行时延，不是实际报警/制动时刻 |
| `R*mean(pre,post omega)-delta(wheel_center_s)/dt` | 同一1ms物理区间轮地纵向失配 | 仅离线；沿坡坐标，位置差分有离散误差，不是实际轮胎滑移真值 |
| `target_minus_encoder_rad_s` | 物理斜坡目标−步后轮速 | 执行器跟踪诊断，不能与上行轮地失配混用 |
| COM XYZ、轮心、材质、接触、真实heading/groundspeed、进展标签 | 场景/评价真值 | 永远不进入特征白名单或检测器归一化 |

## 采样和决策的实查结果

每场30s、600控制拍、30000物理拍、120000逐轮行。内部轮序FL/FR/RL/RR对应T11的M1/M2/M4/M3；按名字核对，未假设关节ID顺序。每场600条原始`protocol.jsonl`的TX、`deployment_observations.csv`的已发目标及时间吻合；右侧符号不重复翻转。

当前第k行命令在区间开头发出，观测在末尾写出。因此本行观测不能决定本行命令。假设非零计算延迟但小于一拍，候选发送记为`observation_time+0.05`；未来3B必须另核每轮下行生效。不能从样本时间回填报警时间。

相位0增强回放中：FL/FR/RL/RR首有效时间0.05/0.10/0.15/0.10s；共同过去时刻误差首有效0.20s；轮惯代理首可计算0.55s。每轮独立更新330/329/329/329，保持270/270/269/270行，初始无效0/1/2/1行。最大年龄114ms、最大四轮跨度69ms，主机观察到的新样本最长间隔100ms。没有人为删帧；缺失测试是单测，不是实测丢包率。

8%油组前轮窗每轮35/35/35/34次更新、IMU63次；两场一致。首次对齐轴差确认时，原起点每轮已贡献2/2/2/3份新样本。当前IMU每50ms取物理数据，零已建模通信延迟，没有验证真实噪声/滤波。

标准版**不是实测回包重放**：旧`protocol.jsonl`的RX是50ms同步仿真快照，不具有真实轮询采样证据。这里另将异步保持值按50ms合包并隐藏精确逐轮时间；若假定无丢包、轮询年龄有115ms上界，则互不重叠年龄区间支持每150ms至少一次独立更新下界，每轮200次。命令在可能采样区间变化时误差为未知。该上界在真实六槽固件、丢帧或额外延迟下未证明；不满足时必须未知，不能使用本表作为硬件保证。

## 本地原厂源码核查

本轮只读`/home/chja/Downloads/Cobra_Flex0519.zip`，SHA-256：
`6963962b0985f3e0a4cc1825084f5de451181cba865cbbbcff5a09c2dc26e700`。
各成员哈希保存在`research_sources/receipts.json`。

- `uart_ctrl.h`：速度命令经`setGoalSpeed/setAllGoal`；单次和连续回报经`baseInfoFeedback`/模式设置。`movtion_module.h`在电机侧翻转M2/M3，反馈解析再恢复上位机前进正方向。
- `movtion_module.h::ddsm_ctrl_loop`实际为四个速度槽加两个位置槽；`ugv_config.h`中`DDSM_DELAY_MM=10`不等于实测每轮91ms，也不能直接用6×10ms当有效全周期，函数还有读包等待与其他任务。
- `ddsm400_fb`的0x65分支取速度、0x75取位置；未证实解析并上送实际Iq。不能把另一个电机型号分支的电流字段当DDSM400证据。
- `ugv_advance.h`标准T1001含M1—M4、左右里程（cm）和电压×100；没有核实逐轮电流及采样时间上送。
- `IMU_ctrl.h`初始化/更新为空或注释；`.ino`中`imu_init()`被注释。W+I需要独立IMU或补驱动，不假定现有固件已经提供。

## 文献量到当前字段的映射

| 方法原需求 | 本轮对应 | 差异与可用时刻 |
|---|---|---|
| R1独立轮体速度差 | 离线轮心失配；线上仅0.2s轮惯代理 | 原MoCap不准上线；代理等最后一份已到达数据，仍输出不可辨状态 |
| R2可靠性参照候选 | 编码器、已发命令、反馈质量、IMU | 原文细节未全核；本轮没有R2网络或协方差实现 |
| R3扰动估计/创新 | 指令校正轴差及短窗代理 | 缺完整六轴惯性/姿态估计状态；不称其为DOB复现或实测滑移 |

`signal_windows.csv`给分窗统计；`visibility_events.json`给首次越限、确认、下一拍及确认所用新样本数。`pair_visibility.csv`是离线干油差异；`absolute_confound_events.json`仅示范直接把同一数值门槛用于单车会遇到的正常反例，不是已经批准的报警器。

## 3A审核整改与3B新增字段

原r1/r2保持只读。整改输出独立命名`20261214_3A_review_r1/r2`，r2补充了失效帧新时间戳
在恢复时重复出现的反例。质量条件增加控制/IMU间隔75ms和轮采样间隔115ms，
不改变幅值、0.15s持续或新样本计数阈值。超限重建窗口、旧包不重复计数；
`confirmed_but_send_too_late`表示已确认但下一发送拍不早于首后轮入带，不是无异常。

3B目录`D/cobra_flex_brake_window/20261214_3B_r1`中，每次真实运行保留：

| 文件/字段 | 时间与角色 |
|---|---|
| `protocol.jsonl`的`command_time_s/tx` | 真正由离线调度器发出的T11，每50ms一条；保留原任务参考与实际零速替换的区别 |
| `brake_commands.csv` | 每轮第一次零速的发送、计划生效、实际1ms步生效时刻；不是轮子已经静止的时刻 |
| `physics_steps.csv`的`message_target/effective_message_target/target_speed` | 报文目标、下行送达后目标、原驱动斜坡后目标；后三者不能混用 |
| `pi_integral_pre_nm/pi_integral_post_nm/torque_state_pre_nm` | 同一物理步前后显式执行器记忆；仅仿真诊断，未来实机不能假定可直接读取 |
| `execution_state.jsonl` | 每拍下发前的车体、PI、斜坡、力矩及上/下行队列；用于与同材质无制动前缀核验 |
| `physics_truth.csv`的`com_world_*` | 同一base COM三维位置；不是base原点，也不是另算五体总质心；沿坡位移只用于离线评价 |
| `contact_fx/fy/fz` | PhysX法向接触合力世界分量，不包含切向摩擦合力；用作接触/法向载荷检查 |
| `deployment_observations.csv` | 原有部署白名单、已收到轮速/模型电流、IMU、时间与新鲜度；材质、坡面位置、真实地速不加入 |
| `analysis/stop_events.json` | 所有瞬时容差段、持续确认、退出及最终保持；首次满足不等于最终停稳 |
| `first_tolerance_s/stop_onset_s/confirm_s` | 第一次瞬时满足、最终保持段起点、该段满0.500s确认；旧500样本=0.499s口径另存 |
| `minimum_rear_margin_m` | 全接近/停车/保持期间入口减两后轮最前轮心位置；先越界再退回仍失败 |
| `max_forward_m/max_rollback_m/final_net_displacement_m` | 发送原点最大前冲、从此前最前位置回退、最终净位移；不是同一个量 |
| `hold_drift_m/final_one_second_drift_m` | 最终持续确认后净漂移、末1s净漂移；倒溜容许值尚无标定，不自行判安全 |
| `global_reliable_deadline_s` | 仅原起点理想下行、最早连续50ms实跑网格的末端；仍非跨条件/实机鲁棒界 |
| `verified_endpoint_s`（偏移/延迟） | 已测局部成功/失败边界；中间未全覆盖时显式标局部，不冒充连续可靠区间 |

所有制动分支以发出后6s为终点，最终确认后不足2s为未证实。0/6%分支另计同时间
无制动进展减本分支进展的通行损失。有限保持容差允许缓慢漂移，不能据此声称绝对静止。
同步/接触斑/位置误差敏感性只用来扣除轮心裕量，不把已在分支内实现的下行延迟再扣一次。
### 3B补充验收派生表

`first_confirmation_hold_pass`在最终保持条件之外要求此前没有确认后的保持退出。
`final_window_stop_success`保留最初最终恢复口径，两者同时输出，原始记录不重写。
`remaining_budget_s`仅对已完整测试的最早连续区间给值；稀疏复核的
`local_endpoint_gap_s`只是局部端点与候选发送的间隔，不是可靠等待预算。
`hold_failure_causes.csv`记录首次失败物理步的各轮速度、法向载荷、提交力矩和车体速度，
用来区分轮速/车体/横摆容差的触发者，不自动给出摩擦或数值误差因果结论。
PI积分状态、力矩和轮心地速均是离线诊断，不是已确认实机可读字段。

## 3B保持补充复核

独立输出`D/cobra_flex_brake_hold_review/20261215_hold_review_r1`。
`run_index.csv`每个分析入口有独立`run_id/repeat_id`；同一个历史物理文件的OLD和矩阵别名
不增加样本量。不同物理启动保留全部记录，按最差结果与一致性汇总，不按发送时刻去重。

| 补充字段/产物 | 定义与限制 |
|---|---|
| `physics_dt_s/servo_dt_s` | 物理求解步与执行器/报文斜坡更新周期，单位s；解耦组分别.0005/.001，非更新步零阶保持力矩 |
| `pre_time_s/post_time_s` | 原始物理区间；时长、积分、微分取实际时间，不用固定500/1000行 |
| `first_confirmation_s/hold_exits/final_confirmation_s` | 首次满.5s确认、确认后保持退出次数、最终持续确认；原阈值不变 |
| `events.csv` | 首次确认后的每个连续越限串；很短的重新入容差不一定重新满.5s，所以串数可能大于保持退出次数 |
| `hold_violation_duration_s` | 首次确认后任一严格条件失败的物理区间宽度总和；不平滑，不删除单步 |
| `*_excess_distance_m` | `R*sum(max(abs(omega)-.2,0)*dt)`，仅超过轮速阈值部分的轮周累计位移，不是车体滑移距离 |
| `*_alpha_rad_s2/*_di_nm_s` | 同一物理步前后原始轮速/积分变化除以真实dt；为离线诊断 |
| `*_mismatch_m_s` | 轮周区间平均速度减轮心沿坡位置后向差分；世界位置真值、差分和浮点精度限制，不作为可部署滑移真值 |
| `force_estimate_mean_n` | `(submitted_torque-J*alpha)/R`简化轮轴动力学估计；未直接测得切向轮地力，不由法向接触合力冒充 |
| `event_windows` | 每次越限前后至少.25s原始轮端、车体、报文与部署接收数据；异常临近记录边界时保留实际可用长度 |
| `historical_grid_coverage.csv` | 已测全通过、已测全失败、重复冲突、尚未验证，显式列出缺失发送拍 |
| `all_repeats_worst_case.csv` | 同条件独立物理启动的最差结果；确定性重复不称独立随机试验 |
| `long_hold_metrics.csv` | 发送后.5/1/2/6/10/20/30s与相邻区间统计；近1/5s净位移率不是瞬时速度平滑后的验收 |
| `raw_violation_run_count/confirmed_hold_exit_count` | 前者数原始连续越限串，后者只数已满0.5s确认之后的保持退出；后者另列累计值，不能混用 |
| `hold_event_sampling_capture.csv` | 按异常内真实采样时间追踪模拟报文及fresh有效上层接收，剔除持有值重复计数；不是硬件实测通信 |
| `stop_establishment_metrics.csv` | 首次进入容差至首次持续确认前的峰值与越限时长；避免确认延迟把早期异常排除出分析 |
| `post_tolerance_excursions.csv` | 首次进入容差至结束逐轮峰值、越限串及超限轮周位移，包含尚未建立保持阶段；无确认不能解释为零异常 |
| `matched_time_phase_dynamics.csv` | 相对发送时间固定区间内的轮速/法向载荷/力矩/积分/接触统计，用于跨步长相同物理时窗对照 |
| `unbraked_reference_progress.csv` | 对已有无制动参照复用冻结50ms进展判据的额外数值敏感性检查，不新增场景或改变历史事件 |
| `passage_loss_status` | 超出30s原无保护参考留空不可计算；不延拓末行或虚构无保护轨迹 |

所有阈值验收仍用原始物理真值；异步量化轮速是不同的候选部署证据。
模型电流仍为扭矩/Kt派生量，真实Iq无效。有限30s观测不证明无限时间稳定。
