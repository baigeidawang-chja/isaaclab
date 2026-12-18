# Cobra 方法溯源与模块拆解（3A，2026-12-14）

依据执行书 v1.1 §13。研究问题不是辨认地面名称，而是：**仅从已收到的本体历史，能否在首后轮入带前形成可靠、及时且不过度停车的证据？** 本文件不是外部算法复现报告。

## 证据等级与检索记录

`literature_matrix.csv` 区分全文/源码核查、出版社摘要、元数据和待核项。2024—2026 文献为 R1、R2、R4a/b、R5、R7a/b、R8；R3、R6 与 C1—C5 是直接相关或经典对照，不伪装成最新论文。全部外部实验数字仍属于作者平台，不能当作 Cobra 的表现。

本轮检索式包括 `2024 2025 2026 proprioceptive wheel slip estimation inertial encoder disturbance observer`、`Learning-Aided Wheel-Encoder Reliability Assessment`、`Road friction coefficient estimation under low longitudinal lateral and combined excitation`、`Active excitation regulation for tire-road friction estimation`、`2024 2025 2026 robot proprioceptive failure prediction early detection slip anomaly causal`，以及执行书给出的 DOI/作者代码。先核 DOI 和原文，再沿参考文献查经典方法。未宣称穷尽全部前沿研究。

访问记录与固定副本：外置盘本轮 `20261214_3A_r2/research_sources/receipts.json`。包含四篇 arXiv 全文、五份 Crossref 出版者登记元数据、作者固定提交的 README/许可证/三个源码文件及 SHA-256。可用 `scripts/user/audit_cobra_preentry_sources.py` 在新目录复核；未编译、运行外部项目，也未安装依赖。作者 README 的 Rosbag/视频 Google Drive 链接已定位，但数据未下载验算，因此不写“已复现”。

IEEE R2 的 DOI 能解析，Crossref 已确认题名、作者及2026年11月出版；IEEE 页面遇 JS/WAF，未取得正文。本轮不把执行书中可靠性分级的描述升级为已验证公式。R4/R8仅核出版社摘要/引言与登记信息。部分网页批量访问长时间无返回，终止后改用公开原文和固定源码的有超时下载；未绕过访问控制。未找到代码不等于作者没有代码。

## 引用链，而非算法拼盘

1. **R1 → C1**：[R1](https://arxiv.org/html/2610.33735v1) 的 §III及参考文献[20]引用 [Kaess等 iSAM2，ICRA2011](https://www.cs.cmu.edu/~kaess/pub/Kaess11icra.html)。轮速与 IMU/MoCap 因子图估计的地速比较，再提取累积失配、时延、Welch谱特征。独立地速和充分激励是关键资源；去掉动捕不能保留原方法的可观测性。本工程仅借鉴“响应不一致”，没有复现其地面分类器。
2. **R3 → C2**：[R3](https://arxiv.org/html/2209.15140v2) §IV-B、V及参考文献[16]直接引用 [Barrau/Bonnabel 的不变 EKF](https://arxiv.org/abs/1410.1465)，期刊版本为 TAC2017。R3增加滑移扰动状态，使用 `y_enc=R^T(v+u)+noise`、`du/dt=-alpha*u+noise`，再形成创新与检测。论文 §V-D 的可观测性结论依赖 `alpha>0`；§VII明确衰减和协方差含经验设计。不能直接套到未知坡面上的持续共同滑移。
3. **R6 → C3**：[PrePARE](https://arxiv.org/html/2208.00322v1) §III和参考文献[17]指向 Liu/Ting/Zhou 的 [Isolation Forest](https://research.monash.edu/en/publications/isolation-forest/)。随机隔离用于筛选稀有片段，人工回放核验后才训练预测器。文中的居中1秒窗用于离线候选标注，不是 Cobra 在线特征的许可；四足步态切换也不等于四轮停车。
4. **另设比较，不捏造引用边**：[Page1954](https://doi.org/10.1093/biomet/41.1-2.100) 的 CUSUM 是本课题选择的持续偏移基线；[Cho2014](https://aclanthology.org/D14-1179/) 是 GRU 来源候选。不是声称 R6 引用了两者。未来比较持续阈值、CUSUM、简单统计模型，再决定是否增加单向 GRU。

## 一个最小可观测性反例（本项目推导）

将 R3 简化到一维并暂假设加速度已知：`x=[v,s]`，`v_dot=a`，`s_dot=-alpha*s`，编码器测得 `y=v+s`。观测矩阵的前两行是 `[1,1]` 和 `[0,-alpha]`，行列式为 `-alpha`。当 `alpha=0`，同样的常值轮速可以对应不同的真实速度和常值滑移。强制指定衰减可以获得模型意义上的估计，但不等于传感器增加了独立信息。实际还存在未知重力分量和偏置；当前只有纵向比力/横摆通道，不能照搬完整三维惯导的前提。

这解释了本轮为何保留 `slip_estimate_status=unknown_gravity_pitch_bias_not_separable`：短窗代理数值存在，不代表滑移速度可信。它也解释了为什么低激励时应允许“证据不足”，而不是让网络猜一个摩擦系数。

## 作者代码拆解与工程替换点

固定 [UMich-CURLY/slip_detection_DOB@94895314d995c0ea2ba8877ccfe141310159a3a1](https://github.com/UMich-CURLY/slip_detection_DOB/tree/94895314d995c0ea2ba8877ccfe141310159a3a1)，MIT许可已核实。以下是源码阅读，不是移植或运行结论。

| 作者文件/函数 | 核实的机制 | Cobra应保留/替换什么 |
|---|---|---|
| `src/system/husky_system.cpp::step` | 取已到达队列；IMU传播后轮速校正；按扰动大小放大轮速协方差 | 保留原始创新和降权原因；Cobra四轮异步，不能先平均成无来源整车速度 |
| `src/estimator/body_estimator.cpp::propagateIMU/correctVelocity` | 时间差传播，使用前一份IMU；按观测校正 | 明确样本/到达/决策时间；不能用本拍末观测决定本拍已发命令 |
| `src/core/InEKF.cpp::Propagate/CorrectVelocity` | 扰动按指数衰减；创新含`R*y-v-u` | 衰减率独立验证；现阶段不宣称有完整姿态、偏置与滑移估计 |
| `husky_system.cpp::slipEstimator` | 实现中检测用经验常量协方差；与理论统计量的标定不能混为一谈 | 不复制阈值4.642、Husky噪声或指数权重数值；按Cobra整段正常反例校准 |

若以后实际复制代码须保留 MIT 声明。当前新增代码为本项目的因果特征和离线分析，不包含该 C++ 实现。

## 前沿工作的适配结论

- [R4a 低激励摩擦估计](https://doi.org/10.1016/j.conengprac.2023.105742) 将轮胎半径/刚度与非线性滤波结合；[R4b 激励调节](https://doi.org/10.1016/j.conengprac.2026.107139) 同时考虑估计需要和稳定性上限。价值在于约束“何时有信息”，不是证明当前闭环小误差足以辨认附着。Cobra上层始终速度模式，不能迁移力矩注入接口。本轮不执行主动探测。
- [R5 稳定性学习](https://arxiv.org/html/2507.12731v1) §III-C/IV-C实际输入为六轴IMU加GPS差分得到的二维速度，8×200窗；标注来自视觉稳定性代理。可借鉴离线监督和在线输入分离，但不能把它当成本项目已具备的纯本体风险预测器，也不能用仿真真实地速填补GPS输入。
- [R8 顺序轨迹融合](https://doi.org/10.1016/j.actaastro.2024.03.046) 提醒多滤波器共用传感器时需处理互相关。本项目模型电流由同一PI及力矩响应产生；它与编码器历史不是独立信息源，不能把两路分数相乘制造置信度。
- [R7a安全过滤综述](https://arxiv.org/html/2604.02401v2) 和 [R7b gatekeeper](https://arxiv.org/html/2508.09963v1) 提供继续名义控制/备用动作的分离思路；3A只读摘要，3B已核正文的集合定义与切换机制，未复核全部证明。未知入口、状态误差无界和坡上保持未验证时，不得移用形式化安全保证。

## 当前取舍

优先顺序为：时间/质量适配 → 指令校正的轴间残差 → 可禁用的IMU短窗证据 → 原始创新保留与可信度管理 → 持续统计基线。模型电流单列增量研究。扰动状态、学习可靠性或GRU必须在相同输入/误停预算下胜过简单模块才保留。

3A支持“存在值得开发的早期轮速证据”，尚不支持“IMU融合一定更优”、风险泛化、短带放行或安全停车。本人可能的研究贡献应落在经过消融验证的因果证据、通信/制动预算及正常通行约束，而不是给已有算法换名。

## 3B补充：备用停车与有限时间证据

本轮检索围绕`backup safety filter stopping distance delay mixed friction slope holding`，
按原文和作者来源补充C6-C8、R9-R10。固定访问副本和失败回执位于
`cobra_flex_brake_window/20261214_3B_r1/research_sources`。未运行外部算法。

**R7a → C6 → 本项目的等待预算。** R7a比较MPS、Backup CBF和gatekeeper；
[Bastani MPS §III](https://arxiv.org/html/1905.10691v3)检查执行一次名义动作后是否仍能由备用策略恢复。
适配点是“多等一拍不能免费”：Cobra应把观测到达、下一发送拍、报文生效和执行器动态分开。
不迁移其已知完整状态、安全集合或学习策略。当前真值试验给物理上界，不能让未来在线模块读取入口距离。

**R7b/C7 → 保持集合。** [gatekeeper定义2/4](https://arxiv.org/html/2508.09963v1)要求备用集合正向不变；
[Wabersich/Zeilinger式5及假设4.2](https://arxiv.org/html/1812.05506v4)要求预测末端进入可持续安全集合，
不只是速度瞬间接近零。Cobra仅检验发送后6s、确认后至少2s，且停稳允许小速度与漂移，
不能据此宣称无穷时间保持或形式化安全。后续可复用已验证备用动作、质量门控和保守误差预算，
不必先引入QP、CBF或网络。

**C8与现有执行器。** [Astrom/Rundqwist1989出版记录](https://www.lu.se/publikation/df54a5f6-da7d-46e1-8c90-205fb41bfc06)
是积分饱和经典出处。原扫描PDF最初文本解析失败，补充下载后已逐图核对第1694-1695页
的回算框图、跟踪时间常数和观测器解释；副本及渲染页保存在`research_sources_supplemental`。
具体离散实现仍以本地`actuator.py`为准：
`tau_req=Kp*(omega_target-omega)+I`，`I_dot=Ki*e+(tau_clip-tau_req)/T_aw`，
提交力矩经5ms一阶响应。未饱和时回算项为零；普通积分记忆、重力与接触重分配导致的回退
不能一概称windup。清零I会改变坡上保持力矩，故3B严格保留I及在途命令。

**本项目自行推导，不归于文献。**

`m*v_dot=sum(F_i)-m*g*sin(theta)`；`J_i*omega_dot_i=tau_i-R*F_i`。
理想无滑动时`m_eff=m+sum(J_i)/R²`，可用一维PI和力矩响应预测停车的量级。
混合附着需要逐轮`|F_i|<=mu_i*N_i`和电机限制同时满足；不能用平均mu替代后轴的保持作用。
上坡重力有利于停止前进，却促使停后倒溜。瞬时满制动力的距离只作乐观下界，
不是冻结速度环的承诺。实际前冲、回退、积分与力矩由1ms日志验证，模型不重新拟合。

**通信来源。** 原厂`Cobra_Flex0519.zip`的`setAllGoal`仅更新四个目标，
`ddsm_ctrl_loop`轮流执行四个速度与两个位置槽，`DDSM_DELAY_MM=10`，反馈读取耗时未界定。
所以50ms上层报文不等于四轮同时生效。22.75ms槽为既有模拟采样假设，
50/100ms为一/两控制拍敏感性，不是实测下行延迟；已有分支中的延迟不得再扣一次。

**评价代价。** [R10](https://doi.org/10.1017/S0263574724000262)在机械臂协作场景比较停机与流程代价，
这里只借鉴评价维度，不借用机械臂参数或安全阈值。Cobra正常可通行0/6%分支另报
同时间无制动少走距离、额外停车时长和回退；不把一律停车当成最优保护。

## 3B补充复核：离散化、摩擦与零速保持

检索日期2026-12-15。检索词包括`PhysX5.4.1 solver timestep friction TGS`、
`Isaac Sim4.5 simulation fundamentals`、`zero velocity PI friction slope holding`、
`NASA Richardson oscillatory convergence verification validation`。来源快照与失败回执见
`cobra_flex_brake_hold_review/20261215_hold_review_r1/research_sources`。未运行文献算法。

**版本限制先于推论。** 本机IsaacSim4.5.0-rc.36，`omni.physx`扩展106.5.7。
旧场景导出证实GPU TGS、增强确定性关闭、稳定化开启；8个位置/4个速度迭代来自资产。
4.5和106.5归档网页访问未成功，不能拿latest文档当本机已验证行为。
另读[IsaacSim5.1.0官方基础说明](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/physics/simulation_fundamentals.html)
的物理/渲染时间与残差章节；只作明确标版本的概念参考，不假定其残差API存在于本机4.5。
另核[PhysX5.4.1动力学官方说明](https://nvidia-omniverse.github.io/PhysX/physx/5.4.1/docs/RigidBodyDynamics.html)
的接触摩擦和求解器章节，作为有明确版本的机制参考，本机SDK补丁版本未独立识别。
接触约束和迭代会影响低速运动；这不自动证明某次尖峰是错误。
本轮不改求解器、接触参数、稳定化或迭代数，只比较预登记步长。

**数值验证不等于物理验证。** [NASA/NPARC收敛教程](https://www.grc.nasa.gov/www/wind/valid/tutorial/spatconv.html)
追溯Richardson与Roache。其条件是受控离散化及渐近误差行为；本项目不是CFD网格问题，
仅借用多分辨率与误差分层方法。轮地接触的状态切换和布尔保持结局非光滑，
两档相似不证明收敛，三档非单调也不能强行外推“零步长真值”或套用收敛阶。
NASA2016[Simulation Credibility](https://www.nas.nasa.gov/assets/nas/pdf/papers/NASA-TP-2016-219422_and_JANNAF-GL-2016-0001.pdf)
提供验证、确认与不确定性分层；确定性重复不替代实机验证，非单调细化不强作渐近收敛。
物理步长和PI更新共同变化时先标耦合，再用固定1ms伺服的半步长对照区分。

**零速与静摩擦经典来源。** [Canudas de Wit等1995 LuGre](https://doi.org/10.1109/9.376053)
描述预滑动、滞回和低速摩擦记忆，是“相同速度不代表相同摩擦状态”的经典反例。
本项目PhysX刚性Coulomb接触不是LuGre，未新增刷毛状态、Stribeck参数或补偿器。
仅把静动态转换列为待检机制，不从法向波动唯一推断静摩擦切换。
与C8积分回算区分：未触限时anti-windup项为零，积分记忆仍可能改变维持力矩。

**坡上保持文献的迁移边界。** [Kim/Kwon2022](https://www.mdpi.com/2076-0825/11/11/339)
§2.2与§5、图16/17分析未知坡面静态平衡及零速保持。其两轮倒立摆依赖姿态平衡，
输出为轮端力矩和俯仰参考，不可直接移植到四轮全速度模式Cobra。
可复用的是“速度跟踪、静态平衡、持续位置保持分别验收”的方法，不是该文控制器或数值。
2024电动车hill-hold检索主要返回专利和电机热退额方案，本轮未将其当同行评审效果证据。

**因果分层。** A时间离散、B接触状态/摩擦、C积分及力矩响应、D轴荷转移可以共存。
同状态精确重复和固定伺服半步对照分别检验随机性与离散化；法向力/PI同现只支持耦合解释。
没有切向力真值、内部接触锚点状态或合法单变量接触试验时，唯一根因保留未知。
未来停车保持模块必须先取得独立依据与授权；本轮不开发上层补偿策略。

## 3B-R补充链路

详见[3BR方法论](3BR_methodology.md)。新增N1 Small Steps → N2 XPBD，用于分离
求解步长与伺服更新，而非推荐修改物理模型；S2/S4约束数值可信度声明。
N3 ODrive官方级联结构 → C8积分回算，解释速度模式与位置保持的边界，
不能把其他驱动器的力矩前馈接口移植成Cobra已知能力。
R3扰动状态/编码器质量 → C4持续统计，与跨步长轴差证据互补；
N4首次归档403，随后出版社另一入口核读§3–5，确认RTK监督与随机样本划分；
仍未复现算法，不直接沿用其数据划分或零速滑移比定义。
N5/N6支持工业坡道及污染存在的应用动机，不支持当前油污参数已实测。
研究流程继续为原始来源核查、模块拆解、因果输入审计、冻结基线、消融反例，
最后才判断是否构成研究贡献。本轮不新增保护控制器。

## 3C-1需求条件化链路

详见[3C1方法论](3C1_methodology.md)。M1的执行动态、差速运动学和贝叶斯残差分层，
沿其原始引用追溯Seegmiller2013、Mandow2007、Murphy2012；M2在指令空间描述稳态能力。
M3/M4的轮土暂态/条件化模型不能把砂土系数迁入硬地。已有C7安全过滤只提供组织思想，
不解决缺失地速、未知未来指令和不可靠位置保持。这里没有复现外部算法或新增控制器。
方法次序应为时间质量→因果残差→给定需求下的能力→代价与备用可行性，不能反过来
用未来失效标签强迫早期本体信息区分尚未收到的任务指令。

## 3C-2：信息质量与牵引潜力

详见[3C2方法论](3C2_methodology.md)。T1沿UKF、轮胎模型灵敏度和贝叶斯网络，
最有用的是证据不足时不更新，而非照搬环境先验。T4/T5追溯力-滑移参数辨识所需激励，
不把小残差等价于已知最大摩擦。T2沿Newton力平衡和运动残差，但依赖LiDAR独立地速、
平地及足够激励；Cobra坡面/混合附着不能直接套加速度除以g。
T3以独立测力和载荷测量核验牵引，强调模型反算不能自证。现只实现离线分析，
没有实现上述估计器、主动激励或保护控制。

## 3C-3：变化证据、任务风险与不可辨识性

详见[3C3方法论](3C3_methodology.md)。L2沿Adams/MacKay2007的run-length递推，
以广义Bayes/score matching改善异常值影响；并列Page1954 CUSUM和Lorden1971/原著GLR。
先建立独立干地的指令条件残差，再比较变化检测，不把配对差值当单车输入。
L1的逐足解码溯源Miki的循环belief估计，但视觉/地形输入与Cobra约束不兼容。
L5/L6追溯HMM/POMDP、条件熵及任务相关观测；只迁移问题分层，不搬已知转移模型。
若历史前缀相同而未来结局不同，则构成信息边界，不是网络容量问题。所有新模块仍为候选，
本轮只实现统计和因果证据审计；不执行探测、保护、训练或节点4。
实际3C3长短带在共同入口处已分化，全干地也有差异，故不声称已建立9.15s相同
历史的长度反例或真实长度识别。先核验接触与数值输入，再谈序贯检测的物理可迁移性。
3C1相同历史/不同未来需求证据保留为独立逻辑参照；不能用更复杂模型消除信息不足。

## 4A-1：差速执行与地面约束分层

论文原标题及路线以v3为准；4A-1是当前授权，以上“不得节点4”为历史边界。
具体原文和审计见`4A1_motor_and_dynamics.md`。Mandow2007沿Martinez2005的ICR近似
研究实际轮速至车体运动；Kozlowski/Pazderski2004分运动学、动力学、驱动层；
Yu等2009进一步将剪切发展、驱动限制和速度环纳入并作平台实验。
本项目据此分开“报文/轮序正确”“实际差速建立”“车体横摆建立”“稳定跟踪”“恢复”。
PI离散状态分解与接触外力矩平衡是当前诊断工具，不是新增保护控制器。
下一阶段必须独立审查电机与刚性接触假设，再谈ICR辨识和普通导航反馈价值；
不能用运动学有效轮距吸收千倍执行差，也不能把PhysX锚点当实轮胎接触斑测量。

13组诊断已完成：实际差速建立环节首先失败，长平台未解除；有接触力矩抵消及
转矩受限证据，但全程接触与微小位姿/速度积分一致性仍受限。
因此暂不进入ICR拟合或上层闭环调参；本轮只交付模型审计与候选单变量验证方案。

## 4F-2A｜序列监督与可归因性

[Cho 等，2014，第 2 节](https://aclanthology.org/D14-1179.pdf) 的门控状态提供跨窗记忆机制；本工程使用 PyTorch 单向 GRU，非翻译模型复现。40 帧间跨度 1.95 s，按 0.05 m/s 目标只有 97.5 mm 名义行程。记忆可以保留接管后的发令史，不能还原预热窗以前已丢失的入带深度。
[Ross 等，2011](https://proceedings.mlr.press/v15/ross11a.html) 说明动作改变未来观测时有别于独立同分布学习。这里采用真实分支后果筛选的加权序列监督；没有可以任意查询的专家，不是 DAgger、PPO 或最优控制。先校验示范能否成立，再谈训练与闭环。未执行的模块只算方法设计。

## 4F-2A-R｜运动证据与学习归因

沿用 F2A1 的单向门控记忆与 F2A2 对闭环分布偏移的警示。
[AdamW 原文](https://arxiv.org/abs/1711.05101)讨论解耦权重衰减，并不提供本任务的学习率或停止标准。
同一 P01 从出生实跑不同发包后缀，按已观察后果、接触掩码和同可见前缀唯一动作做监督。
标签来自模拟器实测，不来自在线专家或实机示教。时间与计数只进对照和离线审核。
外层中断从实际兑现后才可观察；教师隐状态不传给实跑车。统计单元是物理入口，不是拍数。
运动退出、严格联合承载和相对定时/计数的额外收益是三项不同假设。
见 [执行、损失及反例](../../results/cobra_flex/20261217_212119_4F2AR/methods.md)。
