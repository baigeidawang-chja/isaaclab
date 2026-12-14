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
- [R7a安全过滤综述](https://arxiv.org/abs/2604.02401) 和 [R7b gatekeeper](https://arxiv.org/abs/2508.09963) 提供继续名义控制/备用动作的分离思路；本轮只核摘要，未复核全部证明。未知入口、状态误差无界和坡上保持未验证时，不得移用形式化安全保证。先做3B，不增加在线求解器。

## 当前取舍

优先顺序为：时间/质量适配 → 指令校正的轴间残差 → 可禁用的IMU短窗证据 → 原始创新保留与可信度管理 → 持续统计基线。模型电流单列增量研究。扰动状态、学习可靠性或GRU必须在相同输入/误停预算下胜过简单模块才保留。

3A支持“存在值得开发的早期轮速证据”，尚不支持“IMU融合一定更优”、风险泛化、短带放行或安全停车。本人可能的研究贡献应落在经过消融验证的因果证据、通信/制动预算及正常通行约束，而不是给已有算法换名。
