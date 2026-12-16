# 4A-1 电机、差速动力学与接触模型审计

本轮为诊断，不采用下列文献控制器或修改冻结物理量。资料查阅2026-12-15；
仿真结果另见4A-1实验记录。理论推导、原始资料、模型假设和实机证据分别陈述。

## 官方电机与工程假设

[DDSM400官方资料](https://www.waveshare.net/wiki/DDSM400)列出额定25.2 V、工作9–28 V、
额定100 rpm/0.15 N·m、空载400±20 rpm、堵转0.30 N·m、整机236 g。
[Cobra Flex官方资料](https://www.waveshare.net/wiki/Cobra_Flex)列出底盘9–12.6 V供电、
受电压影响的空载180 rpm和整车最高0.53 m/s。其“0.15Nm/V”文字有单位歧义，
不能当作转矩常数；0.228 m轮距也不能覆盖当前USD的0.153 m物理轮心距。
官方说明独立悬挂，而冻结五体模型没有悬挂和轮胎柔性。这是模型简化，不是本轮改造授权。
Wiki防护限制意味着泵房湿滑应用仍需实机防护适配，不直接声称现平台适合浸水。

| 参数 | 当前值/来源 | 证据分类 |
|---|---|---|
| 最大转矩 | .080 N·m，baseline.json最早提交0b6c34526 | 明确仿真假设，没有硬件辨识依据 |
| 原Kp / Ki | .006 N·m/(rad/s) / .010 N·m/rad，同提交 | 初始等效力矩PI，不是原厂速度环 |
| 当前Kp | .012，config.py的kp_x2；节点0/1对照后用户采用 | 仿真候选筛选，有限工况验证 |
| 响应 / AW | .005 s / .050 s，同初始基线 | 仿真假设，非测得延迟 |
| 空载转速 | 18.8495559 rad/s=180 rpm | 整车Wiki工况类比，非本机电机测量 |
| 速度相关包络 | 上限T0 clip(1−ω/ω0,0,1)，下限−T0 clip(1+ω/ω0,0,1) | 类直流电机等效包络，未辨识FOC能力 |
| 求解器关节上限 | 1 N·m、50 rad/s | 与显式.080包络分开，运行时审计 |
| 轮惯量 | USD绕轴1.6373237e−4 kg·m²，armature=0 | 资产作者设定；实际旋转部分待测 |
| 模型电流 | 提交力矩/.30 | 派生量；实际Iq=NA、valid=0 |

历史源核对命令：`git log --follow -- .../cobra_flex/baseline.json`及
`git show 0b6c34526:source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/cobra_flex/baseline.json`。
首次配置本身已明确将.080、PI和线性包络标记为假设，没有找到试验拟合或额定参数换算链。

[NXP AN13038，2020，§3.1及3.5](https://www.nxp.com/docs/en/application-note/AN13038.pdf)
解释FOC的电流约束、逆变器电压约束与弱磁区。可复用的是约束分层，不是其电机参数。
自行推论：已调节的q轴电流决定电磁转矩，而母线电压约束高速可实现电流；
因此不能把最大转矩按12/25.2线性缩放，也不能把.30直接填入Cobra模型。
当前速度PI直接输出力矩，既没有实际电流环、母线压降、热限流，也没有实测再生制动能力。
实际到货需多电压、正反转、驱动/制动象限的轮速—负载—电流试验，独立辨识限流、
速度环带宽、延迟及转动惯量。官方“可读电流”不等于已经证明实际Iq及ESP32上行路径。

## PI时间耦合：本工程自行推导

记FL/FR/RL/RR为四轮顺序，半差D(x)=(FR+RR−FL−RL)/4，
共同分量C(x)=四轮平均。离散执行器为：

```
e = target_ramp - omega_pre
T_request = Kp e + I_pre
T_limit = clip(T_request, lower(omega), upper(omega))
I_post - I_pre = dt_servo [Ki e + (T_limit - T_request)/T_aw]
T_post = T_pre + (1-exp(-dt_servo/tau)) (T_limit-T_pre)
```

非更新物理步保持I和T，不重复积分。若四轮实际速度近相同、量化小、AW未激活：
`D(I) ≈ Ki B/(2R) ∫yaw_ref dt`。固定π/2给约.03353 N·m，
所以改变速度同时缩短转弯时间，并没有独立扫描最终差动积分量。
精确分解分别积分理论参考、解码报文、斜坡目标、实际速度及AW修正；
积分必须取伺服更新步，不能把.5ms与1ms混用。
请求限矩时间的常误差估计 `(T_cap−I0−Kp e)/(Ki e)` 只用于量级：
它忽略.5s过渡、实际速度变化、共同力矩和AW，不能作为实际响应时间。
目标同速后，如果实际左右速度也相同，差动积分可能继续残留；不允许为了恢复而清零。

## 横摆力矩与共享附着：本工程自行推导

整车系统COM由五个实际刚体COM按质量加权，不直接拿base_link COM替代。
`M_drive=−Σ y_i Fx_i`，`M_resist=Σ x_i Fy_i`；接触锚点位置和力都旋转至同一车体系。
整车外部力矩只计轮地作用，电机与车体的反作用是内部传递，不能再叠加一次。
`Fx_est=(T_submitted−J_w alpha)/R`只是轮轴简化估计，未知损失和三维耦合未实测。
系统角动量包含各体自转项和COM平动的轨道项。10ms瞬时接触与100ms角动量变化
可以比较量级和偏差，不能声称完整冲量闭合。

共享附着使用 `Fx²+Fy² <= (mu N)²`。分配给纵向后可用横向上界为
`sqrt(max((mu N)²−Fx²,0))`，不能同时令纵、横力各自满mu N。
理想满侧向抵抗量级 `mu mg L/2` 为静摩擦约1.435 N·m、动摩擦约1.076 N·m；
这是条件上界，不是转向启动必需值。四轮.080绝对限矩的理想差动驱动上界约.657 N·m，
转速包络、共同推进需求及共享附着会进一步约束它。上界比较不能单独证明真实车辆不可转弯。

刚性平面简化还给出一个可检验的约束解释：前后轮心侧向速度分别为
`vy + yaw_rate*L/2`和`vy - yaw_rate*L/2`。若两轴侧向均被静摩擦约束为零，
只能有`vy=yaw_rate=0`；滚动条件同时要求左右实际轮速相同。
因此正确的差速命令可以在速度PI中积累误差，却暂时由接触反力平衡而不产生实际差速。
这不是先验认定求解器错误，也不是轮速映射标定问题；要看真实记录中的接触力、
共享摩擦容量、限矩与角动量是否相容。四轮滑移转向必须克服侧向约束而允许局部滑动，
“各轮都没有侧滑”不应被当作转向质量目标。

指令映射和历史日志的半径保留.03724474087357522m；独立USD圆柱schema为.03725m，
相差约0.0141%。轮轴力的辅助反算使用schema半径并在表中列出，
不修改历史映射或原始失配列。二者的小差异不能解释千分量级的差速实现比例。

## 可核验文献链

### Mandow等，2007
*Experimental Kinematics for Wheeled Skid-Steer Mobile Robots*。
[作者原文](https://babel.isa.uma.es/_utils/downloads/logdownloads.php?f=downloads%2Fjafma%2Fpapers%2Fmandow2007ekw.pdf&t=pdf&u=jafma)。
Pioneer P3-AT、轮胎/路面变化，外部运动估计辨识左右ICR及速度缩放；
输入编码器和外部参考，输出近似运动学映射。滑移转向必须存在侧向相对运动。
与本项目兼容的是“实际轮速到车体运动”的第二层标定；本轮第一层实际差速尚未建立时，
不能靠无限放大表观轮距解释或标定。该方法不证明当前接触力，也不能移用其平台参数。
上溯Martínez等2005履带ICR方法；经典等效差速映射不等于刚性无滑移约束。

### Kozłowski、Pazderski，2004
*Modeling and control of a 4-wheel skid-steering mobile robot*，AMCS14(4),477–496。
[期刊原文](https://www.amcs.uz.zgora.pl/?action=download&pdf=AMCS_2004_14_4_5.pdf)。
本地期刊直链未返回PDF，使用[数学期刊原文归档](https://matwbn.icm.edu.pl/ksiazki/amc/amc14/amc1445.pdf)
取得并核对全文；下载来源和SHA保存在外置盘primary_sources索引。
分运动学、动力学和驱动层，使用摩擦及电机模型、反步/Lyapunov设计；其验证以仿真为主。
可复用层级诊断和力矩平衡思想，不采用控制器或把其摩擦系数当Cobra标定。
ICR运行约束与轮地简化是假设，不能证明真实圆柱接触必然正确。

### Yu、Chuy、Collins、Hollis，2009
*Dynamic Modeling of a Skid-Steered Wheeled Vehicle with Experimental Verification*。
[IROS原文](https://vigir.missouri.edu/~gdesouza/Research/Conference_CDs/IEEE_IROS_2009/papers/0407.pdf)。
改装Pioneer、独立电流测量与PID；将剪切位移相关接触、滚阻、电机饱和和速度环一起建模。
支持同时考察地面约束与伺服历史。剪切发展模型上溯Wong类地面力学，
不是瞬间满库仑摩擦。其DC电机/减速器、轮胎和实验地面不同，不能直接移植参数或
认定Cobra FOC是直流电机。互补于Mandow的运动学描述，而非替代接口审计。

### NVIDIA PhysX / Omni Physics
[PhysX5.4刚体文档](https://nvidia-omniverse.github.io/PhysX/physx/5.4.0/docs/RigidBodyDynamics.html)
说明接触patch、至多两个摩擦锚点及TGS联合摩擦处理。
[PhysX5.1材料标志](https://nvidia-omniverse.github.io/PhysX/physx/5.1.0/_build/physx/latest/struct_px_material_flag.html)
区分跨步摩擦误差记忆与patch分配；不能据此断言本机存在“二倍摩擦”缺陷。
本机Isaac Sim4.5/Omni Physics106.5.7，与在线文档版本分列；本地张量接口源码及
实际scene配置为执行依据。没有改变strong-friction、迭代或接触参数。
刚性圆柱边缘法向点与真实柔性胎斑并非同一个模型，几何镜像不能保证离散支撑逐点镜像。

## 可否证融合假设与后续最小验证（仅计划）

4A1-H1：目标正确但实际差速未建立时，执行误差与IMU可将故障定位到运动执行层，
但不能单独辨识限矩、接触阻力或低附着。悬空/落地同指令和长平台是本轮检验。
4A1-H2：固定角度使低中速最终差动积分近似相同；长平台改变时间后若仍不能转，
“只要等久就能完成”的解释被反证。限矩与横向抵抗相互耦合，不预设唯一根因。
4A1-H3：wheel差速已建立而IMU横摆不足是另一状态。当前目标残差+实测轮速差+IMU
可分层描述，不能把模型电流当独立新证据，更不能将配对真值当已实现单车检测器。
4A1-H4：高附着圆柱接触和未辨识电机能力可能共同构成死区。下一轮需先核实
电机包络、旋转惯量与胎斑模型，再单变量对照；不能先靠改轮距或上层横摆反馈掩盖。
13组结果和候选最多6次单变量矩阵已写入
[4A-1记录](../../experiments/2026-12-16_cobra_flex_differential_diagnosis.md)：
先接触选点/数值相位，再独立包络/接触轮廓验证；本轮未实施任何候选修改。
悬空通过、落地不通过，支持执行层分层诊断；长时间仍失败，反驳单纯等待即可转向。
这些证据不能唯一识别电机或轮胎模型错误，也不构成实机或在线分类器验证。
