# 3C-3 接触点与材质归属接口审计

2026-12-15；只读源码与文档调查，未为此启动物理仿真。
本机 Isaac Sim `4.5.0-rc.36+release.19112.f59b3005.gl`，Isaac Lab 仓库2.0.1、
安装分发版本0.34.1；这些版本号属于不同对象，不能混写。

## 当前证据与接口能力

| 量 | 当前CSV | 本机可见接口 | 还需要验证什么 |
|---|---|---|---|
| 轮心世界XYZ、法向合力、接触布尔 | 已有 | 当前recorder/ContactSensor | 零力不自动等于真实离地 |
| 逐接触点世界坐标、法向、间距 | 无 | `RigidContactView.get_contact_force_data` | GPU、五体articulation、每轮/每地块过滤的真实返回 |
| 法向冲量/力 | 仅聚合量 | 底层`get_contact_data(dt)`，正确传物理dt | 单位、求和与原聚合值、一致采样相位 |
| 切向摩擦力、摩擦锚点 | 无 | `get_friction_data(dt)` | 非零有效数据、坐标方向、缓冲区容量；不能以轮轴反算替代 |
| 双方碰撞体/地块 | USD绑定审计已有，实际逐点无 | sensor/filter成对索引可映射预先登记prim | 一个过滤项含多个碰撞体时不可擅自恢复精确shape ID |
| 同轮同时接触两地块 | 无 | 每地块独立filter、同一步多个非空pair可作为候选 | 实际返回及材质绑定核验，不能只按轮心分类 |
| 接触数量 | 无 | pair count/start-index buffers | 容量溢出与截断检查 |
| 同一接触点寿命 | 无 | 本次接口未发现可靠持久contact ID | 可描述pair持续非空；最近邻点匹配仅估计，非真实ID |

本地直接证据：
`/home/chja/isaacsim/exts/isaacsim.core.api/isaacsim/core/api/sensors/rigid_contact_view.py`
第331行及467行的法向/摩擦接口；
`/home/chja/isaacsim/extsPhysics/omni.physics.tensors/omni/physics/tensors/impl/api.py`
第4660、4744行。默认dt=1时保留冲量；提供真实物理dt才返回力。
外层默认clone=True，直接底层调用返回内部buffer。

特别发现：本机底层两个方法共用`_contact_count_buffer`和`_start_indices_buffer`。
未来若连续调用，必须立即clone各自的count/index和数据，不能把后一次覆盖后的索引用于前一次数据。
官方仓库[issue122](https://github.com/isaac-sim/IsaacSim/issues/122)报告同类风险；
这是本地源码核对，不声称本轮已验证其对Cobra的实际影响。
摩擦锚点数量和法向接触点数量不能假定一一对应。

## 版本与原始资料

4.5网页入口本次访问失败。较新版本的
[官方示例](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/python_scripting/environment_setup.html)
说明filter对、详细接触和摩擦接口，但不能当成本机运行成功证明。
[Isaac Lab官方讨论2074](https://github.com/isaac-sim/IsaacLab/issues/2074)
明确旧net_forces主要是法向数据，后来才增加摩擦报告；不能把更新后的功能倒填进当前CSV。
[PhysX接触文档](https://nvidia-omniverse.github.io/PhysX/physx/5.4.1/docs/AdvancedCollisionDetection.html)
说明接触生成距离与contact offset的关系；SDK精确补丁版本尚未确认。

20mm contact offset不是轮胎接触斑长度，更不能用它直接扩大低附着区域标签。
轮心所在区域、碰撞体材质绑定、真正承载接触点的材质分配是三个不同证据层级。
轮轴`(T-J*alpha)/R`忽略未知损失，只是动力学估计，不提供独立的切向力闭合验证。

## 最小后续验证，当前不执行

若另获授权，先在同一Cobra资产、单个受控接缝上记录每轮对三地块的完整缓冲区，
核对法向求和、切向方向、容量与clone行为；分别比较启用/未启用详细记录的共同轨迹。
仅当这些检查通过，才用实际接触点审查0.07反复退带和轴距附近短带。
本轮继续原日志的短带研究，但所有材质时间线只能称为轮心几何估计。
