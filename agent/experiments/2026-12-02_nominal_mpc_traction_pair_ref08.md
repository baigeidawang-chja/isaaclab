# ref08 末窗带内指标与低附着名义 MPC 配对实验

日期：2026-12-02，Asia/Shanghai。本机 Isaac Lab 单环境、headless 仿真；这是高附着名义 MPC 基线的**材质扰动诊断**，不是已验证的低附着控制策略，也不把轮速差当作滑移真值。

## 数据与实验控制

- 高附着基线 `H`：`/media/chja/CE54D158C95990271/IsaacLabTrainingData/traction_protective_control_nominal_mpc_longitudinal/20261126_chapter2_ref_m05_p08`。直接读取既有 `steps.csv`，没有重跑或覆写 `H`。
- 本次低附着根目录 `D`：`/media/chja/CE54D158C95990271/IsaacLabTrainingData/traction_protective_control_nominal_mpc_low_traction/20261202_ref08_mu020_015`。有效运行的原始 CSV、预测 JSONL、metadata、运行时环境、配置快照及控制台日志在 `D/{smoke,formal,supplement}/`。
- 仅将平面地面及同步的仿真默认材质静/动摩擦从 `0.8/0.6` 设为 `0.2/0.15`，组合模式仍为 `min`。这两个数是仿真材质配置，不是测得的轮胎-地面有效摩擦系数。任务默认平地配置未改。
- 保持参考序列、seed 42（B3 为原基线的 seed 43）、单环境、初始静止且航向 0、规划航向 0、无观测噪声、0.05 s 控制周期、MPC、动作限幅与车辆 USD 不变。17 个有效配对的初态数组最大差为 0；运行时环境配置去掉静/动摩擦字段后逐项相同；WheeledLab 动作实现哈希相同。各次核验、CSV SHA-256 见 `D/pair_analysis/pair_checks.json`。
- 本机 `main` 提交 `087e56800925`；三份冻结模型/MPC/转向配置 SHA-256 分别为 `78fe257a39f108a103c0a0edb3dcc1afb53aff3b861bcac9926cfca7a28da3f3`、`7d6f9fe16082d59e416e7a841fbb233adbb6c0827d4ad84300678680a4ceaf38`、`16104c2c3febad5921d21d9d1989191cd2ee574c5d8c78325d319af778090ac0`。实际 USD `/home/chja/myproject/car_no_damper_04.usd` SHA-256 `28c56b286c78df43a6f9d06a9f9393be205f9b3279211b5c05b14b95ee7a5940`；WheeledLab Ackermann 文件 SHA-256 `7603e541e56b564f351e85d76e312ddf7a177bf55d9c73190e812b3a8e4e3355`。本轮工作区改动和源码副本见 `D/provenance/`，原有不相关脏文件未清理。
- 运行版本：Isaac Lab 0.34.1、Isaac Sim `4.5.0-rc.36+release.19112.f59b3005.gl`、OSQP Python 0.6.5/native 0.6.3、Torch 2.5.1+cu124；RTX 4060、驱动 570.144。本机已验证，跨机器待验证。

## 指标口径

每个平台/阶跃阶段以指令时刻划段，只取有效的执行后车体纵向速度；目标容差为 `|v_actual - v_ref| <= 0.05 m/s`。末 1 s 用 `(T-1 s, T]`，完整 8 s/16 s 阶段均为 20 个 0.05 s 采样。`final_1s_in_band_fraction` 是带内点数/20；`final_1s_longest_out_of_band_s` 是该窗口最长连续离带点数乘 0.05 s。另记 `stage_longest_out_of_band_s`（整段最长连续离带）以区分起步瞬态。这个离带“时长”是采样占用时长，不是首末采样时间跨度。原 MAE/RMSE、有符号末段误差沿用 `参考 - 执行后实际车速` 的旧口径。

`D/pair_analysis/high_ref08_stage_metrics.csv` 包含原 ref08 **19 次、42 段**全部新增指标；`low_stage_metrics.csv` 包含有效低附着 17 次、36 段；`paired_stage_metrics.csv` 只包含可比的 36 段。`coverage.json` 明列缺失，不能把配对表缺行当成零误差。图 `01_plateau_band_comparison.png` 与 `02_representative_speed_traces.png` 在同目录。

## 完成状态与结果

| 工况 | 低附着实际状态 |
| --- | --- |
| B1–B3 短测 | 3/3 完成，各 80 拍；相同 seed 及不同 seed 的物理轨迹逐拍一致，属技术重复 |
| F1–F7 定速 | 7/7 完成，各 160 拍 |
| S1、S2a、S2b、S3 | 4/4 完成，分别 1120、480、480、960 拍 |
| S4 `0.8→-0.5→0.8` | 两次相同参数启动均在写出 CSV 前静默结束；评估子进程退出码 0，但无 metadata/steps，**不计有效配对** |
| L_F7_0、L_S2a_2、L_S2b_2 | 3/3 完成，分别 320、640、640 拍 |
| L_S4_2 | 与 S4 同一序列，在写出 CSV 前静默结束，**不计有效配对** |

17 个有效低附着运行共 6,000 拍，其中正式矩阵 11/12 次、26/29 段、4,160 拍。全部求解状态为 `solved`、零回退、无提前终止/自动复位，均以 `evaluation_horizon` 结束。高附着 19 次均有原始结果；正式 S4 和长保持 L_S4_2 的高附着数据仍在高附着表里，但没有对应低附着统计。

共同的 26 个正式阶段，末 1 s 带内采样占比**阶段均值**高附着 93.27%，低附着 5.77%；低附着 21/26 段完全没有带内采样。末 1 s 最长连续离带时长的阶段均值从 0.048 s 增至 0.887 s。整段速度 MAE 的阶段均值从 0.0284 增至 0.1608 m/s。它们是同一工况矩阵的描述性均值，阶段并非独立试验重复。

| 定速工况 | 参考 m/s | 高附着末 1 s 带内占比 / 最长离带 s | 低附着末 1 s 带内占比 / 最长离带 s | 低附着末 1 s 实速均值 m/s |
| --- | ---: | ---: | ---: | ---: |
| F1 | -0.50 | 90% / 0.10 | 0% / 1.00 | -0.6741 |
| F2 | -0.25 | 100% / 0 | 15% / 0.45 | -0.3139 |
| F3 | 0 | 100% / 0 | 0% / 1.00 | +0.1735 |
| F4 | 0.30 | 100% / 0 | 0% / 1.00 | +0.4886 |
| F5 | 0.50 | 95% / 0.05 | 0% / 1.00 | +0.6722 |
| F6 | 0.60 | 75% / 0.20 | 0% / 1.00 | +0.7379 |
| F7 | 0.80 | 80% / 0.05 | 25% / 0.35 | +0.8566 |

同一 `0.8 m/s` 参考在低附着的末 1 s 带内占比分别为 F7 25%、S1 第 4 段 55%、S2a 第 3 段 15%、S2b 第 3 段 40%，可见进入条件相关的响应差异，不能只用一个“低附着稳态误差”概括。S3 的两次直接正反换向，执行目标过零后车体确认过零的延迟从高附着各 0.10 s 增至低附着 0.90/1.00 s；相应两段末窗带内占比均从 85% 变为 0%。低附着 F3 在零速参考下仍有 +0.1735 m/s 的末窗均速，低附着停车也未满足原容差。以上现象不证明滑移率、接触力或摩擦系数真值。

## 失败边界与复现

S4 的第一次、等参重试及 L_S4_2 的原始日志分别为 `D/formal/S4.console.log`、`D/formal/S4.retry1.console.log`、`D/supplement/L_S4_2.console.log`；两个 `.result.json` 保留 `complete=false`。控制台最后只有环境建立/执行器告警，无 Python traceback、无逐步日志；因评估器在运行结束才写 CSV，无法从现有记录确定退出拍数或根因。不能断言是低附着失控、MPC 不可行或 GPU 故障。下一步应为该序列增加逐拍持久化/原生崩溃诊断后重测；在取得有效轨迹前，不给 S4 性能结论。既有 USD 缺失 contact prim 的 FixedJoint 错误与执行器双限值告警仍存在，未修改资产。

在仓库根目录执行；将 `H`、`D` 替换为上文绝对路径。运行器拒绝覆盖既有工况：

```bash
./isaaclab.sh -p scripts/user/test_nominal_mpc_longitudinal.py
./isaaclab.sh -p scripts/user/run_nominal_mpc_longitudinal.py --root "$D" --phase smoke --ground-static-friction 0.2 --ground-dynamic-friction 0.15
./isaaclab.sh -p scripts/user/run_nominal_mpc_longitudinal.py --root "$D" --phase formal --ground-static-friction 0.2 --ground-dynamic-friction 0.15
./isaaclab.sh -p scripts/user/run_nominal_mpc_longitudinal.py --root "$D" --phase supplement --case-json agent/experiments/2026-11-26_nominal_mpc_ref08_supplements.json --ground-static-friction 0.2 --ground-dynamic-friction 0.15
./isaaclab.sh -p scripts/user/analyze_nominal_mpc_traction_pair.py --baseline "$H" --low "$D"
```

上面 formal/supplement 在 S4 家族会按完整性检查以非零状态结束，这是**实际运行结果**，非可直接得到完整 12 工况矩阵的成功命令。每次真实启动命令在对应 `*.launch.json`，源码/配置哈希在 `D/provenance/inventory.json` 和逐次 metadata 中。结论限定于本机、这一个低材质设定、固定初态与参考序列；没有调 MPC、PPO、执行器或资产参数。
