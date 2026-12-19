# 4G-1R2 | 审核与复算

批次：`20261219_131831_4G1R2`，起点代码 `49c8e6f186c03dd53ada5ea795e0c9c93d3f89e9`。
[中文结论与失败案例](../../../experiments/2026-12-19_cobra_flex_4G1R2.md)。
以下外盘子路径均相对
`/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_4g1r2/20261219_131831_4G1R2/`。
历史目录只读，未运行传统控制对比或消融。

## 从原始数据核验

在本机仓库根目录、同一外盘挂载下执行，**只读**，不用启动 Isaac Sim。
第一条从本车实收包和历史命令重建 HU、特征、隐态、提案、待发和实发，并对 H 的全物理流重算接收器、导航、承载与行为。
第二条输出逐位配对、PPO 摘要及前缀碰撞，不覆盖现存表。

```bash
/home/chja/miniconda3/envs/env_isaaclab/bin/python -B scripts/user/audit_cobra_r2.py verify anchors V2R reloadDev H2R H2R_edge
PYTHONPATH=scripts/user /home/chja/miniconda3/envs/env_isaaclab/bin/python -B -c 'from report_cobra_r2 import ROOT,results,training,approach_prefixes; print(results(ROOT/"H2R")[1]); print([(v["stage"],v["n"],v["delta"]) for v in training()]); print([r for r in approach_prefixes() if r["positions"]>1])'
```

- `receipt.json`：最终权重相对路径和 SHA-256，标准化 center/scale 随权重，唯一候选选择和回载结果、存储及分组。外盘 `preregistration.json` 为最初快照；存储变更授权和实际迁移见 `transfer.json`。以 `closure.json` 和 `manifest.json` 为关账依据。
- `ledger.csv`：进程和退出状态。每个外盘阶段的 `launch.json` 有实际命令、输入权重、种子、位置、延时、配置和源码哈希；`snapshots/<SHA>.py` 逐版去重保存。`console.log`、`usage.jsonl`、`exit.json` 保留故障及资源记录。运行器不允许重开已关闭批次，复算不要重放 launch 命令。
- `fit.csv`：warm 与开发修复，paths 含重用，非独立样本数。外盘 `provenance.json` 列明实发来源和筛选；只将有确认且无复驱的部分失败 L 用至首次中断前，标记 prefix_only，绝非整车成功。命令重构 MAE 的 packet 单位为 0.1 rpm。动作分支仅作开发监督，未进入 on-policy 采样。
- `ppo.csv`：每行一个新鲜在线整批和一次更新；sample 是随机采样，pure 是更新后关闭探索的另一批真实驾驶，三元数为 [车辆数, 行为通过数, 含 C 通过数]。梯度、KL 和损失为末个 epoch；各 epoch 和逐车奖励见各批 `batch_00/update.json`。奖励向量依次是后轴损失、复驱、短停、通行/误停、有界运动增量和慢行/抖动。训练逐物理步大数组不落盘；V 及开发控制日志用 0.5 ms 在线评分，非全物理重算证据。
- `replay.csv`：逐批独立复算，recomputed 列为有完整物理流且重算一致的车数，非决策拍数。H 的逐车 `car_*.npz` 含沉降、0.5 ms 原始状态、各块承载和 50 ms 实收/指令，按 `vehicles.json` 记录索引无损读取。接触过滤器、地块实测边界、实际位姿、时序见 filters、surface、pose、timings JSON。
- `approach.csv`：前 5 s 原始物理和实收包分别按内容 SHA 分组，检查不同起点是否完全相同，不证明不存在近似历史或可辨识。限本轮有对应记录的车辆；历史示范用来源审计。
- `*_cars.csv` 和 `*_pairs.csv`：um 为微米；hu、limit、proposal、zero、redrive、first_normal_k 及带 j/k 后缀的列均为零基 50 ms 拍，乘 0.05 转秒。front、front_down、rear_geom、rear_tile、confirm、first_break、exit、local_exit、recovery 为秒；front_down 是任一前轮曾在带上承载后仅下游承载的首个物理端点。D 不代表实际材质变化。margin_mm、lost 用于 L；非 L 后轮通过是正常通行。NA 是未发生或不适用。bypass 为 HU 未开，非网络 GO。first_normal_k 为恢复导航同包，recovery 则是共同出口后的实际速度恢复确认。
- C 为载荷资格，behavior 为行为，success 须二者同时通过。pair 的 joint 还要求同起点同通信的短带和 L 都通过；两类短带共用 L，严禁重复计数。S09 单独十块边界批，不与主批配对。额外通信两处不是新增起点。first_*_diff 是离线配对的第一处差异，不是网络输入、因果贡献或单车报警时刻。
- `tail_checks.csv`：H 的补充核对。首零余距取首零 k 生效前一个物理端点的后轮轮心最大坡程与入口之差（入口减坡程），不是全窗最小值。第一整轴载荷间断取四轮 raw[:,19:23] 超 0.01 N 的逐轴 any 首次未同时成立时对应的前轮位置。速度恢复之后从 round(recovery/0.05) 拍开始数非零实发包严格低于导航包的拍数。release_to_zero_s 是首次恢复至导航同包后到首个零包的时间，没有该次序则 NA。
