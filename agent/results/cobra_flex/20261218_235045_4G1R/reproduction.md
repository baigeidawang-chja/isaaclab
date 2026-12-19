# 4G-1R 可复核入口

在 /home/chja/IsaacLab，使用 /home/chja/miniconda3/envs/env_isaaclab/bin/python。原始根：

    /media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_4g1r/20261218_235045_4G1R

本目录仅存可审查的小文件。外盘未挂载时不要将其余目录当作匹配原始数据。记录的部署只指仿真内的本车可见格式。原始传感与物理真值、教师与纯推理、V 与 H、短窗和长窗彼此分开。测试过本机环境，不声称其它驱动和机器逐位复现。

## 只读复核

从仓库根目录执行：

```bash
sha256sum --quiet -c agent/results/cobra_flex/20261218_210900_4G1V2/SHA256SUMS
sha256sum --quiet -c agent/results/cobra_flex/20261218_235045_4G1R/SHA256SUMS
/home/chja/miniconda3/envs/env_isaaclab/bin/python scripts/user/verify_cobra_4g1r.py regress5a R4m20-L-R5M2
```

最后一条是已实跑的单槽回算。用 case_data/registry/all_vehicles.csv 内任一 stage 和 id 替换最后两个参数，非训练进程从实际原始数据核对 HU、轮询、模型三分数、argmax、实发、动作覆盖标志、停车窗和原始轨迹哈希。不读取网络日志输出作为动作输入。报告的动作误差为零，指重新计算的逐拍决策断言通过，不是动作误差损失为零。regress5a 槽 83 预计 calls=613、j=147、k=148，短窗通过且长窗不通过。若看到哈希或迟到包断言错误，请保留记录，不能据旧表补写原始文件。

本轮离线测试命令及历史真实数据环境变量：

```bash
/home/chja/miniconda3/envs/env_isaaclab/bin/python -c 'import sys,subprocess; sys.path.insert(0,"scripts/user"); from run_cobra_probe_study import PY,env_vars; subprocess.run([PY,"-m","unittest","discover","-s","scripts/user","-p","test_cobra*.py","-v"],env=env_vars(),check=True)'
```

## 物理与训练命令追溯

以下命令指迁移后的独立入口。最初三批物理实际执行的是带 --adaptive-study 的 cobra_triad.py，另有两个早期 CPU 任务使用 analyze_cobra_probe.py。精确版本以各批快照及 registry/relocation.json 为准，原入口现已恢复，勿将早期参数照搬到历史版。首次登记时工作树已含本轮原型；任务前已有的 WheeledLab、tdmpc2/tdmpc2 与编辑器数据库状态未清理。

- case_data/registry/timeline.csv 按启动时间列出所有被监督的命令行、输出目录、封存摘要、退出状态与日志位置。每项物理进程由 run_cobra_probe_study.py 发起，实际命令为 ./isaaclab.sh -p scripts/user/cobra_probe_physics.py --adaptive-study --headless --output <本批目录>。对应注册名单为外盘的 registered.json，必须先有本轮授权和未开启过的批目录。每批单独记录沉降、初态、全执行器匹配、碰撞布局、实际控制拍终点及材料审计。每个子进程独立执行，快照和启动时哈希见该批 launch.json。已封口 ID 拒绝再启动，不要删除状态或修改时间以重放。
- 物理后的子任务为上面环境中的 python scripts/user/analyze_cobra_probe_study.py <阶段> <全新目录>。audit_* 重构原始控制与停车，data* 选整轨，fit* 拟合，summary* 汇总。顺序详见 timeline，不得把命令逐条对原输出目录重跑。fit5_01/M2.pt 含三动作层及标准化，M2_state.pt 另存优化器和训练辅助头，控制端不加载后者。具体模型配置、输入索引见 registry/rounds、training/models.csv、外盘各阶段 recipe.json、*_labels.csv、*_aux.csv。只读独立回载、驾驶和留出清单由 seal_cobra_probe.py 以 candidates、freeze、verify 三个事件建立；对应的收据不可替换或重做排序。
- 物理批次目录下按 id 读取 CSV、按 slot 读 raw/extra/tiles 的分块 npy。每控制拍 100 个物理步，按 done.json 中本车 ticks 截断，不取并行车尾部。raw 零基列：0:3 质心、3:7 轮心沿坡位置、7:10 速度、10 航向、11:15 轮速、15:19 轮角、19:23 Z 载荷、23:27 斜坡目标、27:31 请求、31:35 限幅、35:39 提交、39:43 积分。控制表第 j 行时间 0.05j 秒，pending 是本拍执行的已排队提案，chosen 是下一拍才可能执行的本次决定；M1 等为 0.1 rpm 整数，不能当作同名模型 M1。接收时序见 polls.csv；原始动作与提案分别由物理和审计进程独立核对。
- 原始批哈希在各自 hashes.json；先核对该文件和时间线 seal 再核对其中数据。审核摘要区分：原始轨迹与四轮实发的联合哈希 trajectory、单独实发 wire_hash、起始物理前缀 prefix、激活时合法特征 observed_hu，以及各模型与训练标签哈希。有效轨迹可能因同配方或回载而重复，不得重复计入独立位置。时标使用上海时间，Kit 控制台内部可能显示 UTC。

## 离线出表范围

review_cobra_4g1r.py 读取开发账本与原始数据，finish_cobra_4g1r.py 的 development、traces、repeat、register、plot 分别输出开发覆盖、冻结主配方开发复测、回载浮点差异、封存检验表及选例图。属于生成审核包的代码，不用于改写已封存结果。审核请优先用只读 verify_cobra_4g1r.py。如需另行出图，在独立副本将审核目标改到新目录，物理根仍只读。图的 CSV、PDF、PNG 同名，图 1 的 x 是相对 HU 的毫秒，图 2 的 x 是相对同历史有效响应的提案毫秒，不能混用。分支选择列与冲突屏蔽列不能视为实车输入。
