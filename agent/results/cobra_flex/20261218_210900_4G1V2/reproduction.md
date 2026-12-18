# 4G-1 V2 复核入口

本次安装与数据根均按本机实际路径。以下命令从仓库根执行。**复核不要求、也不会启动新的仿真**。

```bash
cd /home/chja/IsaacLab
PY=/home/chja/miniconda3/envs/env_isaaclab/bin/python
DATA=/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_4g1/20261218_210900_4G1V2
"$PY" scripts/user/verify_cobra_triad.py first A-S09-F0 A-L-F0
"$PY" scripts/user/verify_cobra_triad.py second Am-S09-C5 Am-L-C5 Ap-L-C5
"$PY" -m unittest discover -s scripts/user -p 'test_cobra_triad.py' -v
```

## 离线完整性说明

执行履历：`run_cobra_triad.py external known` 的首次外部启动被信号中断后以同一命令重启；只计第二次完整执行。已分别运行 `cpu audit_external summarycheck5` 和 `cpu audit_known summarycheck6 summary`。summary_01 的最后一行因统计对象本身已含 id 而写回执失败；保留报错，改用独立的 `"$PY" scripts/user/recover_cobra_report.py` 核查 63 个先前完成阶段和全部审核明细，直接归档完全相同的输出表到 summary_02。该修复入口只能完成一次，不能在已关闭根重启。核验使用与汇总相同的 pandas 输入解析及往返精度输出读取，所有列精确相同。名称带 Task 但未开 task 的五个技术重复只出现在原表，正文依据 checked 表。jobs.csv 是汇总之前的完成清单；异常查 registry 下的批次目录和 closure.json。

```bash
mkdir /tmp/cobra4g1_legacy
PYTHONPATH=scripts/user:$PYTHONPATH "$PY" agent/results/cobra_flex/20261218_210900_4G1V2/legacy.py /tmp/cobra4g1_legacy
```

该命令核对 24 个旧对照和 1 个前缀反例，不执行任何模型或修改源数据。对应 checked/legacy.csv、legacy_delta.csv、prefix_exception.csv。trajectory 为 43 列物理数组和四轮实发拼接的 SHA-256；prefix_hash 仅指前 10,000 个物理步。配对错误表中的 1em6 表示 10 的负六次方。时间索引按 (i+1)×0.0005 s。最后以 archive_cobra_triad.py export/close 输出核验包和结束状态，不签发后撤。PNG/PDF 经逐张检查；本机 pdftoppm 有 libtiff 版本及嵌入字体类型警告，已核对中文和坐标可读。

## 只读权重重建与实发检查

从仓库根执行以下独立 CPU 检查。载入日志中的真实历史，不产生物理动作。第一段返回 S09 的 PROBE / PROBE / GO，L 的 PROBE / STOP / STOP。批次内逐车完整的执行器与反馈核对使用第二段，而非只靠这三帧。

```bash
export PYTHONPATH="$PWD/scripts/user:$PYTHONPATH"
"$PY" -c 'from run_cobra_triad import path, read, digest
from cobra_flex.triad import Trial, controller, encode, choose, ACTIONS
import numpy as np
import torch
torch.set_num_threads(1)
with torch.no_grad():
    for car in ["A-S09-F0","A-L-F0"]:
        r = next(Trial(**p) for p in read(path("reload")/"registered.json") if p["group"]+"-"+p["road"]+"-"+p["method"] == car)
        net = controller(r)
        record = np.load(path("audit_reload")/(car+".npz"))
        x = encode(record["f"], record["u"], r.variant)
        np.testing.assert_array_equal(x.numpy(), record["x"])
        live = record["active"]
        y = net(x[live]).numpy()
        np.testing.assert_allclose(y, record["logits"][live], atol=1e-8, rtol=0)
        print(car, [(j,ACTIONS[choose(net(x[j:j+1]).numpy())[0]]) for j in [136,145,146]])'
"$PY" scripts/user/verify_cobra_triad.py external H1-S09-F0 H1-L-F0 H2-L-F0
"$PY" scripts/user/verify_cobra_triad.py vtask V-S09-F0Task V-L-F0Task
"$PY" -m unittest discover -s scripts/user -p 'test_cobra*.py' -v
```

## 出版图复算

以获取原始批次数据为前提，实际使用如下排版入口。原 finalize 模板图例与标题有重叠，改为另存出版版，纳入 C4、按车分行显示实发动作，并过滤前述五条误标重复。以下两个目标目录须未创建。

```bash
"$PY" agent/results/cobra_flex/20261218_210900_4G1V2/publication.py /tmp/cobra4g1_devplots --development
"$PY" agent/results/cobra_flex/20261218_210900_4G1V2/publication.py /tmp/cobra4g1_valplots
```

工程异常取证：原 vtask 封存时监督程序写 progress 缺少 ID 导入，物理退出 0、监督退出 1。原脚本摘要及报错见 case_data/registry/vtask。后续补了导入；receipt 的原始摘要与现文件不同，不再次运行。H 组遭信号中断的轮次和前缀逐车 SHA 见 registry/external_01。只使用 external_02 作完整评分。每次启动的完整路径均在该轮 launch.json，不能把首次部分结果接到第二轮。

verify 支持加 `--check-files` 逐个重算整批 SHA-256。默认核对清单、模型、逐车 CSV 及原始物理数组重建的通信和动作。运行记录中的 `stage` 是批次名，`id` 是同批唯一车辆键；需同看 batch，不能用相同 id 覆盖前一次结果。找到目标 CSV 的示例：`$DATA/first_01/A-L-F0.csv`。其中 t 是决策时间，imu/已收包和决策为步前，pos/dx 为执行后。pending 来自前一拍。看到 STOP 提案不要把该行当作首个零包。

## 封存批次与训练配置

- 真实执行命令和退出状态见 case_data/evidence/jobs.csv 与各 `$DATA/<folder>/{launch,exit}.json`。批次命令由 scripts/user/run_cobra_triad.py 监督，继承 run_cobra_grid.env_vars 的 Conda 与原 HU 依赖，按 240 s 监督、PAUSE、GPU 互斥和磁盘条件运行。每个目录有 console.txt、hashes.json、snapshot、done.json。版本基准和 T0 见 registry/preregistration.json。新授权才可另建批次，不能把已关闭根作为重跑目标。
- 从旧 A 源提取 history，首训 fit0，首车 first；forks、errors、correct、second 分别处理邻拍、单次替换、首轮纠偏和再次纠偏；third、fourth 为慢速、传统对照、初始化、输入消融、完整路径策略及复驱反例等。试验计划由 design_cobra_triad、study_cobra_triad、schedule_cobra_triad 生成，封存的 `batches/<stage>/registered.json` 是实际用到的逐槽权威输入，含教师开关、接收延迟、部署权重及摘要。逐车前缀由原始数据重新计算，不用在线时钟发号。
- 每次训练命令为 `"$PY" scripts/user/analyze_cobra_triad.py <fit阶段名> <独立输出目录>`，仅在运行器授权、尚未锁定候选且有本轮真实数据集时允许。训练样本在各 history/data* 目录下的 demonstrations.csv；用 source、id、j、k、cut 追溯旧或新轨迹，verified.csv 为准入，paths.csv 记录整段筛选。训练目录中 recipe.json 是超参数和输入阶段，input.json 是来源哈希；windows.npz、*_labels.csv、*_curve.csv、*_predictions.csv、*_init.pt、*.pt 逐一对应原始窗口、样本/掩码、每步优化、末步分数、初始化和末步权重。checksums 见各级 hashes.json。
- `$DATA/audit_<stage>_01/<id>.npz` 内 f、u、x、active、logits 分别为 40×23 已收窗、40×4×2 右移命令窗、网络原输入、调用标志和三项分数。使用同批 polls.csv、timings.json、reports.json、acks.json 复核各包和撤权。raw、extra、tiles 以块尾拍数命名，按文件名升序拼接后以 slot 切片，再只取 done.ticks[slot]×100 个物理端点。沉降单独存。物理列顺序见 scripts/user/cobra_triad.py 与 audit_cobra_triad.py。
- 先锁定 candidates.json 才打开 validation；rank.csv 按 V 主种子和预登记短窗规则排序。freeze.json 将胜出方案、输入、代码、评分和后续计划绑定。reload 是单独进程；verified_reload.json 记录其 A 组权重、实际报文和物理哈希逐一相等。external 与 known 仅执行冻结清单，不重新拟合。任务监督结束后不刷新租约，不用旧进程继续运行。
- 全部曲线源表及图见 case_data/charts；重画调用 plot_cobra_triad.py 的函数或 finalize_cobra_triad.illustrate(src,out)，src 为外盘已核实 summary 阶段目录，out 取新的独立路径。复核不要覆盖原件。

## 一处工程勘误及补跑

22:28:53 锁定 F0，主冻结 SHA-256 为 `e5b266c31f664f5e52f5dd3f368e4d2f461fa9ec7b3b20d63a7f7cf9ea16fed1`。原 schedule_cobra_triad.freeze() 中给 V 的 5 条附加任务只加了 Task 名称，未打开 task。A 的十条、原 V 排名、H 及旧况配置均核对无此错误。reload_01 中五条 V 逐车与 validation_01 对应 Pure 报文、物理轨迹哈希完全相同。原文件保留，不能用于声称任务系统撤权。首次冻结清单未改动；在开 H 之前另封同一 V 的任务复核，只改 task=True。补充封印见 case_data/registry/vtask_amendment.json。

实际命令履历（本批关闭后不得再次启动，下列为审计，不是追加仿真许可）：

```bash
"$PY" scripts/user/repair_cobra_vtask.py seal
"$PY" scripts/user/repair_cobra_vtask.py execute 10cb893f076a87af063c1cab143f007c1e2783877573e0d9ac5dd653a8a28b30
"$PY" scripts/user/run_cobra_triad.py cpu audit_vtask
```

所有正式结果按 **batch + id + task** 读，绝不按 id 的字符串推断 task。V 的系统结果只读 vtask_01。汇总原始 all、main、handoff 和配对明细均保留重复证据。用于论文的去重主表取 checked/unique_policy.csv，命名错误单列 checked/mislabeled_repeats.csv；脚本先断言重复轨迹和实发哈希一致。另提供关键动作和前后各邻拍记录、原始横摆率单位复核以及纠偏修复/回退表。复算至新的非既有路径：

```bash
"$PY" agent/results/cobra_flex/20261218_210900_4G1V2/inspect_records.py "$DATA" /tmp/cobra4g1_recheck
```
