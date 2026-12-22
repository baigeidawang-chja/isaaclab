# R2B 复核索引

运行号 `20261222_145815_4HFASTR2B`，活动窗口 B。详细结论见 [研究记录](../../../experiments/2026-12-22_cobra_flex_4HFAST_R2B.md)。使用 V1 的纵向许可链，不是 V2 验收或部署授权。

## 只读复核

原工程根目录，原外盘在位。以下命令不启动模拟或改模型。verify 重读每个完成批次的退出索引、原始文件哈希、控制包、原始物理及实际接收时序，复算每个分支和独立 CPU 回载；不再训练或选模。

```bash
PY=/home/chja/miniconda3/envs/env_isaaclab/bin/python
P=scripts/user/cobra_r2b
export COBRA_R2B_ID=20261222_145815_4HFASTR2B
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PY" -B -m unittest discover -s "$P" -p 'test_p2.py'
"$PY" -B "$P/verify.py"
```

## 历史运行路径

以下记录是本次已授权隔离实验的运行顺序，不在本 ID 重跑。原始数据根 B：

`/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_4hfast_r2/B/20261222_145815_4HFASTR2B`

- `split.json` 是第一批前写入的抽样规则、排除名单、模型与验收口径。先用上述 Python 的 `run.py init` 建独立目录。每批由 `run.py` 持有 DATA/.cobra_4g0.lock，周期性查 PAUSE、真实进度续租、空间与 A 通告，再用 `./isaaclab.sh -p scripts/user/cobra_r2b/sim.py --headless --out <B/batches/tag>` 启动；绝不可绕开互斥直接调子脚本。封存后不能再用本 ID 开物理批次。
- 各批启动参数（包括 manifest）、墙钟、退出码和索引摘要见 runs.csv；`plans/` 各行顺序为分组、起点序号、场景、命令、方法、探测系数。源文件按各批 `launch.json:sources` 映射到 `B/sources/<sha256>`。单次启动按 cases.csv 的 batch、slot 找 `B/batches/<batch>/slotNN/control.jsonl` 与同目录分块 npz，物理步 raw/extra/tiles 每区间 100 行，控制步 wire/rx 各一行。`settled.npz` 单列。核 `exit.json`、`done.json`、`runtime.json`、`filters.json`、`timings.json`、`pose.json` 和 console.log。完整分场、接触和停车事件在 `B/reviews/<batch>.json`。
- 每批结束 `run.py analyze <tag>`。按 pilot、screen、search、first、corpus 完成后，`run.py fit`、`run.py selector`、`run.py shadow train`。其后 validation 运行及分析完成，执行 `policy.py` 中的 validation()、`run.py shadow reserve`、`run.py shadow val`，然后 `run.py freeze`。GRU/MLP/GRU_no_ref.pt 在 `B/fit`，归一化与权重摘要见 normalization.json，三输入头分别见 selector.json、selector_single.json。训练样本以 index.csv 为准。
- 一次性测试签封 `freeze.json` 的 SHA-256 为 `aa38f7718ddbcc7ab3587f2916090396cda9355d920da31d852148f067749263`。完整计划见 test_plan.json，预定 `run.py test heldNE`、`run.py test heldLF`、`run.py test heldT`，每批同样先验完整性。`run.py shadow test` 只用 B1 自然时序。最后 `verify.py --record`、`run.py report` 导出；`run.py close` 关闭本轮，exchange/B_result.json 供 A 只读。

## 如何看表

- 表文件在 handoff/，学习表在 fit/。cases.csv：分车结果，time 为包含尾窗或处置的观察时长；passage 是原任务，protected 是处置，不可相加作通过率。S4 的 rear_mm 以最靠前的后轮到入口的最小余距计，负值表示已越过；front_mm 为末帧最小双前轮净空，并不自动表示退净合格。contact.csv 为原 C、异常筛查、停车及交接细项。
- natural.csv 按条件配 B1 和 Y0。test_contrasts.csv、development_contrasts.csv 以同起点同命令配 Y0 和动作分支。admissible_prefix 是严格前缀，comparable 另要求全臂无严重异常且未出界；strict_triplet 仍需另查。gain 要求配对且接收变化及时，eligible_gain 再排严重异常。road_loss、rear_loss 是保守原始行为差，不自动代表因果归属。0 次有效误停时 rate 为 NA。
- test_outcomes.csv 中 single=S3+SR；all 汇总行与各组成行重叠。YL 的 not_run 不是零次失败。selection_replay.csv 的 dev_positive 是开发阈值影子，validation_rule 为验证选出的建议，实际发令见 actual_YL_intervention 和 cases.csv。预测指标在 predictor_summary.csv；raw/eligible 是首次原始亮灯/可评分新亮灯的拍号，hit 只按第一次，漏报与删失可重叠。50 ms 一拍，k 拍提议最早 k+1 实发。
- 接触失败数据仅为仿真行为分析。相同前缀分支不是独立起点，正例数小，不做随机总体推断。
- 测评后 `post.py` 仅补充分析，`post.py --publish` 生成小包及 B_result.json。supplement/ 中的 independent_table.csv 是逐场景、时序、控制链分层表，common_history.csv 对比不可辨识前缀，observed_vs_branch.csv 核查同一选择下不同物理回放。handoff/summary.json 的 first 字段取字典枚举顺序，按实际运行先后的首例以 B_result.json 为准。所有测试开启前的受控源码仍按 freeze.json；补充导出器未参与仿真或训练。
