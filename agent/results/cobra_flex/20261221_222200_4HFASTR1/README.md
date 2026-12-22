# 20261221_222200_4HFASTR1

[中文报告](../../../experiments/2026-12-21_cobra_flex_4HFAST_R1.md) · [六场景](six_cases.csv) · [阶段](segments.csv) · [实发首差](six_contrasts.csv) · [原始索引](slots.csv)

外盘：`/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_4hfast_r1/20261221_222200_4HFASTR1`。权重、逐拍通信、0.5 ms 端点及视频只留外盘。正式演示不用于选模。

|批次|开始（上海）|耗时 s|进程码|slot 数|
|---|---|---:|---:|---:|
|pilot|22:25:19|78.8|0|14|
|flat|22:26:46|54.3|0|4|
|solid|22:27:45|53.8|0|4|
|train|22:28:45|97.7|0|50|
|val|22:30:25|85.0|0|30|
|retreat|22:31:57|97.2|0|4|
|testdata|22:34:28|85.9|0|30|
|pair|22:36:03|279.6|-15|5|
|pairB1|22:40:55|305.5|0|1|
|six|22:46:12|775.6|0|14|

- registration / frozen / manifest 是预登记、冻结、输入及逐车文件哈希。外盘 sources 以摘要保存启动源码。各批次另有 launch、runtime、surface、filters、settled、pose、timings、console、kit 及 exit。
- run_validation 是整个批次验收；validation 是学习验证组；test 是冻结后一次性评估。完整 155 辆，另有一条被中断。保存 56,595 控制拍含中断前 1,200 拍，完整车 55,395 拍。15 s 采集不代表抵达。
- pair 收到 SIGTERM，exit −15，无总 done。关闭日志追加信息按原哈希前缀验证，核验四车终点；slot03 由 pairB1 单独重跑，1200 拍五类数组完全一致。没有拼接。
- 首次 report 在已存在的学习 validation.json 处拒绝覆盖，之后整体验收改为 run_validation.json；export_receipt 核验 32 份结果文件。最新复算在外盘 audit_2026-12-21T23-01-18.330497+08-00。仅修正离线输出和无中断接续路径，原封存代码可查。
- metrics 的 task 仅行为，case_status 另排除严重支撑异常，qualified 再要求严格 C。S4 的 task 是处置，original_goal 才是通行。noSide 主动关闭侧向，终止为 replan，不是换位试验。events 含授权和拒绝，stops 含每次确认和再入，risk_records 仅是新鲜估计。tracks 中 t_send 为决策时刻，s/l 是 t_end 端点，front_mm/rear_mm 仅作中央入口位置参照。
- 01_turn 对应 turn_curves / turning；02_retreat 对应 tracks、six_retreat、development_retreat；03_prediction 对应 development_curves、test、paired_learning；04_risk_map 对应 tracks、events、risk_records、registration.surfaces、mirror。PNG/PDF。连续回放 `/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_4hfast_r1/20261221_222200_4HFASTR1/six_S5_R1.mp4`，SHA-256 `22e8eaa480eb59d4ec13a46073883707d34d2435fc84fe4c25c5de1e359f26df`，1280×720，420 帧，21 s。不是相机视频。
- 学习索引 causes=0/1/2 表示速度、横向、航向。shadow 仅 B1 自然轨迹可给 valid_hit；common 以首个不同实发为上限。k 只用已收反馈和上拍实发，0 起算，单位 .05 s。保护后不回填 B1 标签，最后可控拍未知。

## 实际命令

已执行的阶段参数，按依赖整理，原始启动 argv 见 manifest。不是可以整段重放的无人值守脚本。独立终端每 30–90 秒调用一次 r1 status 核实进度并续租；PAUSE、封存或超过 240 秒即停。CPU fit/test 与物理批次可并行。新物理复跑需重新授权及新运行号、独立缓存，历史 ID 仅作索引。不得人为制造中断。

```bash
cd /home/chja/IsaacLab
py=/home/chja/miniconda3/envs/env_isaaclab/bin/python
export COBRA_R1_ID=20261221_222200_4HFASTR1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR=/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_4hfast_r1/20261221_222200_4HFASTR1/cache/mpl
r1() { "$py" -B scripts/user/run_cobra_4hfast_r1.py "$@"; }
r1 init
r1 status
r1 pilot pilot
r1 turn flat --grade 0 --reason 'Separate slope loading from lateral traction by matched flat turns'
r1 seam solid --reason 'arc gap above 100ms: isolate tile joints using one uninterrupted 8 percent D slab'
$py -B scripts/user/turn_cobra_4hfast_r1.py
r1 collect train --group train
r1 collect val --group val
$py -B scripts/user/check_cobra_4hfast_r1.py
r1 development retreat --scenes S4 S5 --methods baseR R1 --reason 'Earliest envelope-based hand-off vs same plus independent position supplement: strict front clearance after hold'
r1 collect testdata --group test
r1 fit
r1 development pair --scenes S3 S4 --methods B1 R1 limited --reason 'One 10-packet 0.65 cap on first HU activation; compare Y stop with B1 and unmodified Y; reuse S4_R1 from retreat'
# Only after an interrupted pair. Skip for a complete pair.
$py -B scripts/user/recover_cobra_4hfast_r1.py
r1 development pairB1 --scenes S4 --methods B1 --reason 'Supervisor SIGTERM after four completed slots; re-run only incomplete S4 B1 from original initial state'
$py -B scripts/user/audit_cobra_4hfast_r1.py
r1 freeze
r1 formal six --reason 'Frozen +11.30 mm: B1 vs R1 for six scenes and two noSide controls; no unqualified motion'
r1 test
$py -B scripts/user/plot_cobra_4hfast_r1.py --panels turn
$py -B scripts/user/plot_cobra_4hfast_r1.py --panels prediction
r1 report six
$py -B scripts/user/plot_cobra_4hfast_r1.py --panels retreat map movie
$py -B scripts/user/mirror_cobra_4hfast_r1.py
$py -B scripts/user/diagnose_cobra_4hfast_r1.py
r1 close
```
