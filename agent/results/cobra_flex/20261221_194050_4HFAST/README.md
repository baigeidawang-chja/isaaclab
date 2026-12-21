# 4H-FAST / 20261221_194050

[中文报告](../../../experiments/2026-12-21_cobra_flex_4HFAST.md) | [主表](cases.csv) | [分段](metrics.csv) | [控制与轨迹](tracks.csv) | [接触诊断](diagnostics.csv) | [首差](prefix.csv)

[六场景](01_comparison.png) | [正式 S4](02_protection.png) | [风险记忆与干坡真实换位](03_risk_map.png)。同名 PDF 为矢量图。图 1 motion only 表示有过线运动但物理筛查不合格；arrived 是 4H 任务行为，不含严格 C；protected only 是局部保护，不是处置完成。图 3 的粉色仅为离线材料图层，虚线不代表实车已走过。上图演示起点 +11.30 mm，下图干坡开发起点 0 mm。

外盘根 `/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_4hfast/20261221_194050_4HFAST`。主对照 `main6retry`，独立补对照 `noSide`，开发 `dry1/dev1/dev2`，技术失败 `dry0/main6` 不计成绩。录像均为 1280×720、20 fps、真实仿真轨迹俯视重放。正式 [S4 停稳中断](/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_4hfast/20261221_194050_4HFAST/main6retry_S4_H.mp4) 与 [S5 退不足](/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_4hfast/20261221_194050_4HFAST/main6retry_S5_H.mp4)，另有 [开发 S4 再入](/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_4hfast/20261221_194050_4HFAST/dev2_S4_H.mp4)。仅按真实车辆时钟绘制，地图和参考线为离线图层。

## 数据

- cases.csv 中 batch + slot 唯一。case 名 Sx_H 为完整方案，Sx_B1 为直行，Sx_no_side 保留撤权和 M3，关闭探索。主表 status 指保守运动验收（含异常物理筛查），C 是另一层；查看 cross、tracking、valid、completion、protection、exit_park、handled 和 explored，后者仅适用 S5/S6。无真实申请则 tried 为空，未获得机动授权为 BLOCKED，没有实际换侧或回线为 NOT_RUN。初始车体停稳和退出再停分开，不能把二者混同。NA 表示未观测/不适用。
- tracks.csv 含两组正式和干坡试验共 22,057 行。原始开发车辆均留外盘。t=k×.05 s 为决策拍；s_pre/l_pre/psi_pre 为当前定位，后缀 post 和四轮位置为该拍推进后。original 为原规划，ref 为授权参考，b1 与 nav 分开，move 是 Y 提案，m3 是反向概率，sent 是量化实发 rad/s，v_progress 为实测区间进展速度。位置 m，时间 s，角度 rad（标 deg 者例外），wz rad/s。段统计中转弯参考是批准曲线，parking 和 M3 等非正向段不做正向跟踪验收。
- events.jsonl 保留任务、回执、许可、退行、停止和终止等实际事件；risk_records.jsonl 是实际观测和离线汇总标签，未见区域保持未知。stops.json 逐车保留严格 C、原计分函数可比性及首停/再停、轮端失守、短暂退出再入。decision_replay.json 是独立 CPU 回载。prefix_audit.json 对应中断前缀核查。
- manifest.json 含批次实际命令、配置与逐文件哈希。每个批次有 launch.json、runtime.json、surface.json、filters.json、timings.json、pose.json、settled.npz、console.log、kit.log、exit.json，完整批次有 done.json。slotNN/control.jsonl、分段 NNNN.npz 按拍递增；raw 每拍保留 100 个物理端点的车体位置、沿坡轮位、车速、姿态、轮速、轮角、承载、斜坡、请求/限幅/提交力矩和积分；extra 横摆率、横向轮心与轮心高，tiles 分块承载，wire 实发，rx 原始接收。时间按沉降后起算。源码快照按 launch.json.sources 指向外盘 sources/<SHA256>。

## 已执行命令

从 `/home/chja/IsaacLab`，使用已有环境。主批另由监督入口执行 `./isaaclab.sh -p scripts/user/sim_cobra_4hfast.py --headless --out <批次目录>`，不要绕过锁直接调此子进程。每批间与运行中查看状态、按实际进度在 240 s 租约内续租。以下为本次命令记录，不可对已封存目录重复 init/run/export。

```bash
P=/home/chja/miniconda3/envs/env_isaaclab/bin/python
H=scripts/user/run_cobra_4hfast.py
python3 -I -B -S scripts/user/flow4h_offline/explore4h3a/run_all.py
$P -B scripts/user/check_cobra_4hfast.py
$P -B $H init
$P -B $H status
$P -B $H run dry0 --scenes dry
$P -B $H run dry1 --scenes dry
$P -B $H run dev1 --revision 1 --scenes dry S4 S5 S6
env OMP_NUM_THREADS=1 $P -B scripts/user/shadow_4hfast.py
$P -B $H run dev2 --revision 2 --scenes dry S4 S5 S6 --methods H
$P -B scripts/user/freeze_cobra_4hfast.py dev2
$P -B $H run main6 --revision 2 --demo
# 中断保留，另存 retry.json 后：
$P -B $H run main6retry --revision 2 --demo
$P -B $H run noSide --revision 2 --scenes S5 S6 --methods no_side --demo
$P -B scripts/user/export_cobra_4hfast.py
$P -B scripts/user/diagnose_cobra_4hfast.py
$P -B scripts/user/replay_decisions_4hfast.py
$P -B scripts/user/plot_cobra_4hfast.py
$P -B scripts/user/plot_cobra_4hfast.py --movie
$P -B $H close
```

已实测只读复算：`$P -B $H analyze main6retry`，也可换 noSide、dev2 等已完成批次。输出审核不续租或改写历史记录。训练支持分析保留在 shadow/；不允许将无足够未来有效参考的截断窗当作风险正例。

若另获新授权，先设置 `export COBRA_4H_REPLAY_ID=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_4HFAST)` 再 init、status、run main6retry --revision 2 --demo，可用 `run example --revision 2 --demo --scenes S4 --methods H` 选择单场景。只复用已封存公开演示设置，拒绝覆盖；该新目录保护为归档后新增，未另起仿真测试。无其他物理、重新训练或复测授权。
