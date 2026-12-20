# 4G-1R3 V2 复核包

[中文实验记录](../../../experiments/2026-12-20_cobra_flex_4G1R3V2.md) · [逐车](cars.csv) · [逐对](pairs.csv) · [按位置](origins.csv) · [时序](decision.png) · [结果](outcomes.png) · [收据](receipt.json)

**只读批次，已封卷。** 标称 S06 6/6 真接管通行、长带保轴 4/6、短停 3/6、同位行为联合 3/6。C 均未通过，不是合格安全策略。H3 的 58 辆复用 6 个位置，不是 58 个独立起点。

## 定位

```text
外盘 /media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_4g1r3/20261219_183054_4G1R3V2
策略 /media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_4g1r3/20261219_183054_4G1R3V2/courseY/policy.pt
策略 SHA-256 475482113ada85e1de72e26fcc4f222dae682fe7b5ee1b68896b2f3c946e0f3e
随权重封装 estimator、center、scale、混合策略，和 fixY/trained.pt 内估计器逐参数相同。
HU /media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_first_brake/20261217_191041_4F1R7/fit_01/HU-Robust.pt
HU SHA-256 6cbd9ada0ce8b082fda3932c0af79c0b44caca6e26fb0533349c4c5894938da4
USD /home/chja/myproject/CobraFlex_5Body.usd
USD SHA-256 fda779b30b56dd9aefeb8cf51d2e3593f88ba716c94fffb8a661a42c7f72be6e
G01 SHA-256 de65c80801dd269b232c2094300aa3fbe545377ab0e4f2f6e8914c3b4857b4c0
R2 ppoJ1 SHA-256 fa798c844c14310386d54e3cad5ee68768daa3fe004f0c3a0dc44a87331d2750
preregistration.json SHA-256 a7ced64c05795bac78b11a727d7003bc1b2a032cf663ab2eb68f414e0a416ac7
manifest.json SHA-256 607d35c7f82ae217ff5ffbde02f51f4d5e292b6a129c0cbcc5fd5121da737e7c
```

- 2026-12-19 18:30:54.583 至 2026-12-20 04:07:37.665（UTC+8，含数据封卷）。main 3427138307505e124bba4bb7f7bbb47d7f22a6ab，RTX 4060，驱动 570.144，env_isaaclab。46 次仿真进程启动、45 次完整归档，其中 8 次为在线训练进程；另 9 次监督拟合，不计作 PPO。其他是检查、回算。批内并行槽位与复跑不是独立进程。以 [ledger.csv](ledger.csv) 的 ok 和退出收据为准，不能只看 shell 返回码。
- UUID CE54D158C9599027，挂载目录名另有末尾 1。外盘可用量 201.56069 → 199.50779 GiB。本批逻辑量 2.04549 GiB，实分配及采样峰值 2.05292 GiB，计入在途和收尾预留的保守上界 4.03149 GiB，未达 8 GiB 上限或 70% 降载线。保留 9 GiB 余量。无删减 H3；训练不存每次随机高频全量流。接触先导原拟 25 槽遇训练分区预算检查，未物理启动，改用 21 槽。储存绝对数以收据为准。
- 根目录 preregistration.json、state.json、candidates.json、winner.json、reload.json、manifest.json、closure.json；每行 command_file 指向当时完整启动命令、阶段配置、打乱后的槽位、源码哈希、最坏写入预约。源码内容索引 snapshots/<sha>.py；每个仿真批的 runtime/pose/surface/filters/timings.json、console.log、kit.log、usage.jsonl 和 exit.json 可追溯。**不能在封卷目录重跑**。正式权重、轨迹、优化器和原始高频日志都不在 Git。
- 失败记录：plain 封存核对对标签 NA 使用普通数组相等，Kit 虽返回 0 但无 done，判失败，保留残件。plain_retry 只对标签允许同位 NaN。audit_mesh 发现首次接管时把“已派发旁路”误按“已提案”更新；audit_mesh_fixed 又发现 1.11×10⁻¹⁶ 浮点差。仅对 pilot 旧记录离线重建，旧 29 维以外输入权重为零，audit_mesh_replay 验证动作/实发一致，不改原证据；后续实时采用实发索引。受控分支前缀仍逐位检验，不以容差接纳不一致样本。
- 开工清单见外盘预登记。保留原 .vscode/browse.vc.db-shm、WheeledLab、tdmpc2/tdmpc2 本地状态，不提交、不推送。结束时 active=null、closed=true，租约已移除，非阻塞排他锁获取再释放成功。封卷后对 4,034 条清单逐项核验，哈希全符；清单不含自身、最终闭卷文件、可变状态或已关闭的租约。

## 读表

1. `cars.csv` 含 V30/Z、V31/Y、V32/W、load3 回载、Hmain 标称、Hnew 八块、Hcomm 附加通信。只取 H 开头才是独立结果。记录对应目录的 car_槽号三位.npz。V/H 和回载按有效终点保存物理流。um 是沿坡微米，时间字段中 alert/hu/limit/proposal/zero/redrive/first_normal_k 为 50 ms 拍号，front/wet/recovered_both/confirm/first_break/exit/recovery/loss_s 为秒。alert=首次 HU，hu=开始调用 actor，issued=k−1；first_normal_k 是限速后首次回到导航量化包，不等于完成任务。行为失败看 failure。未定义用 NA，非 L 的 rear_geom、loss_s 和负余距只能表示越过入口，不代表失败。
2. `pairs.csv` 的 behavior 为同位短带通过且长带保轴短停，joint 再要求两辆 C，不能跨布局拼车。origins 的 all_pass 只针对该行 roads，完整五类通过只看 Hmain。rates 和 clock 为两张图的源表，clock 只截取两对的局部时间，动作是当前**实际发送**，STOP 概率是当拍**下一步提案**。
3. `estimate.csv` 为逐事件真值、预测、误差；`errors.csv` 为分阶段汇总。HU、first_probe、STOP、pre_wire 是四种不同的取样时刻；事件数 n 不等于有效标签数。异常检测代理取首次输出 ≥0.5。s 为从任一前轮轮心初达入口起的质心坡向净行程，适用范围截至历史最大行程 1.6B；d_stop 为 j 拍前一物理端点至短窗末的最靠前后轮最大前移；M_mm 是对应几何余距。没有持续制动后果时不填 M 真值。optimism 是估计正、实测非正，未覆盖的反事实不得按成功处理。受控轨迹要看 prefix_ok，汇总排除未匹配行。不能把受控命令当成当时原策略的决定。
4. `courses.csv` 按段给出全部和固定子集；早期某批只带部分固定起点，五点阶段末回归另见 `stages.csv` 的 regA/B/C/X，Y/Z/Q/W 在对应 pure_* 内已含五点。best 依不安全数、联合、误停复驱、短停作段内标记，非 V3 选模。ppo 每行是一次新采样更新，分道路三元组为 [总车数,行为成功,合格成功]；phases 含真正记账拍数、损失权重、STOP 概率和旧策略对数似然梯度绝对和，KL 和梯度取末 epoch。各 epoch 见外盘 course*/batch_*/update.json。sample_ticks 包含旁路，n 是入梯度派发。loss 标签仅指已发生的失守区间，不把失守后时长放进回报。
5. `fit.csv` 记录监督训练来源与灵敏度，fitW 对应的实际阶段名为 fixW，沿用 Z 估计器故无新拟合 MAE。controlled、fork_pairs 保留强制分支、移交时刻、失败及排除项。wait_cost 是末次开发拟合可用的同历史立即停车与等待配对，含训练内辅助回归；不是最终网络在线信号。对完整 H3 无人工替换。approach 比较物理和实收前 5 s 哈希；common_prefix 比较同网格同位不同路面首次差异；contacts、failure_clock 记录载荷和恢复混淆，均只用于事后核查。failure_clock 的 missed 表示 L 实际失守，不等价于没发零。
6. [replay.csv](replay.csv) 中 recomputed 是全量物理复算车数；轻量开发批只对保留的控制链复算，原始评分在物理进程内完成。二进制承载资格与行为分开，门槛见报告第 3 节。

## 只读复核

在仓库根目录、同一外盘和环境下。以下命令不启动 Isaac Sim、不生成训练数据、不重新选模：

```bash
export COBRA_R3_ID=20261219_183054_4G1R3V2
P=/home/chja/miniconda3/envs/env_isaaclab/bin/python
"$P" -B scripts/user/audit_cobra_r3.py verify anchors V30 V31 V32 load3 Hmain Hnew Hcomm
"$P" -B -c 'import sys; sys.path.insert(0,"scripts/user"); from cobra_r3_config import *; a=read(PACK/"receipt.json"); assert digest(ROOT/"manifest.json")==a["closure"]["manifest"]; assert all(digest(ROOT/f)==v["sha"] for f,v in read(ROOT/"manifest.json").items()); print(a["gate"],a["reload"])'
```

核对 failure_clock：同样设置 P 和 COBRA_R3_ID 后，用下列只读程序输出 CSV 到标准输出。j_end 为首次提停与失守前末拍取较早；没有实际提停的决策点不提供反事实真值。C_first_s 对应首次违反 C 条件的物理端点，front_at_C_mm 为该端点左前轮轮心坡程。

```python
import sys
sys.path.insert(0,"scripts/user")
import csv
from report_cobra_r3 import epochs, restore, read, ROOT, np
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow("stage slot offset_um road C_first_s front_at_C_mm HU_j j_end end_is_stop max_recovery_before_end recovery_at_end rho_hat M_hat_mm p_stop actual_sent_rad_s missed rear_loss_s".split())
for stage in ("Hmain","Hnew","Hcomm"):
    for r,d in epochs(stage):
        if r["road"] not in ("L","D"):
            continue
        raw=restore(ROOT/stage,r["record"])["raw"]
        c=r["first_C_s"]
        left_mm=raw[round(c/.0005)-1,3]*1000 if c is not None else None
        h=r["hu"]
        # Compare L through the first stop proposal or last decision strictly before loss.
        row=[stage,r["slot"],r["um"],r["road"],c,left_mm,h]
        evidence=[None]*10
        if r["road"]=="L" and h is not None:
            q=r["proposal"]
            loss=r["loss_s"]
            last=len(d["rx"])-1 if loss is None else (round(loss/.0005)-1)//100
            j=last if q is None else min(last,q)
            if j>=h:
                pred=d["est"][j]
                evidence=[j,j==q,d["est"][h:j+1,1].max(),pred[1],pred[2],154*pred[4],
                          1/(1+np.exp(-d["proposal"][j,0])),d["wire"][j,0],r["lost"],loss]
        out.writerow(["NA" if a is None else a for a in row+evidence])
```

## 启动与恢复边界

- 脚本为 scripts/user 下的 cobra_r3_config、run、sim、record、score、fit、ppo、audit、test、seal、report、plot、finalize 各 R3 入口，以及研究目录下的 distance_gru.py。启动器会检查真实挂载、只读历史、时间、锁、PAUSE、人工监督租约与预算。采样、评分、拟合和正式选模只允许在符合预登记的活动批次中执行。
- 当时入口为 `python -B scripts/user/run_cobra_r3.py <阶段名> '<launch.json 内 cfg 的 JSON>'`，仿真子进程为 `./isaaclab.sh -p scripts/user/sim_cobra_r3.py --headless --out <该阶段绝对路径>`。不可绕过启动器单跑子进程。训练段 A/B/C/X/Y/Z/Q/W 分别有 4/4/4/3/3/3/3/2 批。结束前依次 seal_cobra_r3.py candidates courseZ/batch_00/updated.pt courseY/policy.pt courseW/policy.pt，V30/31/32 完成后 winner V30 V31 V32，最后 reload anchors load3。report、plot、finalize 均只在封卷前运行一次。
- **仅针对未封卷的同一许可**：用 `"$P" -B scripts/user/run_cobra_r3.py status` 核对挂载、剩余时间、GPU、PAUSE、活动进程。完成的批次不可覆盖；从上一完整 batch_XX/updated.pt 与 restart.pt 及对应 SHA 恢复，cfg.model/sha 指向权重，cfg.restore/restore_sha 指向优化器，版本一致，移除 exploration_std 的重置，按剩余预算另登记阶段名并重采。封存候选后禁止恢复训练。本次已 closed，不再提供可写续跑或 H3 重测。历史失败仅可读取。
