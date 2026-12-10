# Cobra 长低附着带：无保护进展不足对照

## 运行前登记

本轮只验证相同正常巡检指令的干地完成与低附着持续进展不足，不训练网络、不接保护。
起点 main `e4845dc7517200d75256694895db795542646987`；保留已有 bounded probe、
AGENTS/objectives、eval/ground_stop/timed_feedback 修改、子模块和编辑器改动。
已读 AGENTS、objectives、节点2记录；历史 G01_kp_x2 只读。

完整执行器、USD 和反馈与 G01_kp_x2 比较；1ms 物理/50ms 控制，seed42，
1s 零速落地预运行后保持接触平衡。0–3s 静止，3–15s 为0.05m/s，
15–30s 为0.20m/s，航向参考0。只按时钟下发四轮同速 T=11，保留1ms/rpm斜坡。
运行到固定30s，不读取位置提前停机。无外加阻力或力矩、无在线真值输入。

几何预设：中央条带 x=[0.30,2.30]m、y=[-2,2]m；上游[-3,.30]，下游[2.30,8]。
三个同高顶面z=0的不可动运动学长方体，厚.2m，contact/rest offset=.02/0m。
A/B 同几何、同接缝、无无限平面叠加；轮材质全H=.8/.6/min。
A全高；B1中心.20/.15；预登记敏感性B2=.02/.015、B3=.005/.00375。
后两档未标定，不能解释为真实油面。选择依据是用有限数量级覆盖低加速度能力假设，
不是提前声称结果。首个目标对照后停止降档，仅起点后移.05m做一对同档A/B；
三档全未触发就停止，禁止追改阈值、提速、加阻力或继续降低摩擦。

主判据：每个完整50ms区间，以质心世界坐标差沿固定参考航向投影作实际进展，
同区间参考速度积分作期望进展。只评正向，排除首次起步前1s及零速；正常提速不排除。
严格小于50%且连续20区间确认，时间为第20区间末（满1s，不是.95s）。
记录首不足区间开始、首可观察区间末、确认、首个恢复区间开始与末、累计正向缺额；
所有未确认短串也保留。零速中断不算恢复，超走不抵消少走。先全程判断再对齐入带。
配置在 `cobra_flex/long_strip.json`，干地检查通过后封存SHA-256及运行源码和原始数据。

目标对照：A四轮下游驶出且全程无确认；B首个确认串从两只后轮均入带后开始，
到确认期间四轮中心均在条带内。轮心事件为1ms几何估计，不等于接触斑完全进入。
前轴期开始/后轴后确认、后轮未到入口、记录不足分别分类。地速/几何只离线使用。
模型力矩/Kt单列，真实Iq空且invalid；不以轮速/电流/材质代替主判据。

新结果根目录：
`/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_long_strip/20261210_long_strip_r1`。
先干地A，核对全车入带时长、15s提速时后轮位置、初态/接触与接缝响应，
通过后再执行登记B档位。实际结果及精确命令在完成后追加。

### 干地预检查修订，尚未运行任何B

首轮A完成600/30000/120000行，主判据无确认，四轮驶出，完整共同入带12.576s。
附加四轮同时非零接触力占比94.86%，低于自行预登记95%，因此分析器阻止封存。
逐物理步排查显示每轮零接触力缺口最长1ms，前后轴各至少一轮接触占比100%；
轮心z只在约.0372498–.0372513m波动，未见持续腾空。
入口前后.25s车速约.04987–.05007m/s；出口附近约.19899–.20011m/s，
存在小扰动，不能宣称接缝绝无影响，但无主判据误触发。
保留A及dry_check失败日志，不将其改写为通过。
在任何低附着结果出现前，v2仅修订接触验收为：每轮接触占比≥95%，
每轮零接触力缺口≤2ms，前后轴始终有支撑。主失效阈值、速度、几何、
所有摩擦档位和控制参数不变。实际复跑A2并按v2封存；A为预检，不重复计正式A/B样本。

## 冻结与本机核验

A2通过所有干地门槛后封存，封存Unix时间1796911075.2241251；B1启动
1796911097.2730212，先后关系有证据。所有低附着启动前重算干地文件和源码哈希。
冻结配置 `long_strip.json` SHA-256：
`72640bd9849e999aaf6b9d54c8e9e866e906ad7a9c29f8e13a5ab0cb4b4f0132`。
`dry_seal.json` SHA-256：
`cf0f7f5c766a90018dc3138a44cfff577dfe6dd83bca70f3fac393c3f8a37d52`。
源USD `/home/chja/myproject/CobraFlex_5Body.usd` SHA-256：
`fda779b30b56dd9aefeb8cf51d2e3593f88ba716c94fffb8a661a42c7f72be6e`。

完整config与G01_kp_x2一致；运行时参数、质量/惯量、关节ID和正向、
solver限值逐项检查一致。四轮显式速度环Kp=.012、Ki=.010、限矩.080N·m、
响应5ms、anti-windup50ms；USD隐式角驱动关闭，stiffness/damping为0。
asset_audit还保存三块地面碰撞面、实际PhysX静/动摩擦及恢复系数，轮胎保持H/min。
名义几何无重叠、同高；实际float32边缘存在小于0.1µm的接缝舍入误差，
不是无限地面叠加。A/B相同，不能写成数学上绝对零缝隙或绝无接缝扰动。

A与A2的physics_truth.csv SHA-256均为
`ba7b80806301be2cf767fb8986336e7f3c5c5b1e15dcdf982537c4650797a003`，
属于技术重复，不是增加一份独立统计样本。
A2单轮接触占比最低97.42%，每轮零力缺口最长1ms，前后轴支撑占比100%。
前轮7.475s、后轮10.558s进入，四轮共同在带内12.576s，最后后轮23.907s驶出。
15s提速在后轮入带4.442s之后，不是按边界触发命令。

运行环境：IsaacLab0.34.1、IsaacSim4.5.0-rc.36+release.19112.f59b3005.gl、
PyTorch2.5.1+cu124、NumPy1.26.0，env_isaaclab，RTX4060/driver570.144。
没有安装依赖或修改外部IsaacSim。源码为上述HEAD加本地工作区，逐组保存
provenance、source_snapshot、source_hashes和tracked_changes.patch。

## 已核验的首轮A/B结果

各组完整30s、600控制步、30000物理步、120000逐轮行，evaluation_horizon，0自动复位。
每组一次；B1/B2作为未触发样本保留，不只保留阳性B3。

| 运行 | 中央静/动摩擦 | 后轮全部入带(s) | 最长连续不足(s) | 开始/确认/恢复观察(s) | 评价区间累计正缺额(m) | 全程实际前进(m) |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| A2 | .8/.6 | 10.558 | .05 | 无确认 | .015186 | 3.595138 |
| B1 | .20/.15 | 10.558 | .05 | 无确认 | .015223 | 3.595271 |
| B2 | .02/.015 | 10.559 | .35 | 无确认 | .078758 | 3.528916 |
| B3 | .005/.00375 | 10.559 | 1.35 | 15.000 /16.000 /16.400 | .308283 | 3.294784 |

以上四组最终都四轮下游驶出；B3“途中失效”与“最终驶出”同时成立。
B3在15s前以.05m/s行进时没有确认事件；正常提速后才不足。
因此不能表述为后轮入带瞬间失效，也不能声称车辆永久卡住或无法通过。
B2有明显响应变慢但未达到主判据，必须保留这个中间结果。

三个A/B的完整执行器/源USD/运行源码、四轮报文和斜坡目标、反馈时序均相同。
初始root/joint状态逐值相同；截至6.276s（首轮距离入口至少.06m）的车速、
COM x/y和航向最大配对差均为0。此保守区间避开轮胎和contact offset可能跨界的范围。
各轮目标均按实际关节名映射；未把轮胎接触斑完整入带当成已测量量。

### B3逐拍复核

控制区间300–319，即[15,16]s，20个完整区间的期望位移均为.010m，
实际位移从.002541m升至.004288m，每一拍均小于.005m；
合计实际.0682930946m，期望.200m，确认时累计少走.1317069054m。
首次不足15.000s，首个可观察时刻15.050s，确认16.000s。
连续不足共27拍，到16.350s；首个合格区间[16.350,16.400]s实际.005023m，
故恢复区间开始/观察时刻分别16.350/16.400s。
该不足串累计少走.169118960m，所有合格评价区间的正缺额合计.308283056m；
后者包含未达到失效门槛的欠进展，不能等同于“失效持续时间”。
带内期间覆盖整个开始至确认窗，前后轮都已入带，无前轴期起算混淆。

正向有效轮指令期间，首轮A2/B1/B2/B3各轮原始负轮速事件均为0、无力矩饱和。
失效标签来自质心进展，不由轮速变号、力矩饱和、材质编号或轮地失配替代。
16.400s恢复只表示不再低于参考50%，不代表已经达到.20m/s稳态。

## 起点偏移复核及最终结论

首次目标对照后停止摩擦搜索，只按预登记将初始x从0改为-.05m，
先跑A_shift通过干地检查，再跑B3_shift。两组命令仍在3/15s切换，非位置触发。

| 运行 | 后轮全部入带(s) | 开始/确认/恢复观察(s) | 不足时长(s) | 累计正缺额(m) | 最后轮下游驶出(s) |
| --- | ---: | --- | ---: | ---: | ---: |
| A_shift | 11.560 | 无确认 | .05（未确认短串） | .015194 | 24.158 |
| B3_shift | 11.560 | 15.000 /16.000 /16.400 | 1.35 | .308409 | 25.662 |

B3_shift确认时少走.131711257m，不足串总缺额.169125457m；首轮B3分别
.131706905/.169118960m。两对均通过完整配对核验。偏移组保守入带前比较
截至7.274s，初态、车速、COM位置和航向配对最大差仍均为0。
它是显式不同起点的条件复核，每个条件仍只有一次，不构成可靠性统计或实车泛化证明。

**回答本轮唯一问题：目标失效在B3及B3_shift复现，干地配对均能完成。**
失效发生在两只后轮均入带之后的固定时钟提速阶段，并在四轮共处条带时确认。
不是前轴阶段开始、后轴后才确认，也不是后轮未到入口。
B1和B2未达到失效判据；所有测试车辆最终都驶出，B3是持续1.35s的暂态不足后恢复，
不是永久困住。未增加阻力、未调增益或速度、未追加登记之外的摩擦。
只有极低的未标定敏感性档位产生阳性，不能把此数值直接称为真实油带摩擦。

本轮建立了可复核的无保护阳性/阴性轨迹，**未验证在线检测或保护能力**。
主标签依赖离线COM位置真值；在线接口仍无位置、材质、接触或真实地速。
后续若设计检测器，不能直接使用这里的离线判据输入，也不能把16s确认当成
已有本体报警时刻。真实Iq仍不可用，所有模型等效电流明确为力矩/Kt派生量。

## 运行清单与产物

正式六组各30s，共180s、3600控制步、180000物理步、720000逐轮行。
另有一次A干地预检查30s；总计7次IsaacSim运行、4200控制步、210000物理步、
840000逐轮行，另计7组各1000落地预运行步。全部仿真退出码0，0自动复位。
唯一退出码1是最初dry_check分析门禁，记录保留。没有失败仿真或删掉未触发组。

| 目录 | 用途 | 运行函数墙钟(s) | 退出/异常 |
| --- | --- | ---: | --- |
| A | 初次干地预检，接触附加门禁未通过 | 114.241 | 仿真0；dry_check分析1 |
| A2 | v2封存正式干地 | 114.658 | 0 |
| B1 | 首档低附着，未确认 | 113.156 | 0 |
| B2 | 敏感性第二档，未确认 | 113.690 | 0 |
| B3 | 第三档，目标事件确认 | 113.764 | 0 |
| A_shift | 后移.05m干地 | 113.753 | 0 |
| B3_shift | 同起点第三档复核 | 112.931 | 0 |

墙钟不包含完整应用启动，不作为实时运行性能。
最终分析目录为 `analysis_final/`，中间的dry_check、dry_check_v2、check_B*和
check_A_shift也保留。所有路径相对上述实验根目录：

- 每组 `physics_truth.csv`：独立1ms车体COM/速度真值、IMU；仅离线评价。
- 每组 `physics_steps.csv`：逐轮1ms原始轮速、报文/斜坡目标、轮角、请求/限幅/提交力矩、接触和轮心位置。
- 每组 `steps.csv`：50ms控制期末记录；已逐拍对齐最后一个物理步。
- 每组 `deployment_observations.csv`：严格字段白名单，参考/近期指令、已收到轮速、反馈时间和有效性/新鲜度、IMU、单列模型电流。
- 每组 `candidate_feedback_packets.csv`：模拟异步采样/接收；真实Iq为空、valid=0。没有把保持值当新数据。
- 每组 `initial_state.json`、`settling_physics.csv`、`asset_audit.json`、`reference_audit.json`、`scene.usda`：复位、接触、资产与实际材质证据。
- 每组 `config.json`、`long_strip.json`、`metadata.json`、`invocation.json`、源码快照及哈希：运行条件和执行命令。
- `dry_seal.json`：干地门禁、原始数据哈希、冻结源代码及判据/指令哈希。
- `analysis_final/all_runs_index.csv`：包括预检查在内的全部运行清单；`run_index_and_metrics.csv`为六组正式指标表。
- `analysis_final/pair_results.json`、`pair_B*.json`：完整配置、USD、指令、反馈、初态和入带前一致性。
- `analysis_final/{运行名}/progress_intervals.csv`：每个50ms区间实际/期望进展及资格、缺额，能直接复核20拍。
- 同目录 `progress_events.json`、`geometry_events.json`：全部不足串、确认/恢复、四轮进出及四轮共处时段。
- 同目录 `wheel_diagnostics.csv`、`seam_windows.csv`、`integrity.json`、`raw_hashes.json`：轮速/力矩、过缝窗口、完整性及原始文件索引。
- **主图 `analysis_final/pair_B3.png`**：原起点干地/B3时间对齐；**复核图 `pair_B3_shift.png`**。
- `pair_B1.png`、`pair_B2.png`保留未触发对照；`progress_time_aligned.png`汇总六组。
- 每组同名 `.log`为启动控制台记录；分析调用及完成输出保存在同名分析日志。完整步数以原始CSV和metadata双重校验，不靠控制台打印判断。

全部7组原始文件哈希复核通过（A/A2各23个，其他各24个索引文件），冻结运行源码
哈希仍一致；最终图已本机查看。49项离线测试、语法检查和git diff --check通过。
控制台只有既有Gym注册覆盖、MaterialX、弃用及非NVIDIA GPU提示；没有仿真Error/Traceback。
初始接触门禁失败及修订已单独说明，不隐去。实际接触力1ms缺口和出口微小扰动仍是
仿真数值边界，后续研究不能把它们自动标成低附着报警。

## 本机复现命令

以下对应实际执行参数，原始invocation.json和分析receipt.json保留逐次精确参数。
既有目录不能覆盖；复跑必须把ROOT改为新的目录。A预检使用旧v1配置，已保存
在A/source_snapshot；当前工作区是修订后v2，直接复现从A2开始。

```bash
cd /home/chja/IsaacLab
export CONDA_PREFIX=/home/chja/miniconda3/envs/env_isaaclab
PY="$CONDA_PREFIX/bin/python"
ROOT=/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_long_strip/20261210_long_strip_r1
# 重跑时改ROOT，然后创建该新根目录。
mkdir -p "$ROOT"

./isaaclab.sh -p scripts/user/eval_cobra_flex.py --headless \
  --scenario long_strip --strip-condition A --physics-dt 0.001 \
  --output-dir "$ROOT/A2" > "$ROOT/A2.log" 2>&1
"$PY" scripts/user/analyze_cobra_long_strip.py --runs "$ROOT/A2" \
  --output "$ROOT/dry_check_v2" --seal "$ROOT/dry_seal.json" > "$ROOT/dry_check_v2.log" 2>&1

# 封存成功后逐组运行、分析。任一档已形成目标对照就停止继续降档。
./isaaclab.sh -p scripts/user/eval_cobra_flex.py --headless \
  --scenario long_strip --strip-condition B1 --physics-dt 0.001 \
  --dry-seal "$ROOT/dry_seal.json" --output-dir "$ROOT/B1" > "$ROOT/B1.log" 2>&1
"$PY" scripts/user/analyze_cobra_long_strip.py --runs "$ROOT/A2" "$ROOT/B1" \
  --output "$ROOT/check_B1" > "$ROOT/check_B1.log" 2>&1

./isaaclab.sh -p scripts/user/eval_cobra_flex.py --headless \
  --scenario long_strip --strip-condition B2 --physics-dt 0.001 \
  --dry-seal "$ROOT/dry_seal.json" --output-dir "$ROOT/B2" > "$ROOT/B2.log" 2>&1
"$PY" scripts/user/analyze_cobra_long_strip.py --runs "$ROOT/A2" "$ROOT/B2" \
  --output "$ROOT/check_B2" > "$ROOT/check_B2.log" 2>&1

./isaaclab.sh -p scripts/user/eval_cobra_flex.py --headless \
  --scenario long_strip --strip-condition B3 --physics-dt 0.001 \
  --dry-seal "$ROOT/dry_seal.json" --output-dir "$ROOT/B3" > "$ROOT/B3.log" 2>&1
"$PY" scripts/user/analyze_cobra_long_strip.py --runs "$ROOT/A2" "$ROOT/B3" \
  --output "$ROOT/check_B3" > "$ROOT/check_B3.log" 2>&1

# 本次首个目标对照是B3，故复核也用B3，不改变档位。
./isaaclab.sh -p scripts/user/eval_cobra_flex.py --headless \
  --scenario long_strip --strip-condition A --initial-x-offset -0.05 --physics-dt 0.001 \
  --dry-seal "$ROOT/dry_seal.json" --output-dir "$ROOT/A_shift" > "$ROOT/A_shift.log" 2>&1
"$PY" scripts/user/analyze_cobra_long_strip.py --runs "$ROOT/A_shift" \
  --output "$ROOT/check_A_shift" > "$ROOT/check_A_shift.log" 2>&1
./isaaclab.sh -p scripts/user/eval_cobra_flex.py --headless \
  --scenario long_strip --strip-condition B3 --initial-x-offset -0.05 --physics-dt 0.001 \
  --dry-seal "$ROOT/dry_seal.json" --output-dir "$ROOT/B3_shift" > "$ROOT/B3_shift.log" 2>&1

"$PY" scripts/user/analyze_cobra_long_strip.py \
  --runs "$ROOT/A2" "$ROOT/B1" "$ROOT/B2" "$ROOT/B3" "$ROOT/A_shift" "$ROOT/B3_shift" \
  --prechecks "$ROOT/A" --output "$ROOT/analysis_final" > "$ROOT/analysis_final.log" 2>&1
# 新复现不包含历史A预检时，省略--prechecks。重算分析也必须使用新输出目录。
"$PY" -m unittest discover -s scripts/user -p 'test_cobra*.py' -q
```

本轮工程文件：新增cobra_flex/long_strip.json、long_strip.py、progress_failure.py，
新增analyze_cobra_long_strip.py、test_cobra_long_strip.py；eval入口及ground_stop运行器
只增加独立场景分支、地面材质预期检查、起点偏移和封存校验。AGENTS/objectives更新活动任务。
既有axle_probe/timed_feedback和子模块改动保留，未改执行器、USD、MPC、PPO或旧数据。
没有提交、推送或删除历史结果。本机已验证；跨机器、真实摩擦、电流反馈与时延仍待实车验证。
