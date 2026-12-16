"""Seal a new 4F-0 archive. Does not launch physics or change any experiment logs."""
import argparse
from pathlib import Path
import hashlib
import shutil
import subprocess

import numpy as np
import pandas as pd

from run_cobra_risk import read, REPO, MODULE, SCRIPTS, sha, USD, STAGES, matrix, now
from analyze_cobra_risk import save, table


def stream_hash(path):
    digest=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()


def stage_index(path,complete):
    launch=read(path/"launch.json")
    end=read(path/"exit.json")
    assert bool((path/"failure.txt").exists())!=complete
    if complete:
        assert (path/"done.json").is_file() and end["code"]==0
    for filename,digest in launch["hashes"].items():
        assert sha(path/filename)==digest
    return dict(source=str(path),cmd=launch["cmd"],at=launch["at"],end=end["at"],os_exit=end["code"],
                seconds=end["end"]-launch["start"],accepted=complete)


def seal(root,dest,interrupted):
    out=root/"analysis"
    stages=[root/k for k in STAGES]
    failed=[]
    if interrupted is not None:
        failed.append(interrupted/"baseline")
    if (root/"failed_reference").exists():
        failed.append(root/"failed_reference")
        assert read(out/"encoding_retry.json")["identical_control_rows_excluding_cost"]>0
    index=[stage_index(p,True) for p in stages]+[stage_index(p,False) for p in failed]
    index.sort(key=lambda item:item["at"])
    meta=read(root/"audit.json")
    assert sha(USD)==meta["usd_sha256"]
    assert sha(root/"preregistration.json")==meta["preregistered"]
    if interrupted:
        assert sha(interrupted/"preregistration.json")==meta["preregistered"]
    for f,h in meta["sources"].items():
        assert sha(root/"source"/f)==h
    for k in ["risk_ppo.py","risk_reward.py","risk_env.py","risk_stop.py"]:
        assert all(sha(p/k)==sha(MODULE/k) for p in stages[-3:])
    for name in ("H","S"):
        src=root/("train_"+name)
        reload=read(root/"play"/(name+"_reload.json"))
        assert sha(src/"agent_24.pt")==reload["hash"]==read(src/"done.json")["sha256"]
        assert len(pd.read_csv(src/"updates.csv"))==24
        assert pd.read_csv(out/f"training_{name}.csv").valid.sum()==pd.read_csv(src/"updates.csv").valid.sum()
    assert read(out/"decision.json")["cases"]==59
    assert len(pd.read_csv(out/"reconstruction.csv"))==23
    assert len(list((root/"figures").glob("*.png")))==len(list((root/"figures").glob("*.pdf")))==8
    tested=root/"tests_final.txt"
    if not tested.exists():
        tested=root/"tests.txt"
    assert "OK" in tested.read_text().splitlines()
    dest.mkdir(parents=True,exist_ok=False)
    def copy(src,relative):
        target=dest/relative
        target.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(src,target)
    for k in ["tests.txt","tests_final.txt","invalid_mask_test.txt","reward_tests.txt","audit.json","preregistration.json","encoding_fix.json"]:
        if (root/k).is_file():
            copy(root/k,k)
    for f in out.iterdir():
        if f.is_file() and f.name!="gaps.csv":
            copy(f,f.name)
    for f in sorted((root/"figures").glob("*.png")):
        copy(f,"figures/"+f.name)
    for p in stages+failed:
        label=p.name if p in stages else "failed_"+p.parent.name+"_"+p.name
        for f in p.iterdir():
            if f.suffix==".json" and f.stat().st_size or f.name in ("failure.txt","updates.csv"):
                copy(f,Path("case_data")/label/f.name)
    # Keep timeline inputs with outcomes so a reviewer can reconstruct streamed actions on CPU.
    for r in pd.read_csv(out/"methods.csv").itertuples():
        d=pd.read_csv(root/r.stage/(r.id+".csv"))
        assert len(d)==r.controls
        d.to_csv(dest/"case_data"/r.stage/(r.id+".csv.gz"),index=False,na_rep="NA",
                 compression={"method":"gzip","mtime":0})
    # Only raw immutable items go in the disk index. Derived tables have their own repo manifest.
    chunks={}
    items=stages+failed+[root/"source"]
    for p in items:
        for f in sorted(p.rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts:
                chunks[str(f.relative_to(root.parent))]=stream_hash(f)
    for f in (root/"audit.json",root/"preregistration.json"):
        chunks[str(f.relative_to(root.parent))]=stream_hash(f)
    manifest=root/"raw_hashes.json"
    if manifest.exists():
        assert read(manifest)==chunks
    else:
        save(manifest,chunks)
    save(dest/"raw_index.json",dict(path=str(manifest),sha256=sha(manifest),entries=len(chunks),
        relative_to=str(root.parent),full_resolution_vector_plots=str(root/"figures")))
    save(dest/"launches.json",index)
    save(dest/"export_hashes.json",{str(f.relative_to(root)):sha(f) for f in sorted(root.glob("figures/*"))})
    sources=sorted([*MODULE.glob("risk*.py"), *MODULE.glob("risk*.json"),*SCRIPTS.glob("*cobra_risk*.py")])
    save(dest/"source_hashes.json",{str(f.relative_to(REPO)):sha(f) for f in sources})
    elapsed=max(read(p/"exit.json")["end"] for p in stages)-min(read(p/"launch.json")["start"] for p in items[:-1])
    record=dict(root=str(root),git=meta["git rev-parse HEAD"].strip(),sealed=now(),preregistered=meta["preregistered"],
                attempts=len(index),successful=len(stages),failed=len(failed),prior_results_reused_as_trials=0,
                simulator_wall_s=sum(item["seconds"] for item in index),first_to_last_s=elapsed,
                tests=tested.read_text().split("Ran ")[-1].splitlines()[0],
                weights={s:read(root/("train_"+s)/"done.json") for s in ("H","S")},
                **read(out/"decision.json"))
    save(dest/"validation.json",record)
    (dest/"README.md").write_text(f"""# Cobra Flex 4F-0 审核索引

[中文记录与复现步骤](../../../experiments/2026-12-16_cobra_flex_risk_stop.md)。
只作开发观察；原有接触资格限制仍然有效。原始数据根目录：{root}。

1. 看 method_review.csv 的方法×结果、four_media.csv 的 24 个主条件、false_stops.csv 的通行反例。
   conditions.csv 覆盖 59 条；brakes.csv 的 29 个给定时刻不是学习样本，localization_ablation.csv
   同时列出直接指令和原 B1/H。H0 使用 H 权重但没有导航纠偏。H-Z 在 H 未请求时不能锁停。
2. prefixes.csv 记录首个报文差、斜坡、力矩和车体响应；direct.csv 比对 H/H-Z。
   windows.csv 与 breaks.csv 记录首次确认及其后的每次中断；near.csv 是另一种近停口径。
   不发令时，严格制动确认和保持为 NA，不能用自然近停代替。时间以沉降结束为 0 s。
   geometry.csv 是轮心，support.csv 是接触视图的分块 Z 分量，原始缺口在外盘 analysis/gaps.csv。
3. distinguishability.csv 是每个诊断发令时刻**之前**的可见差，不是检测分数。
   samples.csv 统计每轮不同样本；reports.csv 记录请求上升沿，非连续请求会产生新序号。
   shadow.csv、reconstruction.csv、invariance.csv、history_ablation.csv 为离线诊断。
4. training_H/S.csv 区分完整回合和末尾截断片段，episodes_H/S.csv 逐片段；reward_H/S.csv
   为有效转换各项累加，不是不同训练长度下的性能排名。case_data 保存批次配置、命令、回载探针结果、
   训练更新与压缩控制表。控制行先取传感帧和决策，执行上一拍决定，pos/dx 是区间末状态。
5. raw_index.json 指向外盘 raw_hashes.json。按各批 runtime.json 的 cases 顺序从 raw_*.npy
   取 [物理步, 槽, 43]，按 conditions.csv 的 n 裁剪；并行槽结束后的填充无效。
   0:3 质心 XYZ、3:7 轮心沿坡、7:10 世界线速、10 航向、11:15 轮速、15:19 轮角、
   19:23 接触 Z、23:27 斜坡目标、27:31 请求、31:35 限幅、35:39 提交、39:43 积分力矩项。
   yaw 文件为车体横摆率；tiles 末维为上游/中央/下游。训练 physics 的第 44 列为横摆率。
   均为 SI 单位，内部轮序 FL/FR/RL/RR。真实 Iq 不可用。
6. 图见 figures，矢量 PDF 在同名外盘目录。launches.json 含工程失败；不按 OS 退出码单独判成功。
   manifest.json 校验本审核包的其他文件；source_hashes.json 校验最终代码，实际分阶段源码以 launch.json 为准。
""",encoding="utf-8")
    save(dest/"manifest.json",{str(p.relative_to(dest)):sha(p) for p in sorted(dest.rglob("*")) if p.is_file()})
    ignored=subprocess.run(["git","check-ignore","--stdin"],input="".join(str(p.relative_to(REPO))+"\n"
            for p in dest.rglob("*") if p.is_file()),text=True,cwd=REPO,capture_output=True)
    assert ignored.returncode==1,(ignored.stdout,ignored.stderr)
    print(dest,len(read(dest/"manifest.json")),elapsed)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("dest",type=Path)
    cli.add_argument("--interrupted",type=Path)
    args=cli.parse_args()
    seal(args.root.resolve(),args.dest.resolve(),args.interrupted)
