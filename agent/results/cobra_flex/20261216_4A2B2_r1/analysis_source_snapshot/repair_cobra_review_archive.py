"""Restore trackable review artifacts without changing external historical data."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
from run_cobra_torque_capacity import REPO,save,digest


def ignored(path):
    result=subprocess.run(['git','check-ignore','-v',str(path)],cwd=REPO,text=True,capture_output=True)
    return result.returncode==0,result.stdout.strip()


def manifest(bundle):
    files=[]
    for f in sorted(bundle.rglob('*')):
        if not f.is_file() or f.name=='archive_manifest.json':continue
        if ignored(f)[0]:continue
        files.append(dict(path=str(f.relative_to(bundle)),bytes=f.stat().st_size,sha256=digest(f)))
    save(bundle/'archive_manifest.json',files)
    return files


def main(root):
    bundle=REPO/'agent/results/cobra_flex/20261216_4A2AB_r1'
    old=json.loads(subprocess.check_output(['git','show','8bcfa19a:'+str((bundle/'archive_manifest.json').relative_to(REPO))],cwd=REPO))
    save(root/'archive_manifest_before_repair.json',old)
    before=[]
    for item in old:
        path=bundle/item['path'];isignored,rule=ignored(path)
        tracked=subprocess.run(['git','ls-files','--error-unmatch',str(path)],cwd=REPO,capture_output=True).returncode==0
        before.append(dict(path=item['path'],exists=path.is_file(),ignored=isignored,rule=rule,tracked=tracked))
    copied=[]
    for src in sorted((bundle/'runs').rglob('*')):
        if not src.is_file():continue
        dest=bundle/'case_data'/src.relative_to(bundle/'runs');dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():assert digest(dest)==digest(src),'Do not overwrite edited review file'
        else:shutil.copy2(src,dest)
        assert digest(src)==digest(dest) and not ignored(dest)[0]
        copied.append(str(dest.relative_to(bundle)))
    for src in bundle.glob('*.log'):
        dest=src.with_suffix('.txt')
        if dest.exists():assert digest(src)==digest(dest)
        else:shutil.copy2(src,dest)
    inventory=manifest(bundle)
    save(root/'archive_repair_audit.json',dict(bundle=str(bundle),before=before,copied= copied,
        manifest_files=len(inventory),manifest_has_ignored_files=False,
        local_restored=True,git_trackable=True,remote_committed=False,
        original_ignored_runs_preserved=True,no_global_ignore_change=True))
    print('RESTORED',len(copied),'case files;',len(inventory),'manifest files')
    older=REPO/'agent/results/cobra_flex/20261215_4A1_r1'
    olddelivery=json.loads(subprocess.check_output(['git','show','8bcfa19a:'+str((older/'delivery_manifest.json').relative_to(REPO))],cwd=REPO))
    save(root/'4A1_delivery_manifest_before_repair.json',olddelivery)
    restored=[]
    for src in sorted((older/'runs').rglob('*')):
        if not src.is_file():continue
        dst=older/'case_data'/src.relative_to(older/'runs');dst.parent.mkdir(parents=True,exist_ok=True)
        if dst.exists():assert digest(dst)==digest(src)
        else:shutil.copy2(src,dst)
        assert not ignored(dst)[0];restored.append(str(dst.relative_to(older)))
    for src in older.glob('*.log'):
        dst=src.with_suffix('.txt')
        if dst.exists():assert digest(dst)==digest(src)
        else:shutil.copy2(src,dst)
    olddelivery['bundle_files']={str(f.relative_to(older)):digest(f) for f in older.rglob('*')
        if f.is_file() and f.name not in ('delivery_manifest.json','archive_manifest.json') and not ignored(f)[0]}
    olddelivery['archive_repair']={'historical_head_and_document_inputs_preserved':True,
        'case_data_replaces_ignored_runs':True,'remote_committed':False,'original_local_runs_preserved':True}
    save(older/'delivery_manifest.json',olddelivery);manifest(older)
    save(root/'4A1_archive_repair_audit.json',dict(restored=restored,local_complete=True,trackable=True,remote_committed=False))
    print('4A1 RESTORED',len(restored),'case files')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);a=p.parse_args();main(a.root)
