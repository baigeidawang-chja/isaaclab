"""Episode-local, indexed lossless storage. Never extend a slot past its last interval."""
import io
import math
import numpy as np
import zipfile
from cobra_r2_config import MiB, ROOT, digest, space, mount, admit, shutil


def store(folder, slot, arrays, kind, check=space):
    if not folder.resolve().is_relative_to(ROOT):
        raise PermissionError(folder)
    path=folder/f"car_{slot:03d}.npz"
    length=len(arrays["rx"])
    assert 0<length<=1500
    if path.exists():
        raise FileExistsError(path)
    for name,x in arrays.items():
        if name in ("raw","tiles","extra"):
            assert len(x)==length*100
        assert x.dtype.kind not in "OU"
    need=sum(x.nbytes for x in arrays.values())
    snapshot=check(max(80*MiB,need+16*MiB) if "raw" in arrays else need+4*MiB,kind)
    index=[]
    with zipfile.ZipFile(path,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for name,x in arrays.items():
            step=5000 if name in ("raw","tiles","extra") else len(x)+1
            for a in range(0,len(x),step):
                part=x[a:a+step]
                key=f"{name}_{a}.npy"
                # Two small in-memory chunks at most. Disk only receives the final ZIP member.
                # One exclusive producer. Use the actual in-flight ZIP offset; leave a
                # separate allowance for Kit, receipts, and the supervisor's lease.
                if check is space:
                    mount()
                    used=max(snapshot["logical"],snapshot["allocated"])
                    admit(used,shutil.disk_usage(ROOT).free,part.nbytes+z.fp.tell()+4*MiB,kind)
                else:
                    check(part.nbytes+MiB,kind)
                b=io.BytesIO()
                np.save(b,part,allow_pickle=False)
                z.writestr(key,b.getbuffer())
                index.append((name,a,a+len(part)))
    return dict(slot=slot,ticks=length,path=path.name,sha=digest(path),chunks=index,
                logical=need,compressed=path.stat().st_size)


def restore(folder,index):
    p=folder/index["path"]
    assert digest(p)==index["sha"]
    groups={}
    with zipfile.ZipFile(p) as z:
        for name,start,end in index["chunks"]:
            seg=np.load(io.BytesIO(z.read(f"{name}_{start}.npy")),allow_pickle=False)
            parts=groups.setdefault(name,[])
            assert sum(map(len,parts))==start and len(seg)==end-start
            parts.append(seg)
    return {k:np.concatenate(rows) for k,rows in groups.items()}
