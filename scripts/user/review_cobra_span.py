"""Read-only physical evidence replay. No simulator, optimizer, permit issuance to hardware or archive writes."""
import argparse
from pathlib import Path
import tempfile

from run_cobra_span import PHYSICS,base,stage,digest,read
from verify_cobra_span import inspect


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("batches",nargs="*")
    parser.add_argument("--all",action="store_true")
    args=parser.parse_args()
    root=args.root.resolve()
    state=read(root/"state.json")
    assert not state["active"] and "close" in state["stages"]
    index=read(root/"index.json")
    assert digest(root/"state.json")==index["state"]
    expected=read(root/"hashes.json")
    assert digest(root/"preregistration.json")== (root/"seal.sha256").read_text().strip()
    if args.all:
        for key,v in expected.items():
            assert digest(root/key)==v,key
    names=[b for b in state["stages"] if base(b) in PHYSICS and "score_"+b in state["stages"]]
    for b in (names if args.all else args.batches):
        if b not in names:
            raise ValueError(b)
        for s in (b,"score_"+b):
            p=stage(root,s)
            assert digest(p/"hashes.json")==state["stages"][s]["seal"]
            if not args.all:
                for k,h in read(p/"hashes.json").items():
                    assert digest(p/k)==h,k
        with tempfile.TemporaryDirectory() as folder:
            out=Path(folder)
            rows=inspect(root,b,out)
            import json
            actual=json.loads(json.dumps(rows,allow_nan=False,default=lambda x:x.item()))
            expect=read(stage(root,"score_"+b)/"rows.json")
            assert actual==expect
            assert read(out/"prefix_hash.json")==read(stage(root,"score_"+b)/"prefix_hash.json")
            print(b,len(rows),"verified",sum(r["MC"] for r in rows))
    if not args.all and not args.batches:
        print("Physical batches:",*names)


if __name__=="__main__":
    main()
