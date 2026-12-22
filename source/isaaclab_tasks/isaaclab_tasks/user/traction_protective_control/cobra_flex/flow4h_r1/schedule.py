"""Version selection from measured commissioning receipts, never from a public demonstration."""
from pathlib import Path
from hashlib import sha256
import json


def digest(root):
    return sha256(root.read_bytes()).hexdigest()


def configure(args,root,slots,hashes):
    qualification=root/"turn_qualification.json"
    audit=json.loads(qualification.read_text())
    for path,h in audit["evidence"].items():
        assert digest(root/path)==h
    assert audit["grade"]==8
    approved=all(audit["passed"][side] for side in ("left","right"))
    if approved:
        assert audit["measured_path_fit"] and audit["full_return_verified"]
    result=dict(dry_qualified=approved,qualification=digest(qualification),readiness="envelope",
                correction=args.version)
    if args.stage=="formal":
        seal=json.loads((root/"frozen.json").read_text())
        assert result==seal["settings"]
        for f,h in seal["code"].items():
            assert hashes[f]==h
        assert all(c["method"] in seal["methods"] for c in slots)
        result.update(seal= digest(root/"frozen.json"))
    else:
        assert not (root/"frozen.json").exists()
    return result
