"""Archive primary documentation and explicit access failures, without dependencies."""

import argparse
import hashlib
import json
from pathlib import Path
import time
import urllib.request

SOURCES={
    "isaac45_fundamentals":"https://docs.isaacsim.omniverse.nvidia.com/4.5.0/physics/simulation_fundamentals.html",
    "omni1065_stability":"https://docs.omniverse.nvidia.com/kit/docs/omni_physics/106.5/dev_guide/guides/articulation_stability_guide.html",
    "physx541_dynamics":"https://nvidia-omniverse.github.io/PhysX/physx/5.4.1/docs/RigidBodyDynamics.html",
    "physx541_practices":"https://nvidia-omniverse.github.io/PhysX/physx/5.4.1/docs/BestPractices.html",
    "nasa_convergence":"https://www.grc.nasa.gov/www/wind/valid/tutorial/spatconv.html",
    "lugre1995.pdf":"https://lup.lub.lu.se/search/ws/files/6363840/8498924.pdf",
    "kim2022_slope_hold":"https://www.mdpi.com/2076-0825/11/11/339",
    "nasa2016_credibility.pdf":"https://www.nas.nasa.gov/assets/nas/pdf/papers/NASA-TP-2016-219422_and_JANNAF-GL-2016-0001.pdf",
}


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--output",type=Path,required=True);a=parser.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);rows=[]
    for name,url in SOURCES.items():
        row=dict(id=name,url=url,access_unix_s=time.time())
        try:
            request=urllib.request.Request(url,headers={"User-Agent":"Mozilla/5.0 Cobra research source audit"})
            with urllib.request.urlopen(request,timeout=30) as response:
                data=response.read();row.update(status=response.status,final_url=response.url,content_type=response.headers.get("Content-Type"))
            path=a.output/(name if name.endswith(".pdf") else name+".html")
            path.write_bytes(data);row.update(path=str(path),sha256=hashlib.sha256(data).hexdigest(),size=len(data))
        except Exception as e:row.update(error=repr(e),status="access_failed_not_fulltext_verified")
        rows.append(row);print(name,row["status"],flush=True)
        (a.output/"receipts.json").write_text(json.dumps(rows,indent=2))


if __name__=="__main__":main()
