"""Archive primary3B sources with explicit failures and local firmware provenance."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import urllib.request
import zipfile

URLS={
    "R7a_2604.02401v2.html":"https://arxiv.org/html/2604.02401v2",
    "R7b_2508.09963v1.html":"https://arxiv.org/html/2508.09963v1",
    "C6_MPS_1905.10691v3.html":"https://arxiv.org/html/1905.10691v3",
    "R9_safety_filter_2309.05837.html":"https://arxiv.org/html/2309.05837v2",
    "C7_predictive_filter.html":"https://arxiv.org/html/1812.05506v4",
    "DDSM400.html":"https://www.waveshare.net/wiki/DDSM400",
}
SUPPLEMENT={
    "C8_Astrom_Rundqwist_1989.pdf":"https://skoge.folk.ntnu.no/puublications_others/1989_Astrom-Rundqwist_anti-windup_ACC-conference.pdf",
    "C8_Lund_record.html":"https://www.lu.se/publikation/df54a5f6-da7d-46e1-8c90-205fb41bfc06",
    "R9_publisher.html":"https://www.annualreviews.org/content/journals/10.1146/annurev-control-071723-102940",
    "R10_Robotica.html":"https://www.cambridge.org/core/journals/robotica/article/an-experimental-evaluation-of-robotstopping-approaches-for-improving-fluency-in-collaborative-robotics/C162D92AEEA096FB95A49E60E00D189E",
}


def main():
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True)
    p.add_argument("--supplement",action="store_true");a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);receipts=[]
    for name,url in (SUPPLEMENT if a.supplement else URLS).items():
        row=dict(url=url,file=name,access_unix_s=time.time())
        try:
            req=urllib.request.Request(url,headers={"User-Agent":"Mozilla/5.0 research source audit"})
            with urllib.request.urlopen(req,timeout=20) as response:
                data=response.read();row.update(status=response.status,final_url=response.url)
            (a.output/name).write_bytes(data);row.update(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
        except Exception as error:row["error"]=str(error)
        receipts.append(row);print(row,flush=True)
        (a.output/"receipts.json").write_text(json.dumps(receipts,indent=2))
    path=Path.home()/"Downloads/Cobra_Flex0519.zip"
    if path.exists():
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                if "/Cobra_Driver/" in name and name.rsplit("/",1)[-1] in ("movtion_module.h","ugv_config.h","uart_ctrl.h","ddsm_ctrl.cpp","ugv_advance.h"):
                    data=z.read(name);dest=a.output/name.rsplit("/",1)[-1];dest.write_bytes(data)
                    receipts.append(dict(source=str(path),archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                         member=name,file=dest.name,sha256=hashlib.sha256(data).hexdigest()))
    else:receipts.append(dict(missing_firmware=str(path)))
    (a.output/"receipts.json").write_text(json.dumps(receipts,indent=2))


if __name__=="__main__":main()
