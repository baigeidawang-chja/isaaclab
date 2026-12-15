"""Archive primary research sources and exact access failures; no external code execution."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import requests

SOURCES={
    'T1_Bayesian2024':'https://arxiv.org/html/2407.11805v1',
    'T2_Racing2025':'https://arxiv.org/html/2509.15423v1',
    'T3_SixWheel2025':'https://www.mdpi.com/2075-1702/13/5/359',
    'T4_Excitation2016':'https://research.chalmers.se/en/publication/241863',
    'T5_ExcitationDesign':'https://publications.lib.chalmers.se/records/fulltext/244682/local_244682.pdf',
    'T6_OMRON_RevD':'https://assets.omron.eu/downloads/manual/en/v3/i642_ld-250_user_s_guide_users_manual_en.pdf',
    'HSE_cleaning':'https://www.hse.gov.uk/slips/cleaning.htm',
    'HSE_production':'https://www.hse.gov.uk/printing/slips/production.htm',
    'R4b_Active2026':'https://www.sciencedirect.com/science/article/pii/S0967066126003825',
    'T7_Grip2026':'https://www.sciencedirect.com/science/article/pii/S0967066126001140',
}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    out=a.root/'research_sources';out.mkdir(exist_ok=False);rows=[]
    for name,url in SOURCES.items():
        row=dict(id=name,url=url,accessed_unix_s=time.time())
        try:
            r=requests.get(url,timeout=30);row.update(status=r.status_code,final_url=r.url,content_type=r.headers.get('Content-Type'))
            suffix='.pdf' if r.content.startswith(b'%PDF') else '.html'
            target=out/(name+suffix);target.write_bytes(r.content)
            row.update(path=target.name,sha256=hashlib.sha256(r.content).hexdigest(),bytes=len(r.content),download_ok=r.status_code==200)
        except requests.RequestException as e:row.update(download_ok=False,error=str(e))
        rows.append(row);(out/'access_receipts.json').write_text(json.dumps(rows,indent=2))
        print(name,row.get('status'),row.get('download_ok'),flush=True)


if __name__=='__main__':main()
