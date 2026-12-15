"""Bounded primary-source archive for3B-R; failed retrievals stay explicit."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import urllib.request

SOURCES={
 'physx_patch':'https://nvidia-omniverse.github.io/PhysX/physx/5.4.1/_api_build/structPxFrictionType.html',
 'physx_dynamics':'https://nvidia-omniverse.github.io/PhysX/physx/5.4.1/docs/RigidBodyDynamics.html',
 'physx_simulation':'https://nvidia-omniverse.github.io/PhysX/physx/5.4.1/docs/Simulation.html',
 'smallsteps':'https://mmacklin.com/smallsteps.pdf',
 'xpbd':'https://mmacklin.com/xpbd.pdf',
 'nasa_convergence':'https://www.grc.nasa.gov/www/wind/valid/tutorial/spatconv.html',
 'odrive_control':'https://docs.odriverobotics.com/v/latest/manual/control.html',
 'odrive_source':'https://raw.githubusercontent.com/odriverobotics/ODrive/fw-v0.5.6/Firmware/MotorControl/controller.cpp',
 'nourizadeh':'https://onlinelibrary.wiley.com/doi/full/10.1002/rob.22141',
 'nourizadeh_doi':'https://onlinelibrary.wiley.com/doi/10.1002/rob.22141',
 'omron_ld250':'https://assets.omron.eu/downloads/manual/en/v3/i642_ld-250_user_s_guide_users_manual_en.pdf',
 'omron_ld_oem':'https://robotics.omron.com/wp-content/uploads/2025/07/11970-000_K_LD_UG.pdf',
 'hse_cleaning':'https://www.hse.gov.uk/slips/cleaning.htm',
 'hse_oil':'https://www.hse.gov.uk/printing/slips/production.htm',
 'ieee_candidate_unavailable':'https://ieeexplore.ieee.org/document/11565706',
}


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--only',choices=sorted(SOURCES));a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);rows=[]
    for key,url in SOURCES.items():
        if a.only and key!=a.only:continue
        row=dict(id=key,url=url,access_unix_s=time.time())
        try:
            request=urllib.request.Request(url,headers={'User-Agent':'Cobra-research-source-audit/1.0'})
            with urllib.request.urlopen(request,timeout=25) as response:
                raw=response.read();row.update(status=response.status,final_url=response.url,content_type=response.headers.get('Content-Type'))
            suffix='.pdf' if raw.startswith(b'%PDF') else '.cpp' if key=='odrive_source' else '.html'
            path=a.output/(key+suffix);path.write_bytes(raw)
            row.update(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
        except Exception as error:row.update(status='unavailable',error=str(error))
        rows.append(row);(a.output/'receipts.json').write_text(json.dumps(rows,indent=2))
        print(key,row['status'],flush=True)


if __name__=='__main__':main()
