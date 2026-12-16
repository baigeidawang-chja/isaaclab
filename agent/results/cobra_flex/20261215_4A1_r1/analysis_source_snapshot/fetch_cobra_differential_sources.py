"""Archive primary research sources and failures; no installation or simulator."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import urllib.request

SOURCES={
    'cobra_flex.html':'https://www.waveshare.net/wiki/Cobra_Flex',
    'ddsm400.html':'https://www.waveshare.net/wiki/DDSM400',
    'mandow2007.pdf':'https://babel.isa.uma.es/_utils/downloads/logdownloads.php?f=downloads%2Fjafma%2Fpapers%2Fmandow2007ekw.pdf&t=pdf&u=jafma',
    'kozlowski2004.pdf':'https://www.amcs.uz.zgora.pl/?action=download&pdf=AMCS_2004_14_4_5.pdf',
    'yu2009.pdf':'https://vigir.missouri.edu/~gdesouza/Research/Conference_CDs/IEEE_IROS_2009/papers/0407.pdf',
    'physx54_dynamics.html':'https://nvidia-omniverse.github.io/PhysX/physx/5.4.0/docs/RigidBodyDynamics.html',
    'nxp_an13038.pdf':'https://www.nxp.com/docs/en/application-note/AN13038.pdf',
}


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    out=a.root/'primary_sources';out.mkdir(exist_ok=True);results=[]
    for name,url in SOURCES.items():
        result=dict(name=name,url=url,access_unix_s=time.time())
        try:
            request=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0 research-source-audit'})
            with urllib.request.urlopen(request,timeout=25) as response:
                content=response.read();result.update(status=response.status,final_url=response.url,content_type=response.headers.get('Content-Type'))
            if name.endswith('.pdf') and not content.startswith(b'%PDF'):raise ValueError('Not a PDF response')
            (out/name).write_bytes(content);result.update(bytes=len(content),sha256=hashlib.sha256(content).hexdigest())
        except Exception as e:result['error']=repr(e)
        results.append(result);print(name,result.get('status'),result.get('error',''),flush=True)
        (out/'index.json').write_text(json.dumps(results,indent=2))

if __name__=='__main__':main()
