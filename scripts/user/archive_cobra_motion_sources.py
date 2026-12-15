"""Archive primary3C1 sources with retrieval failures, never external code execution."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import urllib.request

SOURCES = {
    'drive_2025.html': 'https://arxiv.org/html/2506.16593v1',
    'drive_tag.json': 'https://api.github.com/repos/norlab-ulaval/DRIVE/git/ref/tags/DRIVE-article',
    'drive_readme.md': 'https://raw.githubusercontent.com/norlab-ulaval/DRIVE/DRIVE-article/README.md',
    'slip_rate_2024.html': 'https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2024.1320261/full',
    'cargo_rover_2025.html': 'https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2025.1638667/full',
    'hse_cleaning.html': 'https://www.hse.gov.uk/slips/cleaning.htm',
    'hse_production.html': 'https://www.hse.gov.uk/printing/slips/production.htm',
    'omron_ld250.pdf': 'https://assets.omron.eu/downloads/manual/en/v3/i642_ld-250_user_s_guide_users_manual_en.pdf',
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--supplement', action='store_true')
    a = p.parse_args(); a.output.mkdir(parents=True, exist_ok=False)
    sources = SOURCES if not a.supplement else {
        'omron_assembly_revA.pdf': 'https://files.omron.eu/downloads/latest/manual/en/22518-000_mobile_robot_ld-250_assembly_instructions_instruction_manual_en.pdf?v=2',
        'drive2023.html': 'https://arxiv.org/html/2309.10718v2',
        'drive_datasets.html': 'https://github.com/norlab-ulaval/Norlab_wiki/wiki/DRIVE-datasets',
    }
    rows = []
    for name, url in sources.items():
        row = dict(file=name, url=url, retrieval_unix_s=time.time())
        try:
            request = urllib.request.Request(url, headers={'User-Agent': 'CobraResearch/3C1'})
            with urllib.request.urlopen(request, timeout=45) as response:
                body = response.read()
                row.update(status=response.status, final_url=response.url, content_type=response.headers.get('Content-Type'))
            (a.output/name).write_bytes(body)
            row.update(bytes=len(body), sha256=hashlib.sha256(body).hexdigest())
        except Exception as exc:
            row.update(error=repr(exc))
        rows.append(row)
        (a.output/'manifest.json').write_text(json.dumps(rows, indent=2))
        print(name, row.get('status', row.get('error')), flush=True)


if __name__ == '__main__':
    main()
