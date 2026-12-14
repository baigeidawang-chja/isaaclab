"""Cache primary research evidence and the supplied firmware, without installing code."""

import argparse
import hashlib
import json
from pathlib import Path
import time
import urllib.request
import zipfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--firmware", type=Path, default=Path("/home/chja/Downloads/Cobra_Flex0519.zip"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    urls = {name + ".html": "https://arxiv.org/html/" + identifier for name, identifier in (
        ("R1", "2610.33735v1"), ("R3", "2209.15140v2"), ("R5", "2507.12731v1"),
        ("R6", "2208.00322v1"))}
    urls.update({name + ".json": "https://api.crossref.org/works/" + doi for name, doi in (
        ("R2_metadata", "10.1109/JSEN.2026.3735115"),
        ("R4a_metadata", "10.1016/j.conengprac.2023.105742"),
        ("R4b_metadata", "10.1016/j.conengprac.2026.107139"),
        ("R8_metadata", "10.1016/j.actaastro.2024.03.046"),
        ("CUSUM_metadata", "10.1093/biomet/41.1-2.100"))})
    base = "https://raw.githubusercontent.com/UMich-CURLY/slip_detection_DOB/94895314d995c0ea2ba8877ccfe141310159a3a1/"
    for file in ("README.md", "LICENSE", "src/system/husky_system.cpp",
                 "src/estimator/body_estimator.cpp", "src/core/InEKF.cpp"):
        urls["DOB_" + Path(file).name] = base + file
    receipts = []
    for filename, url in urls.items():
        item = dict(file=filename, url=url, accessed_unix_s=time.time())
        try:
            with urllib.request.urlopen(url, timeout=15) as response:
                data = response.read()
                item.update(status=response.status, resolved_url=response.url,
                            sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
            (args.output / filename).write_bytes(data)
        except Exception as error:
            item["error"] = str(error)
        receipts.append(item)
        print(json.dumps(item), flush=True)
    firmware = dict(path=str(args.firmware), files={}, interpretation="Source inspection only; hardware not received")
    if args.firmware.exists():
        firmware["sha256"] = hashlib.sha256(args.firmware.read_bytes()).hexdigest()
        with zipfile.ZipFile(args.firmware) as archive:
            for file in ("uart_ctrl.h", "movtion_module.h", "ddsm_ctrl.cpp", "ugv_advance.h",
                         "IMU_ctrl.h", "Cobra_Driver.ino", "ugv_config.h"):
                data = archive.read("Cobra_Flex0519/Cobra_Driver/" + file)
                firmware["files"][file] = hashlib.sha256(data).hexdigest()
    else:
        firmware["missing"] = True
    (args.output / "receipts.json").write_text(json.dumps(dict(sources=receipts, firmware=firmware), indent=2) + "\n")


if __name__ == "__main__":
    main()
