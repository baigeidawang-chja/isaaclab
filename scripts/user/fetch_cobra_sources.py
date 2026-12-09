"""Archive official Cobra resources and retrieval failures without installing anything."""

import argparse
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

SOURCES = {
    "wiki.html": "https://www.waveshare.net/wiki/Cobra_Flex",
    "firmware.zip": "https://www.waveshare.net/w/upload/7/7b/Cobra_Flex0519.zip",
    "ros2.zip": "https://www.waveshare.net/w/upload/6/69/Cobra_flex_base.zip",
    "dimensions.pdf": "https://www.waveshare.net/w/upload/e/eb/Cobra_Flex_%E5%B0%BA%E5%AF%B8%E5%9B%BE.pdf",
    "step.zip": "https://www.waveshare.net/w/upload/9/97/Cobra_Flex_step%E6%A8%A1%E5%9E%8B.zip",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=False)
    records = []
    for filename, url in SOURCES.items():
        record = {"filename": filename, "url": url, "retrieved_at": datetime.datetime.now().isoformat()}
        try:
            path = args.destination / filename
            response = subprocess.run(
                ["curl", "-L", "--fail", "--max-time", "60", "--max-filesize", "104857600",
                 "-D", str(path.with_suffix(path.suffix + ".headers")), "-o", str(path), url],
                capture_output=True, text=True, timeout=70)
            record["curl_returncode"] = response.returncode
            record["curl_stderr"] = response.stderr
            if response.returncode:
                raise RuntimeError(response.stderr)
            data = path.read_bytes()
            record.update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest(), status="downloaded")
            if filename.endswith(".zip"):
                with zipfile.ZipFile(path) as archive:
                    dest = args.destination / path.stem
                    for member in archive.infolist():
                        if not (dest / member.filename).resolve().is_relative_to(dest.resolve()):
                            raise ValueError("Unsafe ZIP path.")
                    archive.extractall(dest)
        except Exception as error:
            record.update(status="failed", error=repr(error))
        records.append(record)
        (args.destination / "manifest.json").write_text(json.dumps(records, indent=2))
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
