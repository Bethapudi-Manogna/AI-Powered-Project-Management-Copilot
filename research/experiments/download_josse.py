"""Download verified JOSSE raw Jira CSV exports and record provenance metadata.

Source: https://github.com/ml-see/josse (MIT License)
Zenodo Archive: https://doi.org/10.5281/zenodo.7022735 (CC-BY-4.0)
"""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import ssl
import urllib.parse
import urllib.request

import certifi

BASE_RAW_URL = (
    "https://raw.githubusercontent.com/ml-see/josse/main/dataset_replication/raw_data/"
)

JOSSE_SOURCE_FILES: list[str] = [
    "1_Spring JIRA 2019-05-10T02_36_03+0000.csv",
    "2_Spring JIRA 2019-05-10T02_36_56+0000.csv",
    "1_JBoss Issue Tracker 2019-05-09T21_01_59-0400.csv",
    "2_JBoss Issue Tracker 2019-05-09T21_47_57-0400.csv",
    "3_JBoss Issue Tracker 2019-05-09T21_51_46-0400.csv",
    "1_ASF JIRA 2019-05-10T02_08_53+0000.csv",
    "17_ASF JIRA 2019-05-10T02_31_02+0000.csv",
    "18_ASF JIRA 2019-05-10T02_31_52+0000.csv",
    "19_ASF JIRA 2020-09-17T16_07_01+0000.csv",
    "20_ASF JIRA 2020-09-18T09 11 50+0000.csv",
]


def download_josse_files(target_dir: Path, manifest_path: Path) -> dict:
    """Download JOSSE raw Jira CSV files and save SHA-256 manifest."""
    target_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    ctx = ssl.create_default_context(cafile=certifi.where())

    records: list[dict] = []
    for filename in JOSSE_SOURCE_FILES:
        encoded = urllib.parse.quote(filename)
        url = BASE_RAW_URL + encoded
        dest = target_dir / filename.replace(" ", "_")

        req = urllib.request.Request(url, headers={"User-Agent": "PM-Copilot-Research"})
        with urllib.request.urlopen(req, context=ctx, timeout=60) as resp:
            content = resp.read()

        dest.write_bytes(content)
        sha256 = hashlib.sha256(content).hexdigest()
        records.append(
            {
                "original_filename": filename,
                "local_filename": dest.name,
                "source_url": url,
                "bytes": len(content),
                "sha256": sha256,
            }
        )
        print(f"Downloaded {dest.name} ({len(content):,} bytes) | sha256={sha256[:12]}...")

    manifest = {
        "dataset_name": "JOSSE (JIRA Open-Source Software Effort Dataset) - Raw Jira CSV Subset",
        "source_repository": "https://github.com/ml-see/josse",
        "zenodo_doi": "10.5281/zenodo.7022735",
        "licenses": ["MIT (GitHub ml-see/josse)", "CC-BY-4.0 (Zenodo 7022735)"],
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": records,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    out_dir = root / "research" / "data" / "external" / "josse"
    manifest_file = root / "research" / "evaluation" / "josse_manifest.json"
    download_josse_files(out_dir, manifest_file)
