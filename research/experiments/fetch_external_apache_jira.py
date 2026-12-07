"""Fetch unseen post-2020 Apache ASF Jira issues via official public REST API v2.

Verifies zero overlap with the JOSSE dataset and records SHA-256 manifest.
Source: https://issues.apache.org/jira/rest/api/2/search (Public ASF Jira, Apache-2.0 context)
"""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import ssl
import sys
import urllib.parse
import urllib.request

import certifi

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR / "research" / "experiments"))

from train_josse_v2 import load_clean_josse_with_resolved  # noqa: E402

APACHE_SEARCH_URL = "https://issues.apache.org/jira/rest/api/2/search"
JQL = 'created >= "2020-01-01" AND originalEstimate > 0 AND timespent >= 0 ORDER BY created ASC'
FIELDS = ",".join(
    [
        "key",
        "project",
        "issuetype",
        "priority",
        "status",
        "resolution",
        "assignee",
        "created",
        "resolutiondate",
        "duedate",
        "summary",
        "description",
        "timeoriginalestimate",
        "timespent",
        "issuelinks",
    ]
)


def fetch_external_apache_jira() -> dict:
    out_dir = ROOT_DIR / "research" / "data" / "external" / "apache_post2020"
    eval_dir = ROOT_DIR / "research" / "evaluation"
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    ctx = ssl.create_default_context(cafile=certifi.where())
    josse_df = load_clean_josse_with_resolved(ROOT_DIR / "research" / "data" / "external" / "josse")
    josse_keys = set(josse_df["issue_key"].astype(str))

    all_issues: list[dict] = []
    start_at = 0
    max_results = 100
    total = None

    while total is None or start_at < total:
        params = urllib.parse.urlencode(
            {
                "jql": JQL,
                "startAt": start_at,
                "maxResults": max_results,
                "fields": FIELDS,
            }
        )
        req = urllib.request.Request(
            f"{APACHE_SEARCH_URL}?{params}",
            headers={"User-Agent": "PM-Copilot-Phase7-Research"},
        )
        with urllib.request.urlopen(req, context=ctx, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        if total is None:
            total = int(payload.get("total", 0))
        batch = payload.get("issues", [])
        if not batch:
            break
        all_issues.extend(batch)
        start_at += len(batch)
        print(f"Fetched {len(all_issues)} / {total} Apache ASF Jira issues...")

    # Deduplicate by key and exclude any overlap with JOSSE
    seen: set[str] = set()
    clean_records: list[dict] = []
    overlap_removed = 0
    dup_removed = 0

    for item in all_issues:
        key = str(item.get("key", "")).strip()
        if not key:
            continue
        if key in josse_keys:
            overlap_removed += 1
            continue
        if key in seen:
            dup_removed += 1
            continue
        seen.add(key)

        f = item.get("fields") or {}
        proj = f.get("project") or {}
        prio = f.get("priority") or {}
        itype = f.get("issuetype") or {}
        assignee = f.get("assignee") or {}
        links = f.get("issuelinks") or []
        dep_count = sum(
            1
            for lk in links
            if any(
                kw in str((lk.get("type") or {}).get("name", "")).lower()
                for kw in ("depend", "block", "require", "sequence")
            )
            and ("outwardIssue" in lk or "inwardIssue" in lk)
        )

        clean_records.append(
            {
                "issue_key": key,
                "project_key": proj.get("key", ""),
                "project_name": proj.get("name", ""),
                "issue_type": itype.get("name", ""),
                "priority": prio.get("name", "Medium"),
                "assignee": assignee.get("displayName") or assignee.get("name") or "",
                "created_raw": f.get("created") or "",
                "resolved_raw": f.get("resolutiondate") or "",
                "due_date_raw": f.get("duedate") or "",
                "summary": f.get("summary") or "",
                "description": f.get("description") or "",
                "original_estimate_sec": f.get("timeoriginalestimate"),
                "time_spent_sec": f.get("timespent"),
                "dependency_count": dep_count,
            }
        )

    out_file = out_dir / "apache_post2020_jira.json"
    raw_json = json.dumps(clean_records, indent=2)
    out_file.write_text(raw_json, encoding="utf-8")
    sha256 = hashlib.sha256(raw_json.encode("utf-8")).hexdigest()

    manifest = {
        "dataset_name": "Apache Software Foundation Public Jira Issues (Post-2020 Unseen Cohort)",
        "source_endpoint": APACHE_SEARCH_URL,
        "jql_query": JQL,
        "license": "Apache Software Foundation public issue tracker (Apache-2.0 project ecosystem)",
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_fetched": len(all_issues),
        "josse_overlap_removed": overlap_removed,
        "duplicates_removed": dup_removed,
        "clean_disjoint_records": len(clean_records),
        "sha256": sha256,
        "output_file": str(out_file.relative_to(ROOT_DIR)),
    }
    (eval_dir / "external_apache_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    fetch_external_apache_jira()
