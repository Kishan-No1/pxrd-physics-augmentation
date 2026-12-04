#!/usr/bin/env python3
"""Download the external measured cohorts after Stage 1 and log each file (pre-registration 6.1-6.2).

It refuses to download or register anything until the tag `prereg-stage1` exists in the
public GitHub repo, so no measured file can predate the registration by accident.

Run from the cod/ folder (standard library only):

    python3 cohort/download_measured.py status
        Read-only preflight: is the Stage 1 tag on GitHub, what is the current opXRD
        record on Zenodo (version, file, MD5, and whether it matches the MD5 noted in
        the plan), and how much disk is free. Safe at any time.

    python3 cohort/download_measured.py opxrd
        Downloads opXRD from Zenodo (about 1.4 GB, resumable), checks Zenodo's MD5,
        adds SHA-256, and logs it.

    python3 cohort/download_measured.py rruff ~/Downloads/<file>.zip ... --url <page or file URL>
        RRUFF asks visitors to confirm they are human, so Kishan downloads its powder
        zips in a browser; this command copies them in, hashes them and logs them. It
        refuses a file whose modification time is earlier than the Stage 1 commit.

Files land in cod/real_data_external/ (the name matches the sync and staging guards,
so it is never sent to a cloud pod or staged into the public repo). The log is
cod/real_data_external/DOWNLOAD_LOG.jsonl, one JSON object per file.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

COD = Path(__file__).resolve().parents[1]
DEST = COD / "real_data_external"
LOG = DEST / "DOWNLOAD_LOG.jsonl"
REPO = "Kishan-No1/pxrd-physics-augmentation"
TAG = "prereg-stage1"
ZENODO_RECORD = "15298026"
PLAN_MD5 = "e8e9800a8ecd2b7f01a764fdf77d5c53"  # opXRD v11, noted when the plan was drafted (6.1)
UA = {"User-Agent": "pxrd-prereg-downloader/1.0 (python urllib)"}


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def get_json(url: str) -> dict:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return json.load(r)


def stage1() -> dict | None:
    """The Stage 1 commit (sha and UTC time) if the tag exists on GitHub, else None."""
    out = subprocess.run(["git", "ls-remote", "--tags", f"https://github.com/{REPO}.git", f"{TAG}*"],
                         capture_output=True, text=True, timeout=60)
    if out.returncode != 0:
        sys.exit(f"could not reach GitHub to check the {TAG} tag:\n{out.stderr.strip()}")
    refs = dict(reversed(line.split("\t")) for line in out.stdout.strip().splitlines() if line)
    sha = refs.get(f"refs/tags/{TAG}^{{}}") or refs.get(f"refs/tags/{TAG}")
    if not sha:
        return None
    when = get_json(f"https://api.github.com/repos/{REPO}/commits/{sha}")["commit"]["committer"]["date"]
    return {"commit": sha, "commit_time_utc": when}


def require_stage1() -> dict:
    s = stage1()
    if s is None:
        sys.exit(f"STOP: the tag {TAG} is not on github.com/{REPO} yet. Nothing was downloaded. "
                 "Data comes only after the Stage 1 release (STAGE1_CHECKLIST.md step D).")
    return s


def hashes(path: Path) -> tuple[str, str]:
    md5, sha = hashlib.md5(), hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            md5.update(block)
            sha.update(block)
    return md5.hexdigest(), sha.hexdigest()


def log(entry: dict) -> None:
    DEST.mkdir(exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(json.dumps(entry, indent=2, ensure_ascii=False))


def opxrd_record() -> dict:
    rec = get_json(f"https://zenodo.org/api/records/{ZENODO_RECORD}/versions/latest")
    zips = [f for f in rec["files"] if f["key"].endswith(".zip")]
    if len(zips) != 1:
        sys.exit(f"expected one .zip in Zenodo record {rec['id']}, found {[f['key'] for f in rec['files']]}")
    f = zips[0]
    return {"record_id": str(rec["id"]), "version": rec["metadata"].get("version"),
            "publication_date": rec["metadata"].get("publication_date"),
            "file": f["key"], "bytes": f["size"], "md5": f["checksum"].removeprefix("md5:"),
            "url": f["links"]["self"]}


def free_gb() -> float:
    return shutil.disk_usage(COD).free / 1e9


def cmd_status(_args) -> None:
    s = stage1()
    print(f"Stage 1 tag {TAG}: " + (f"present, commit {s['commit'][:12]} at {s['commit_time_utc']}" if s
                                    else "NOT on GitHub yet (downloads will refuse)"))
    r = opxrd_record()
    same = r["md5"] == PLAN_MD5
    print(f"opXRD on Zenodo: record {r['record_id']}, version {r['version']}, published {r['publication_date']}, "
          f"{r['file']} {r['bytes'] / 1e9:.2f} GB, md5 {r['md5']} "
          + ("(matches the plan's v11 MD5)" if same else f"(DIFFERS from the plan's {PLAN_MD5}: log it, don't fix it)"))
    print(f"free disk: {free_gb():.0f} GB; destination {DEST}")
    print("RRUFF: browser download by Kishan (the site asks visitors to confirm they are human), "
          "then `rruff <files> --url <url>`")


def cmd_opxrd(_args) -> None:
    s = require_stage1()
    r = opxrd_record()
    if free_gb() < 3 * r["bytes"] / 1e9:
        sys.exit(f"not enough free disk: {free_gb():.0f} GB free, want 3x the {r['bytes'] / 1e9:.1f} GB file")
    out = DEST / "opxrd" / r["file"]
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(out.suffix + ".part")
    started = now()
    subprocess.run(["curl", "-L", "--fail", "-C", "-", "--retry", "5", "-o", str(part), r["url"]], check=True)
    md5, sha = hashes(part)
    if md5 != r["md5"]:
        sys.exit(f"MD5 mismatch: got {md5}, Zenodo says {r['md5']}. Kept {part}; delete it and rerun.")
    part.rename(out)
    log({"source": "opXRD", "started_utc": started, "finished_utc": now(), "url": r["url"],
         "zenodo_record": r["record_id"], "version": r["version"], "file": str(out.relative_to(COD)),
         "bytes": out.stat().st_size, "md5": md5, "sha256": sha,
         "matches_plan_md5": md5 == PLAN_MD5, "stage1": s})


def cmd_rruff(args) -> None:
    s = require_stage1()
    t0 = dt.datetime.fromisoformat(s["commit_time_utc"].replace("Z", "+00:00"))
    for src in map(Path, args.files):
        src = src.expanduser().resolve()
        mtime = dt.datetime.fromtimestamp(src.stat().st_mtime, dt.timezone.utc)
        if mtime < t0:
            sys.exit(f"STOP: {src.name} was modified at {mtime.isoformat()}, before the Stage 1 commit "
                     f"({s['commit_time_utc']}). Download it again; nothing was registered.")
        out = DEST / "rruff" / src.name
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            sys.exit(f"{out} already exists; not overwriting")
        shutil.copy2(src, out)
        md5, sha = hashes(out)
        log({"source": "RRUFF", "registered_utc": now(), "downloaded_utc_mtime": mtime.isoformat(timespec="seconds"),
             "url": args.url, "file": str(out.relative_to(COD)), "bytes": out.stat().st_size,
             "md5": md5, "sha256": sha, "downloaded_by": "Kishan, in a browser", "stage1": s})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status").set_defaults(fn=cmd_status)
    sub.add_parser("opxrd").set_defaults(fn=cmd_opxrd)
    p = sub.add_parser("rruff")
    p.add_argument("files", nargs="+")
    p.add_argument("--url", required=True, help="the RRUFF page or file URL the files came from")
    p.set_defaults(fn=cmd_rruff)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
