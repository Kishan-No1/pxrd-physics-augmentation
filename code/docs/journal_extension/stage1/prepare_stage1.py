#!/usr/bin/env python3
"""Stage the pre-registration's Stage 1 commit in a clone of the public repo.

Default (--mode hashes): the public commit holds the pre-registration and a
SHA256SUMS manifest of every code file and training-data input that Stage 1
locks. The code stays private until the journal submission (pre-registration
section 11, and the repo README's "released after review"); anyone can check
the released code against the manifest then. --mode code also copies the code
itself into code/ for an immediate release.

The script never runs git add, commit, tag or push. It writes files into the
clone's working tree, checks them, and prints what to review and do next.

Run from the cod/ folder:
    .venv/bin/python docs/journal_extension/stage1/prepare_stage1.py \
        --repo ../stage1_repo            # rehearsal: reports what is unfinished
    ... --strict                         # Stage 1 day: fails on anything unfinished
"""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import subprocess
import sys
from pathlib import Path

COD = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
PREREG = COD / "PREREGISTRATION_external_validation.md"

# Run-time files the 5.3 table did not list on Nov 10: imported by the run and
# analysis scripts (traced Nov 11), executed on the pods, or written for W1.
EXTRA_CODE = [
    "preprocessing/simpod/__init__.py",
    "training/split.py",
    "training/cache_patterns.py",
    "training/prereg_stats.py",
    "training/tests/test_prereg_stats.py",
    "training/reroot_paths.py",
    "cloud/setup_instance.sh",
    "cloud/sync_journal.sh",
    "cloud/run_journal.sh",
    "cohort/pyproject.toml",
    "cohort/uv.lock",
    # Added Nov 12 after the dry run (D-24): the cohort builder, the guarded downloader, the
    # Stage 3 scoring and analysis scripts, the power simulation and the model role map, with
    # their tests, so the whole pipeline is public before any data exists.
    "cohort/build_cohort.py",
    "cohort/sources.py",
    "cohort/labels.py",
    "cohort/cu_convert.py",
    "cohort/twin_levels.py",
    "cohort/download_measured.py",
    "cohort/tests/conftest.py",
    "cohort/tests/synth.py",
    "cohort/tests/test_build.py",
    "cohort/tests/test_cu_convert.py",
    "cohort/tests/test_labels.py",
    "cohort/tests/test_twin_levels.py",
    "training/score_cohort.py",
    "training/run_analysis.py",
    "training/power_sim.py",
    "training/prereg_models.csv",
    "training/tests/test_stage3.py",
]
# What the 38 new models train and validate on (5.2). Hashed, never published.
DATA_INPUTS = [
    "training/output/folds_papersplit.parquet",
    "training/output/patterns_f16_papersplit.npy",
    "training/output/patterns_f16_papersplit.order.parquet",
]
FORBIDDEN_PATH = re.compile(r"(Exp_data|real_data|RESTRICTED|credentials|pranav_drive_package)", re.I)
SECRET = re.compile(r"(AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,}|github_pat_\w{20,}|sk-[A-Za-z0-9]{20,}"
                    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----|api[_-]?key\s*[:=]\s*['\"][^'\"]{12,})", re.I)
MAX_BYTES = 5_000_000


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def table_files(text: str) -> dict[str, str]:
    sec = text.split("### 5.3", 1)[1].split("### 5.4", 1)[0]
    # Code table only (the data-input table follows its own caption). Any file type is accepted;
    # until Nov 12 this matched only .py/.sh/.toml/.lock and missed training/prereg_models.csv.
    code = sec.split("Training-data inputs", 1)[0]
    return dict(re.findall(r"^\| ([\w/\.\-]+\.\w+) \| ([0-9a-f]{64})", code, re.M))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", type=Path, required=True, help="clone of the public repo")
    ap.add_argument("--mode", choices=("hashes", "code"), default="hashes")
    ap.add_argument("--strict", action="store_true", help="exit 1 if anything is unfinished")
    args = ap.parse_args()
    repo = args.repo.resolve()
    if not (repo / ".git").exists():
        sys.exit(f"{repo} is not a git clone")

    text = PREREG.read_text(encoding="utf-8")
    problems: list[str] = []

    # 1. The pre-registration must be final.
    status = re.search(r"^\*\*Status:\*\*.*$", text, re.M)
    if status is None or "DRAFT" in status.group(0):
        problems.append("Status line still says DRAFT (set it to the registration date at Stage 1)")
    if "approval pending" in text:
        problems.append("Authors line still says '(approval pending)' (remove once Pranav approves)")
    if re.search(r"\bv[12]\b(?!\d)", text.replace("v11", "")):
        problems.append("a v1/v2 version label is back in the text")

    # 2. Hashes: the 5.3 table against the files as they are now.
    listed = table_files(text)
    code_files = sorted(set(listed) | set(EXTRA_CODE))
    missing = [f for f in code_files if not (COD / f).exists()]
    if missing:
        sys.exit(f"files named for Stage 1 are missing: {missing}")
    code_hashes = {f: sha256(COD / f) for f in code_files}
    stale = [f for f, h in listed.items() if code_hashes[f] != h]
    unlisted = [f for f in code_files if f not in listed]
    if stale:
        problems.append(f"5.3 table hashes out of date for: {', '.join(stale)}")
    if unlisted:
        problems.append(f"5.3 table does not list: {', '.join(unlisted)}")
    print("hashing training-data inputs (the pattern cache is 2.6 GB)...")
    data_hashes = {f: sha256(COD / f) for f in DATA_INPUTS}

    # 3. Replacement table for 5.3, to paste into the .md and the Google Doc.
    rows = ["| File | SHA-256 |", "|---|---|"] + [f"| {f} | {h} |" for f, h in code_hashes.items()]
    rows += ["", "Training-data inputs of the new models (hashed, not published):", "",
             "| File | SHA-256 |", "|---|---|"] + [f"| {f} | {h} |" for f, h in data_hashes.items()]
    (HERE / "HASH_TABLE_5.3.md").write_text("\n".join(rows) + "\n", encoding="utf-8")

    # 4. Stage files in the clone.
    dest = repo / "preregistration"
    dest.mkdir(exist_ok=True)
    shutil.copy2(PREREG, dest / PREREG.name)
    (dest / "SHA256SUMS").write_text(
        "".join(f"{h}  {f}\n" for f, h in {**code_hashes, **data_hashes}.items()), encoding="utf-8")
    (dest / "README.md").write_text((HERE / f"prereg_folder_README_{args.mode}.md").read_text(encoding="utf-8"),
                                    encoding="utf-8")
    if args.mode == "code":
        for f in code_files:
            target = repo / "code" / f
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(COD / f, target)

    readme = repo / "README.md"
    section = (HERE / f"README_section_{args.mode}.md").read_text(encoding="utf-8")
    body = readme.read_text(encoding="utf-8")
    body = re.sub(r"\n<!-- prereg:start -->.*?<!-- prereg:end -->\n", "\n", body, flags=re.S)
    body = re.sub(r"\n{3,}(?=<!-- prereg:start -->|## Citation)", "\n\n", body)  # no blank-line build-up on reruns
    body = body.replace("\n## Citation", f"\n<!-- prereg:start -->\n{section.strip()}\n<!-- prereg:end -->\n\n## Citation", 1)
    old_code_line = ("- The training and evaluation code is available on request (reachtokishan@gmail.com) "
                     "and will be released after review.")
    new_code_line = (("- The training and evaluation code will be released with the journal paper (see the "
                      "pre-registration below). Until then it is available on request (reachtokishan@gmail.com).")
                     if args.mode == "hashes" else
                     "- The training and evaluation code is in [`code/`](code/).")
    body = body.replace(old_code_line, new_code_line)
    readme.write_text(body, encoding="utf-8")

    # 5. Safety scan of everything new or changed in the clone.
    changed = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "-uall"],
                             capture_output=True, text=True, check=True).stdout.splitlines()
    for line in changed:
        rel = line[3:].strip()
        p = repo / rel
        if FORBIDDEN_PATH.search(rel):
            problems.append(f"forbidden path staged: {rel}")
        if p.is_file():
            if p.stat().st_size > MAX_BYTES:
                problems.append(f"file over {MAX_BYTES // 1_000_000} MB: {rel}")
            try:
                t = p.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            if SECRET.search(t):
                problems.append(f"possible secret in {rel}")
            if "/Users/" in t and args.mode == "code":
                problems.append(f"absolute local path in {rel}")

    print(f"\nstaged in {repo} (mode: {args.mode}):")
    for line in changed:
        print("  " + line)
    print(f"\n{len(code_hashes)} code files and {len(data_hashes)} data inputs in preregistration/SHA256SUMS")
    print(f"replacement 5.3 table: {HERE / 'HASH_TABLE_5.3.md'}")
    if problems:
        print("\nNOT READY FOR STAGE 1:")
        for p in problems:
            print("  - " + p)
        sys.exit(1 if args.strict else 0)
    print("\nREADY: review `git -C <repo> diff`, then follow STAGE1_CHECKLIST.md.")


if __name__ == "__main__":
    main()
