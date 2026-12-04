#!/usr/bin/env python3
"""Make the pre-registration final for Stage 1 in one step, then run the strict check.

Two commands, run from the cod/ folder:

    .venv/bin/python docs/journal_extension/stage1/finalize_stage1.py table
        Rewrites section 5.3 from the current file hashes (idempotent). Safe to run
        before approval: it changes only 5.3, and the hashes of the code are not
        affected by text edits.

    .venv/bin/python docs/journal_extension/stage1/finalize_stage1.py final --date 2026-11-15
        On Stage 1 day, after Pranav approves in writing: rewrites 5.3, sets the
        Status line to the registration date, removes "(approval pending)" from the
        Authors line, then runs prepare_stage1.py --strict, which must end with READY.

Add --dry-run to either command to print the diff without touching the .md.

The script never commits, tags or pushes, and never touches the Google Doc. After it
runs, mirror the same changes into Doc tab t.0 (D-13); cod does this with the Docs
connector.
"""

from __future__ import annotations

import argparse
import datetime as dt
import difflib
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prepare_stage1 as ps  # noqa: E402  (same folder; its main() is guarded)

BASELINE = HERE / "HASH_TABLE_2026-11-10_draft.md"
HEADING = "### 5.3 Code and training-data inputs (SHA-256 at the Stage 1 commit)"


def section_53() -> str:
    """The full 5.3 section, built from the files as they are now."""
    baseline = ps.table_files(BASELINE.read_text(encoding="utf-8") + "\n### 5.4")
    if len(baseline) != 19:
        sys.exit(f"baseline table should list 19 files, found {len(baseline)}")
    code_files = sorted(set(baseline) | set(ps.EXTRA_CODE))
    missing = [f for f in code_files if not (ps.COD / f).exists()]
    if missing:
        sys.exit(f"files named for Stage 1 are missing: {missing}")
    code = {f: ps.sha256(ps.COD / f) for f in code_files}
    print("hashing training-data inputs (the pattern cache is 2.6 GB)...")
    data = {f: ps.sha256(ps.COD / f) for f in ps.DATA_INPUTS}

    changed = [f for f, h in baseline.items() if code[f] != h]
    added = [f for f in code_files if f not in baseline]
    note = ["Every file below is hashed as it stands at the Stage 1 commit, and "
            "`preregistration/SHA256SUMS` in that commit lists the same values. The code is "
            "released with the journal paper and can be checked against these hashes then."]
    if changed or added:
        parts = []
        if changed:
            parts.append(f"{_list(changed)} changed before Stage 1 for the new training runs of §5.2")
        if added:
            parts.append(f"{len(added)} files that the draft did not list were added: run-time files imported by "
                         "the training scripts or run on the cloud pods, and the cohort builder, downloader, Stage 3 "
                         "scoring and analysis scripts, power simulation and model role map, with their tests")
        note.append("Compared with the draft table of 2026-11-10: " + "; ".join(parts) + ".")

    lines = [HEADING, "", " ".join(note), "", "| File | SHA-256 |", "|---|---|"]
    lines += [f"| {f} | {h} |" for f, h in code.items()]
    lines += ["", "Training-data inputs of the new models (hashed, not published):", "",
              "| File | SHA-256 |", "|---|---|"]
    lines += [f"| {f} | {h} |" for f, h in data.items()]
    return "\n".join(lines) + "\n\n"


def _list(items: list[str]) -> str:
    names = [f"`{i}`" for i in items]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def replace_53(text: str, new: str) -> str:
    start = text.index("### 5.3")
    end = text.index("### 5.4")
    return text[:start] + new + text[end:]


def finalize_header(text: str, date: str) -> str:
    text, n = re.subn(r"^\*\*Status:\*\*.*$",
                      f"**Status:** Registered at Stage 1 on {date} (tag `prereg-stage1`). "
                      "Any later change is logged in §12.", text, count=1, flags=re.M)
    if n != 1:
        sys.exit("no **Status:** line found")
    if " (approval pending)" not in text:
        print("note: Authors line has no '(approval pending)'; left as is")
    return text.replace(" (approval pending)", "", 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("table", "final"))
    ap.add_argument("--date", help="registration date, YYYY-MM-DD (final only; default today)")
    ap.add_argument("--repo", type=Path, default=ps.COD / "stage1_repo")  # JAC/stage1_repo since Nov 13
    ap.add_argument("--dry-run", action="store_true", help="print the diff; change nothing")
    args = ap.parse_args()

    old = ps.PREREG.read_text(encoding="utf-8")
    new = replace_53(old, section_53())
    if args.command == "final":
        date = args.date or dt.date.today().isoformat()
        dt.date.fromisoformat(date)  # fails loudly on a bad date
        new = finalize_header(new, date)

    diff = "".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                        "PREREGISTRATION (now)", "PREREGISTRATION (after)", n=0))
    print(diff if diff else "no change to the .md")
    if args.dry_run:
        print("\n--dry-run: nothing written")
        return
    if diff:
        ps.PREREG.write_text(new, encoding="utf-8")
        print(f"\nwrote {ps.PREREG}")

    if args.command == "final":
        print("\nrunning prepare_stage1.py --strict ...\n")
        r = subprocess.run([sys.executable, str(HERE / "prepare_stage1.py"), "--repo", str(args.repo), "--strict"])
        print("\nNext: mirror the Status, Authors and 5.3 changes into Doc tab t.0, then STAGE1_CHECKLIST.md step D.")
        sys.exit(r.returncode)
    print("\nMirror the 5.3 change into Doc tab t.0 (D-13).")


if __name__ == "__main__":
    main()
