#!/usr/bin/env python3
"""Assemble, stage and check Amendment A (pre-registration §3, Stage 2: items a-g). Written 2026-11-16 (D-39).
Run from JAC/ with the scoring environment:

    .venv/bin/python docs/journal_extension/amendmentA/prepare_amendmentA.py collect   # bundle/ from the live files
    .venv/bin/python docs/journal_extension/amendmentA/prepare_amendmentA.py stage     # copy into stage1_repo, then check
    .venv/bin/python docs/journal_extension/amendmentA/prepare_amendmentA.py check     # --strict check only

Hashes only, as at Stage 1 (D-01): no measured pattern, label or checkpoint leaves this Mac; the code is
released with the paper. Nothing is committed or pushed here: Kishan publishes (GitHub web or GitHub
Desktop; release `prereg-amendmentA`, which Zenodo archives as a new version of the DOI).

Items:
 (a) unlabeled manifest hash, label-file hash (labels.csv), n           <- <build>/flow.json, files
 (b) twin levels and clusters                                          <- twin_levels.csv, labels/SHA256SUMS
 (c) every new checkpoint, failed and interrupted attempts included,
     with run-log hashes; the 15 frozen §5.1 checkpoints re-verified     <- journal_manifest_all.jsonl, pull logs
 (d) code hashes (registered, changed since Stage 1, new) and the mock-cohort analysis outputs
 (e) uv.lock (cohort environment) and package freezes of both environments
 (f) scoring device and precision                                      <- stage3_rehearsal/summary.json
 (g) realized n, stratum sizes, label audit, power simulation
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]          # JAC/
AMD = ROOT / "docs/journal_extension/amendmentA"
import os
# Overrides only for rehearsals on scratch copies (PREP_BUILD, PREP_EXPL, PREP_BUNDLE, PREP_AMD_POWER_DIR).
BUNDLE = Path(os.environ.get("PREP_BUNDLE", AMD / "bundle"))
BUILD = Path(os.environ.get("PREP_BUILD", ROOT / "real_data_external/cohort"))
EXPL = Path(os.environ.get("PREP_EXPL", ROOT / "real_data_external/exploratory"))
POWER_DIR = Path(os.environ.get("PREP_AMD_POWER_DIR", AMD))
MANIFEST_ALL = ROOT / "training/output/journal_manifest_all.jsonl"
PULL = ROOT / "training/output/journal_pull"
CKPT = ROOT / "training/output/checkpoints"
REHEARSAL = AMD / "stage3_rehearsal/summary.json"
MOCK_SUMS = AMD / "mock/outputs/SHA256SUMS"
PREREG = ROOT / "PREREGISTRATION_external_validation.md"
REPO = Path(os.environ.get("PREP_REPO", ROOT / "stage1_repo"))   # PREP_REPO: a scratch clone for rehearsals
STAGE1_SUMS = REPO / "preregistration/SHA256SUMS"
MODELS = ROOT / "training/prereg_models.csv"
CODE_GLOBS = ["cohort/*.py", "cohort/*.sh", "cohort/*.csv", "cohort/tests/*.py", "cohort/pyproject.toml",
              "training/*.py", "training/tests/*.py", "training/prereg_models.csv", "cloud/*.sh", "cloud/*.py",
              "preprocessing/**/*.py", "docs/journal_extension/stage1/*.py",
              "docs/journal_extension/amendmentA/*.py", "docs/journal_extension/amendmentA/mock/*.py",
              "docs/journal_extension/amendmentA/mock/*.sh", "docs/journal_extension/amendmentA/stage3_rehearsal/*.sh",
              "docs/journal_extension/stage3/*.sh", "docs/journal_extension/stage3/*.py"]
S12_MARKERS = {"Stage 3 date": "Stage 3 moved", "exploratory scoring variants": "score_exploratory.py",
               "Stage 1b start": "Stage 1b", "seed-4 pods": "two pods"}


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rel(p: Path) -> str:
    return str(p.relative_to(ROOT))


def code_files() -> list[Path]:
    seen = set()
    for g in CODE_GLOBS:
        for p in ROOT.glob(g):
            if p.is_file() and "__pycache__" not in p.parts and ".venv" not in p.parts:
                seen.add(p)
    return sorted(seen)


def stage1_hashes() -> dict[str, str]:
    out = {}
    for line in STAGE1_SUMS.read_text().splitlines():
        if line.strip():
            h, p = line.split(None, 1)
            out[p.strip()] = h
    return out


def collect(build: Path = BUILD, expl: Path = EXPL, manifest_all: Path = MANIFEST_ALL, bundle: Path = BUNDLE) -> None:
    if bundle.exists():
        shutil.rmtree(bundle)
    bundle.mkdir(parents=True)
    flow = json.loads((build / "flow.json").read_text())
    lab = build / "labels"
    twin = list(csv.DictReader(open(lab / "twin_levels.csv")))
    P = [r for r in twin if r["in_P"] == "True"]
    audit = list(csv.DictReader(open(lab / "label_audit_result.csv")))
    n_err = sum(r["label_correct"].strip() != "1" for r in audit)
    nP, nnone = flow["n_P"], sum(r["twin_level"] == "none" for r in P)
    power_file = POWER_DIR / f"power_sim_n{nP}_none{nnone}.json"
    expl_flow = json.loads((expl / "flow.json").read_text()) if (expl / "flow.json").exists() else {"n": 0}
    cohort = {"provisional": flow.get("provisional"), "written": flow["written"],
              "n_cohort": flow["n_cohort"], "n_P": nP, "n_clusters": flow["n_clusters"],
              "P_by_source": flow.get("P_by_source"), "P_cu_native": flow.get("P_cu_native"),
              "twin_levels_P": dict(Counter(r["twin_level"] for r in P)),
              "manifest_sha256": sha(build / "unlabeled/manifest.csv"), "manifest_flow_sha256": flow["manifest_sha256"],
              "labels_csv_sha256": sha(lab / "labels.csv"), "labels_flow_sha256": flow["labels_sha256"],
              "labels_SHA256SUMS_sha256": sha(lab / "SHA256SUMS"), "unlabeled_SHA256SUMS_sha256": sha(build / "unlabeled/SHA256SUMS"),
              "twin_levels_csv_sha256": sha(lab / "twin_levels.csv"), "exclusions_csv_sha256": sha(lab / "exclusions.csv"),
              "label_audit": {"n": len(audit), "errors": n_err, "result_csv_sha256": sha(lab / "label_audit_result.csv")},
              "power_file": power_file.name if power_file.exists() else None,
              "power": json.loads(power_file.read_text()) if power_file.exists() else None,
              "exploratory_set_n": expl_flow.get("n", 0)}
    (bundle / "cohort.json").write_text(json.dumps(cohort, indent=2))

    rows = [json.loads(l) for l in open(manifest_all)] if manifest_all.exists() else []
    with open(bundle / "checkpoints_new.tsv", "w") as f:
        f.write("tag\tattempt\tstatus\tpod\tfile\tsha256\n")
        for r in rows:
            for name, h in {**r.get("checkpoints", {}), **r.get("result_json", {})}.items():
                f.write(f"{r['tag']}\t{r['attempt']}\t{r['status']}\t{r.get('pod', '')}\t{name}\t{h}\n")
    logs = sorted(p for p in PULL.glob("*/logs/*.log"))
    (bundle / "run_logs.sha256").write_text("".join(f"{sha(p)}  {rel(p)}\n" for p in logs))
    frozen = {}
    for name, h in re.findall(r"\| ([A-Za-z0-9_]+\.pt) \| ([0-9a-f]{64}) \|", PREREG.read_text().split("### 5.2")[0]):
        p = CKPT / name
        frozen[name] = {"registered": h, "now": sha(p) if p.exists() else None}
    (bundle / "checkpoints_frozen_5.1.json").write_text(json.dumps(frozen, indent=2))
    (bundle / "manifest_all.sha256").write_text(f"{sha(manifest_all)}  {rel(manifest_all)}\n" if rows else "")

    s1 = stage1_hashes()
    with open(bundle / "code.sha256", "w") as f, open(bundle / "code_status.tsv", "w") as g:
        g.write("path\tstatus\n")
        for p in code_files():
            r = rel(p); h = sha(p)
            f.write(f"{h}  {r}\n")
            g.write(f"{r}\t{'registered, unchanged' if s1.get(r) == h else 'registered, changed since Stage 1 (§12)' if r in s1 else 'new after Stage 1'}\n")
        for r in sorted(set(s1) - {rel(p) for p in code_files()}):
            p = ROOT / r
            if p.exists():
                f.write(f"{sha(p)}  {r}\n")
                g.write(f"{r}\t{'registered, unchanged' if s1[r] == sha(p) else 'registered, changed since Stage 1 (§12)'}\n")
            else:
                g.write(f"{r}\tregistered, MISSING\n")
    if MOCK_SUMS.exists():
        shutil.copy(MOCK_SUMS, bundle / "mock_outputs_SHA256SUMS")

    py = {"scoring (.venv)": ROOT / ".venv/bin/python", "cohort (cohort/.venv)": ROOT / "cohort/.venv/bin/python"}
    for name, exe in py.items():
        out = subprocess.run(["uv", "pip", "freeze", "--python", str(exe)], capture_output=True, text=True, check=True).stdout
        ver = subprocess.run([str(exe), "-c", "import sys; print(sys.version.split()[0])"], capture_output=True, text=True).stdout.strip()
        (bundle / f"freeze_{name.split()[0]}.txt").write_text(f"# python {ver}\n{out}")
    if (ROOT / "cohort/uv.lock").exists():
        shutil.copy(ROOT / "cohort/uv.lock", bundle / "cohort_uv.lock")

    dev = json.loads(REHEARSAL.read_text()) if REHEARSAL.exists() else {}
    device = {"device": dev.get("device"), "precision": dev.get("precision"), "torch": dev.get("torch"),
              "python": dev.get("python"), "rehearsal_mps_repeat_bit_identical": dev.get("mps_repeat_bit_identical"),
              "rehearsal_mps_vs_cpu_all_top5_identical": dev.get("mps_vs_cpu_all_top5_identical"),
              "rehearsal_mps_vs_cpu_max_abs_softmax_diff": dev.get("mps_vs_cpu_max_abs_softmax_diff"),
              "machine": subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip(),
              "summary_sha256": sha(REHEARSAL) if REHEARSAL.exists() else None}
    (bundle / "device.json").write_text(json.dumps(device, indent=2))
    write_md(bundle, cohort, rows, frozen, device)
    files = sorted(p for p in bundle.iterdir() if p.name != "SHA256SUMS")
    (bundle / "SHA256SUMS").write_text("".join(f"{sha(p)}  {p.name}\n" for p in files))
    print(f"collected {len(files)} files into {bundle}")


def write_md(bundle: Path, c: dict, rows: list, frozen: dict, d: dict) -> None:
    ok = [r for r in rows if r["status"] == "ok"]
    other = [f"{r['tag']} attempt {r['attempt']}: {r['status']}" for r in rows if r["status"] != "ok"]
    status = Counter(l.split("\t")[1] for l in (bundle / "code_status.tsv").read_text().splitlines()[1:])
    pw = c.get("power") or {}
    pw_lines = [f"  - {r.get('seed_model')} Δ = {r.get('delta_pp')} pp: H1 {r.get('power_H1')}, H2-out {r.get('power_H2out_joint')}"
                for r in pw.get("results", [])]
    md = f"""# Amendment A (pre-registration §3, Stage 2)

Registered on <DATE> (tag `prereg-amendmentA`), before any model saw a measured pattern. Hashes only (D-01): the
cohort files, labels and checkpoints stay with the author and are released with the paper. Every hash is in
the files listed in `SHA256SUMS`.

**(a) Cohort manifest and labels.** Final build {c['written'][:10]} (provisional: {c['provisional']}).
Cohort {c['n_cohort']} patterns; unlabeled manifest SHA-256 `{c['manifest_sha256']}`; label file `labels.csv`
SHA-256 `{c['labels_csv_sha256']}`, hashed separately and not opened until the prediction hashes are tagged (§10).
Exploratory set (§12): {c['exploratory_set_n']} patterns{' (not scored)' if not c['exploratory_set_n'] else ''}.

**(b) Twin levels and clusters.** P = {c['n_P']} patterns in {c['n_clusters']} clusters; twin levels in P:
{', '.join(f'{k} {v}' for k, v in sorted(c['twin_levels_P'].items()))}. `twin_levels.csv` SHA-256 `{c['twin_levels_csv_sha256']}`.

**(c) New checkpoints.** {len(ok)} finished runs (`checkpoints_new.tsv`, every file with its SHA-256 and the pod it
trained on); other attempts: {', '.join(other) if other else 'none'}. Run logs: `run_logs.sha256`. The 15 frozen §5.1
checkpoints re-verified: {sum(v['registered'] == v['now'] for v in frozen.values())} of {len(frozen)} match.

**(d) Code.** `code.sha256` hashes every code file; `code_status.tsv` marks each one:
{', '.join(f'{k} {v}' for k, v in sorted(status.items()))}. Changes to registered files are in §12. Analysis outputs on
a simulated mock cohort with planted effects (0, +5, −5, +30 pp, and the seeds 0–2 / no-1D contingency):
`mock_outputs_SHA256SUMS`.

**(e) Environments.** `cohort_uv.lock` (cohort builder); `freeze_scoring.txt` and `freeze_cohort.txt`
(`uv pip freeze` of both environments). The scoring environment has no lock file; its freeze is the record.

**(f) Scoring device.** {d.get('device')}, {d.get('precision')}, one device for every model; torch {d.get('torch')},
Python {d.get('python')}, {d.get('machine')}. Rehearsal on simulated patterns: repeat run bit-identical
{d.get('rehearsal_mps_repeat_bit_identical')}; CPU gives the same top-5 for every model and pattern
{d.get('rehearsal_mps_vs_cpu_all_top5_identical')} (max softmax difference {d.get('rehearsal_mps_vs_cpu_max_abs_softmax_diff')}).

**(g) Size, strata, audit, power.** n(P) {c['n_P']} (by source {c['P_by_source']}; Cu-native {c['P_cu_native']});
n(none) {c['twin_levels_P'].get('none')}. Label audit: {c['label_audit']['errors']} errors in {c['label_audit']['n']}.
Power ({c['power_file']}):
{chr(10).join(pw_lines) if pw_lines else '  (power file missing)'}
"""
    (bundle / "AMENDMENT_A.md").write_text(md)


def check(strict: bool = True) -> int:
    problems = []
    b = BUNDLE
    if not (b / "SHA256SUMS").exists():
        print("no bundle; run collect"); return 1
    for line in (b / "SHA256SUMS").read_text().splitlines():
        h, n = line.split(None, 1)
        if sha(b / n.strip()) != h: problems.append(f"bundle file changed: {n}")
    c = json.loads((b / "cohort.json").read_text())
    if c["provisional"] is not False: problems.append("the cohort build is provisional")
    if c["manifest_sha256"] != c["manifest_flow_sha256"]: problems.append("manifest hash differs from flow.json")
    if c["labels_csv_sha256"] != c["labels_flow_sha256"]: problems.append("labels.csv hash differs from flow.json")
    if not c.get("power"): problems.append("power simulation missing")
    fr = json.loads((b / "checkpoints_frozen_5.1.json").read_text())
    if len(fr) != 15 or any(v["registered"] != v["now"] for v in fr.values()): problems.append("a frozen §5.1 checkpoint differs or is missing")
    tags = {r["tag"] for r in csv.DictReader(open(MODELS))}
    rows = [l.split("\t") for l in (b / "checkpoints_new.tsv").read_text().splitlines()[1:]]
    ok_tags = {r[0] for r in rows if r[2] == "ok"}
    if len(ok_tags) != 38: problems.append(f"{len(ok_tags)} finished new runs, expected 38")
    for t in tags:
        suf = ".pt" if t.endswith("_bestalt") else "_best.pt"
        hits = [h for h in CKPT.glob(f"*_{t}{suf}") if "_attempt" not in h.name]
        if len(hits) != 1: problems.append(f"tag {t}: {len(hits)} checkpoints in training/output/checkpoints")
    known = {r[4]: r[5] for r in rows}
    for name, h in known.items():
        p = CKPT / name if name.endswith(".pt") else ROOT / "training/output" / name
        if p.exists() and sha(p) != h: problems.append(f"{name} differs from the training manifest")
    dev = json.loads((b / "device.json").read_text())
    if not dev.get("device"): problems.append("scoring device not recorded (rehearsal summary missing)")
    if dev.get("rehearsal_mps_repeat_bit_identical") is False: problems.append("MPS repeat was not bit-identical")
    for line in (b / "code.sha256").read_text().splitlines():
        h, p = line.split(None, 1)
        if (ROOT / p).exists() and sha(ROOT / p) != h: problems.append(f"code changed after collect: {p}")
    if "registered, MISSING" in (b / "code_status.tsv").read_text(): problems.append("a registered code file is missing")
    text = PREREG.read_text()
    s12 = text.split("## 12.")[1].split("## 13.")[0] if "## 12." in text else ""
    for what, marker in S12_MARKERS.items():
        if marker not in s12: problems.append(f"§12 has no row for {what} (looked for '{marker}')")
    staged = REPO / "preregistration" / PREREG.name
    if staged.exists() and staged.read_text() != text: problems.append("stage1_repo's pre-registration differs from the canonical .md")
    if (REPO / "preregistration/amendmentA").exists():
        for p in b.iterdir():
            q = REPO / "preregistration/amendmentA" / p.name
            if not q.exists() or sha(q) != sha(p): problems.append(f"not staged: {p.name}")
    if "<DATE>" in (b / "AMENDMENT_A.md").read_text() and strict: problems.append("AMENDMENT_A.md still has <DATE>")
    for p in problems: print("  !!", p)
    print("READY" if not problems else f"NOT READY ({len(problems)} problem(s))")
    return 1 if problems else 0


def stage(date: str) -> int:
    md = BUNDLE / "AMENDMENT_A.md"
    md.write_text(md.read_text().replace("<DATE>", date))
    files = sorted(p for p in BUNDLE.iterdir() if p.name != "SHA256SUMS")
    (BUNDLE / "SHA256SUMS").write_text("".join(f"{sha(p)}  {p.name}\n" for p in files))
    dest = REPO / "preregistration/amendmentA"
    if dest.exists(): shutil.rmtree(dest)
    shutil.copytree(BUNDLE, dest)
    shutil.copy(PREREG, REPO / "preregistration" / PREREG.name)
    # Zenodo metadata for the new version (GitHub's upload page rejects hidden files: edit .zenodo.json
    # through the web editor or commit it with GitHub Desktop) and the README entries.
    z = json.loads((REPO / ".zenodo.json").read_text())
    z["title"] = ("Pre-registration, Amendment A: independent external validation of physics-informed augmentation "
                  "for powder X-ray diffraction space-group classification")
    z["description"] = (
        "<p>Amendment A (Stage 2) of the pre-registration first archived at doi:10.5281/zenodo.24208531 (Stage 1, "
        f"2026-11-13). Registered on {date}, before any model saw a measured pattern. It adds only the items §3 "
        "allows: the hashes of the unlabeled cohort manifest and the separately hashed label file, twin levels and "
        "clusters, the hashes of every new checkpoint with run logs, the code and mock-cohort analysis hashes, the "
        "environment lock and freezes, the scoring device, and the realized cohort size, label audit and power. "
        "The amended pre-registration (§12 deviations) is in <code>preregistration/</code>; the amendment is in "
        "<code>preregistration/amendmentA/</code>. Hashes only: data, labels, checkpoints and code are released with "
        "the journal paper. Sole author: Kishan Paschapur.</p><p>" + z["description"][z["description"].find("Licence scope"):]
        if "Licence scope" in z["description"] else z["description"])
    (REPO / ".zenodo.json").write_text(json.dumps(z, ensure_ascii=False))
    rd = REPO / "preregistration/README.md"
    line = ("- `amendmentA/`: Amendment A (Stage 2, tag `prereg-amendmentA`, " + date + "): `AMENDMENT_A.md` and the hashed "
            "items (a)-(g) listed in its `SHA256SUMS`. Changes to the registered text are logged in §12 of the pre-registration.\n")
    t = rd.read_text()
    if "amendmentA/" not in t:
        rd.write_text(t.rstrip("\n") + "\n" + line)
    rm = REPO / "README.md"
    t = rm.read_text()
    if "prereg-amendmentA" not in t:
        t = t.replace("archived on Zenodo: [10.5281/zenodo.24208531](https://doi.org/10.5281/zenodo.24208531).",
                      "archived on Zenodo: [10.5281/zenodo.24208531](https://doi.org/10.5281/zenodo.24208531). "
                      f"Amendment A (cohort, checkpoints, scoring device; {date}) is in `preregistration/amendmentA/` at tag `prereg-amendmentA`.")
        rm.write_text(t)
    print(f"staged into {dest}; .zenodo.json and READMEs updated; check:")
    return check()


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "collect":
        collect()
    elif cmd == "check":
        sys.exit(check())
    elif cmd == "stage":
        if len(sys.argv) < 3 or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", sys.argv[2]):
            sys.exit("usage: stage YYYY-MM-DD")
        sys.exit(stage(sys.argv[2]))
    else:
        print(__doc__); sys.exit(1)
