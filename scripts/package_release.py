#!/usr/bin/env python3
"""Audit an explicit file allowlist and create a deterministic anonymous ZIP."""
import argparse
import getpass
import hashlib
import json
import re
import zipfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ("recon", "configs", "data", "scripts", "tests", "results")
FILES = (
    "README.md",
    "requirements.txt",
    "requirements.lock",
    "setup.sh",
    "demo.sh",
    ".gitignore",
)
TEXT_SUFFIXES = {
    ".py",
    ".cu",
    ".cpp",
    ".md",
    ".json",
    ".txt",
    ".lock",
    ".sh",
    ".gitignore",
}


def release_files():
    files = [ROOT / n for n in FILES] + [ROOT / "run.py"]
    allowed = {
        "recon": {".py", ".cu", ".cpp"},
        "configs": {".json"},
        "data": {".npz", ".json"},
        "scripts": {".py"},
        "tests": {".py"},
        "results": {".png", ".json", ".md"},
    }
    for folder in FOLDERS:
        files.extend(
            p
            for p in (ROOT / folder).rglob("*")
            if p.is_file()
            and p.suffix in allowed[folder]
            and "__pycache__" not in p.parts
            and ".cache" not in p.parts
            and not p.is_relative_to(ROOT / "data" / "grid_csm")
            and not p.is_relative_to(ROOT / "results" / "quick")
        )
    return sorted(files)


def audit(files):
    violations = []
    path_pattern = re.compile(r'/(?:home|Users|volatile\d*|lustre)/[^\s"\']+')
    email_pattern = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
    user = getpass.getuser()
    for p in files:
        name = p.relative_to(ROOT).as_posix()
        if p.is_symlink() or p.suffix in {".so", ".o", ".pt", ".log"}:
            violations.append(name + ": forbidden file type or symlink")
        if p.suffix in TEXT_SUFFIXES or p.name == ".gitignore":
            text = p.read_text()
            if path_pattern.search(text) or email_pattern.search(text):
                violations.append(name + ": identifying path or email")
            if len(user) > 4 and user in text:
                violations.append(name + ": local account identifier")
            if re.search(r"[\u4e00-\u9fff]", text):
                violations.append(name + ": non-English CJK text")
        if p.suffix == ".npz":
            with np.load(p, allow_pickle=False) as z:
                for key in z.files:
                    arr = z[key]
                    if (
                        arr.dtype.kind not in "bifu c".replace(" ", "")
                        or not np.isfinite(arr).all()
                    ):
                        violations.append(name + ": invalid or nonnumeric array " + key)
    if violations:
        raise SystemExit("\n".join(violations))
    return {
        "files": len(files),
        "bytes": sum(p.stat().st_size for p in files),
        "checks": [
            "allowlisted files only",
            "no compiled binaries or checkpoints",
            "no absolute personal paths or email addresses",
            "no current account identifier",
            "English source and documentation",
            "finite numeric arrays without pickle",
        ],
        "status": "passed",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    files = release_files()
    report = audit(files)
    if args.audit_only:
        print(json.dumps(report, indent=2))
        return
    target = ROOT / "dist"
    target.mkdir(exist_ok=True)
    archive = target / "anonymous-reconstruction-demo.zip"
    with zipfile.ZipFile(
        archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as z:
        for p in files:
            info = zipfile.ZipInfo(
                "reconstruction-demo/" + p.relative_to(ROOT).as_posix(),
                date_time=(2020, 1, 1, 0, 0, 0),
            )
            info.compress_type = (
                zipfile.ZIP_STORED
                if p.suffix in {".npz", ".png"}
                else zipfile.ZIP_DEFLATED
            )
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, p.read_bytes())
    if archive.stat().st_size >= 100_000_000:
        raise SystemExit("Archive exceeds the 100 MB submission limit")
    checksum = hashlib.sha256(archive.read_bytes()).hexdigest()
    (target / "SHA256SUMS").write_text(checksum + "  " + archive.name + "\n")
    (target / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"Created {archive.name}: {archive.stat().st_size/1024**2:.1f} MiB; audit passed."
    )


if __name__ == "__main__":
    main()
