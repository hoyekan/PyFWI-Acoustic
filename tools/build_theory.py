"""Build the maintained theory PDFs with a pinned, workspace-local Tectonic.

Downloads only the official Windows compiler when it is not already cached.
LaTeX's package bundle is fetched by Tectonic on its first run. No system-wide
installation is performed. Run from the repository root with Python 3.8+.
"""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request
import zipfile


ROOT = Path(__file__).resolve().parents[1]
VERSION = "0.17.0"
SOURCES = [
    ROOT / "theory/Gradient_Norm_Based_Objective_Functional_for_Seismic_Inversion.tex",
    ROOT
    / "theory/Gradient_Norm_Objective_Functional_for_Acoustic_FWI_First_Order_Derivation.tex",
    ROOT / "theory/README___Acoustic_Kernel_File/main.tex",
    ROOT
    / "theory/README___Seismic_Wave_Propagation_and_Adjoint_Gradient_Computation/main.tex",
]


def compiler():
    installed = shutil.which("tectonic")
    if installed:
        return Path(installed)
    if sys.platform != "win32":
        raise RuntimeError("Install Tectonic on PATH, then rerun this script.")
    directory = ROOT / ".tools/tectonic"
    executable = directory / "tectonic.exe"
    if executable.exists():
        return executable
    directory.mkdir(parents=True, exist_ok=True)
    name = f"tectonic-{VERSION}-x86_64-pc-windows-msvc.zip"
    request = urllib.request.Request(
        f"https://api.github.com/repos/tectonic-typesetting/tectonic/releases/tags/tectonic%40{VERSION}",
        headers={"User-Agent": "PyFWI-Acoustic-theory-build"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        release = json.load(response)
    asset = next(item for item in release["assets"] if item["name"] == name)
    archive = directory / name
    with urllib.request.urlopen(asset["browser_download_url"], timeout=120) as response:
        with archive.open("wb") as output:
            shutil.copyfileobj(response, output)
    digest = asset.get("digest")
    if digest and digest.startswith("sha256:"):
        actual = hashlib.sha256(archive.read_bytes()).hexdigest()
        if actual != digest.split(":", 1)[1]:
            raise RuntimeError(
                "Compiler archive checksum does not match the official release."
            )
    with zipfile.ZipFile(archive) as bundle:
        member = next(
            item for item in bundle.namelist() if Path(item).name == "tectonic.exe"
        )
        executable.write_bytes(bundle.read(member))
    archive.unlink()
    return executable


def main():
    executable = compiler()
    environment = os.environ.copy()
    environment["TECTONIC_CACHE_DIR"] = str(ROOT / ".tools/tectonic-cache")
    for source in SOURCES:
        destination = ROOT / "build/theory" / source.parent.name
        destination.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [str(executable), "--keep-logs", "--outdir", str(destination), source.name],
            cwd=source.parent,
            env=environment,
            check=True,
        )
        pdf = destination / source.with_suffix(".pdf").name
        if not pdf.exists() or pdf.stat().st_size == 0:
            raise RuntimeError(f"Compiler produced no PDF for {source}.")
        shutil.copyfile(pdf, source.with_suffix(".pdf"))
        print(f"Built {source.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
