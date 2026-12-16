#!/usr/bin/env python3
"""Install a checksum-verified, project-local CUDA 12.4 build toolkit."""
import hashlib
import platform
from pathlib import Path
import tarfile
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = {
    "cuda_nvcc": (
        "12.4.131",
        "7ffba1ada0e4b8c17e451ac7a60d386aa2642ecd08d71202a0b100c98bd74681",
    ),
    "cuda_cudart": (
        "12.4.127",
        "0483bff9a36e7a44465db3cd42874f6f70f019297dcf803fbefcbf58d7448c8f",
    ),
    "cuda_cccl": (
        "12.4.127",
        "e1636f27a142d24e73dfd831c54bbf5575b498fd5900648d7372fae46f824fdf",
    ),
    "cuda_nvrtc": (
        "12.4.127",
        "b5e7a984fcf05d3123684d7926e595306d31fbf99f9b19e9a0d268a02fc75827",
    ),
}


def main():
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise SystemExit("Automatic setup supports Linux x86_64.")
    dest = ROOT / ".cuda"
    dest.mkdir(exist_ok=True)
    for name, (version, expected) in PACKAGES.items():
        marker = dest / f".{name}-{version}"
        if marker.exists():
            continue
        url = f"https://developer.download.nvidia.com/compute/cuda/redist/{name}/linux-x86_64/{name}-linux-x86_64-{version}-archive.tar.xz"
        print(f"Installing {name} {version}", flush=True)
        with tempfile.TemporaryDirectory() as temp:
            archive = Path(temp) / "package.tar.xz"
            urllib.request.urlretrieve(url, archive)
            if hashlib.sha256(archive.read_bytes()).hexdigest() != expected:
                raise RuntimeError("CUDA package checksum mismatch")
            with tarfile.open(archive) as tar:
                for member in tar.getmembers():
                    parts = Path(member.name).parts[1:]
                    if not parts:
                        continue
                    member.name = str(Path(*parts))
                    target = (dest / member.name).resolve()
                    if not target.is_relative_to(dest.resolve()):
                        raise RuntimeError("Unsafe archive path")
                    if member.issym() or member.islnk():
                        link = (target.parent / member.linkname).resolve()
                        if not link.is_relative_to(dest.resolve()):
                            raise RuntimeError("Unsafe archive link")
                    tar.extract(member, dest)
        marker.write_text(expected + "\n")
    print("Local CUDA toolkit ready.")


if __name__ == "__main__":
    main()
