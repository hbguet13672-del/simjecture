"""Assemble a portable, hash-verified RL16 advisor from existing inference assets."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tarfile
import zipfile
from pathlib import Path

MODEL = "Simjecture-Qwen3.5-9B-RL16-Q4_K_M"
MODEL_SHA256 = "2cb8ef74d3354c2a40e56ab0421835ffcdf1ce023ff39b4fb2d4fec955da3d46"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build(runtime, base_model, python_archive, linux_archive, cuda_license, output):
    if output.exists():
        raise ValueError("Choose a new local advisor directory")
    model = runtime / "models" / f"{MODEL}.gguf"
    if sha(model) != MODEL_SHA256:
        raise ValueError("Existing RL16 model differs from its recorded inference identity")
    output.mkdir(parents=True)

    def copy(source, name):
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)

    copy(model, f"models/{model.name}")
    for path in (runtime / "llama-bin").iterdir():
        if path.suffix == ".dll" or path.name in {"llama-server.exe", "LICENSE-LLVM-OpenMP"}:
            copy(path, "llama-bin/" + path.name)
    for path in (runtime / "cuda-runtime").glob("*.dll"):
        copy(path, "cuda-runtime/" + path.name)
    with zipfile.ZipFile(python_archive) as zipped:
        for info in zipped.infolist():
            target = output / "python" / info.filename
            if not target.resolve().is_relative_to(output / "python"):
                raise ValueError("Invalid Python archive member")
        zipped.extractall(output / "python")
    with tarfile.open(linux_archive) as tar:
        for member in tar.getmembers():
            name = Path(member.name).name
            if name != "llama-server" and ".so" not in name:
                continue
            if member.isfile() or member.issym():
                stream = tar.extractfile(member)
                if stream is None:
                    raise ValueError(f"Missing Linux runtime member: {member.name}")
                target = output / "linux" / name
                target.parent.mkdir(exist_ok=True)
                with stream, target.open("wb") as destination:
                    shutil.copyfileobj(stream, destination)
                target.chmod(0o755)
    if not (output / "linux/llama-server").is_file():
        raise ValueError("Linux archive has no inference server")
    copy(base_model / "LICENSE", "licenses/Qwen-Apache-2.0.txt")
    copy(base_model / "README.md", "provenance/Qwen-upstream-model-card.md")
    source = runtime / "source/llama.cpp-b12830"
    copy(source / "LICENSE", "licenses/llama.cpp-MIT.txt")
    for directory in (source / "licenses", source / "vendor"):
        for path in directory.rglob("*LICENSE*"):
            if path.is_file():
                copy(path, "licenses/llama.cpp/" + str(path.relative_to(source)))
    copy(cuda_license, "licenses/NVIDIA-CUDA-EULA.html")
    for name in ("provenance.json", "validation.json", "model-conversion-receipt.json"):
        copy(runtime / name, "provenance/" + name)
    (output / "NOTICE.txt").write_text(
        "Simjecture Qwen3.5-9B RL16 Q4_K_M inference bundle\n"
        "Base: Qwen/Qwen3.5-9B, Apache-2.0; merged RL16 adapter and Q4_K_M quantization.\n"
        "The model is a text scientific advisor. "
        "It supplies proposals for the main agent to review.\n"
        "llama.cpp b12830: MIT; LLVM OpenMP and embedded Python retain their supplied licenses.\n"
        "CUDA redistributable libraries: NVIDIA CUDA EULA in licenses/.\n"
        "Windows x64 GPU/CPU runtime and Linux x64 CPU runtime are included.\n",
        encoding="utf-8",
    )
    files = {str(path.relative_to(output)): {"bytes": path.stat().st_size, "sha256": sha(path)}
             for path in sorted(output.rglob("*")) if path.is_file()}
    manifest = {"schema_version": 1, "model": MODEL, "model_sha256": MODEL_SHA256,
                "base_model": "Qwen/Qwen3.5-9B",
                "base_revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
                "adapter_sha256": (
                    "cf2022a70d9eb668fbea4b16452882b34d3d140e9dc952fb5cae1f30571108e8"
                ),
                "llama_cpp_tag": "b12830", "python_version": "3.12.10",
                "platforms": ["Windows x64 CUDA 13.5 / CPU", "Linux x64 CPU"],
                "files": files}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"output": str(output), "files": len(files),
                      "bytes": sum(v["bytes"] for v in files.values()),
                      "model_sha256": MODEL_SHA256}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("runtime", "base-model", "python-archive", "linux-archive", "cuda-license",
                   "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    args = parser.parse_args()
    build(args.runtime.resolve(), args.base_model.resolve(), args.python_archive.resolve(),
          args.linux_archive.resolve(), args.cuda_license.resolve(), args.output.resolve())
