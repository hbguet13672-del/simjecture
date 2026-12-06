# RL16 9B inference payload

The committed `manifest.json` binds every model, runtime and license file in the
full release's `local-advisor/` directory. The complete ZIP is available as
SHA-256 verified parts on the repository's `research-20261206-9b` GitHub Release.
It contains the actual weights and runtimes, alongside the research source and
examples. No model downloads are required after that ZIP is extracted.

`download.json` pins the published part manifest and complete archive identities.
`install.sh --with-9b` installs the main program and the optional advisor directly
from GitHub. `install.sh --without-9b` installs the main program alone, while
`install.sh --advisor-bundle PATH` imports an existing local payload. Online
installation stages downloads on the installation filesystem and checks peak disk
space before downloading parts (at least 21 GB free for this release).

Model: `Simjecture-Qwen3.5-9B-RL16-Q4_K_M.gguf`, 5,681,010,560 bytes.
SHA-256: `2cb8ef74d3354c2a40e56ab0421835ffcdf1ce023ff39b4fb2d4fec955da3d46`.
This is the existing merged RL16 inference checkpoint, with Q4_K_M quantization.
The upstream base is Qwen/Qwen3.5-9B at the revision recorded in the manifest.

The payload contains llama.cpp b12830 for Windows x64 and Linux x64 CPU,
Windows CUDA 13.5 redistributable libraries and Python 3.12.10 embeddable x64.
Original licenses, model conversion provenance and recorded validation are retained.
The main research agent and its original model selection remain available.
