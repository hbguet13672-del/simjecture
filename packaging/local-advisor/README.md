# RL16 9B inference payload

The committed `manifest.json` binds every model, runtime and license file in the
full release's `local-advisor/` directory. Actual large files are GitHub Release
assets, at `research-20261206-9b` in this repository. They are also inside the local
full release ZIP. No model downloads are required after that ZIP is extracted.

Model: `Simjecture-Qwen3.5-9B-RL16-Q4_K_M.gguf`, 5,681,010,560 bytes.
SHA-256: `2cb8ef74d3354c2a40e56ab0421835ffcdf1ce023ff39b4fb2d4fec955da3d46`.
This is the existing merged RL16 inference checkpoint, with Q4_K_M quantization.
The upstream base is Qwen/Qwen3.5-9B at the revision recorded in the manifest.

The payload contains llama.cpp b12830 for Windows x64 and Linux x64 CPU,
Windows CUDA 13.5 redistributable libraries and Python 3.12.10 embeddable x64.
Original licenses, model conversion provenance and recorded validation are retained.
The main research agent and its original model selection remain available.
