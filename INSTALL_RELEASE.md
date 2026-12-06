# 2026-12-06 科研版本

从本 GitHub 仓库直接安装及选择是否导入 9B，请优先使用
[直接安装说明](INSTALL.md)。下面说明已生成的本地发布包。

这份发布包基于 Simjecture 0.8.0，包含当前科研工作流、探索图、官方示例以及课题组
X-pinch 示例。`BUILD_INFO.json` 标识源码提交，`SHA256SUMS` 用于核对文件。

`research-20261206-9b` 完整包同时附带 Qwen3.5-9B RL16 Q4_K_M 的实际 GGUF
权重（5,681,010,560 字节）、Windows x64 llama.cpp/CUDA 运行库、便携 Python 和
Linux x64 CPU 运行时，位于 `local-advisor/`。

Windows 上运行 `Start-Local-Advisor.cmd`，然后在工作区设置中选择增强版并启用
本地 9B 科研顾问。`-Check` 验证模型文件；`-GpuLayers 0 -ContextSize 16384`
使用 CPU。Linux 上运行 `bash scripts/local_advisor/start.sh`。完整启动选项见
[本地科研顾问说明](docs/how-to/local-scientific-advisor.md)。

9B 权重及运行时发布在本仓库的
[9B 发布页](https://github.com/hbguet13672-del/simjecture/releases/tag/research-20261206-9b)。
下载该页的 `release_parts.py` 与 `.parts.json` 到同一新目录，然后运行：

```bash
python release_parts.py join simjecture-0.8.0-research-20261206-9b.parts.json --download
```

该命令下载并逐卷校验，还原与本地交付完全相同的 ZIP。若已下载所有 `.partNNN`，
可省略 `--download`。Git 源码分支保留启动工具和完整文件清单，模型权重存放在
Release 附件中。希望自动完成主程序和模型安装时，按 `INSTALL.md` 使用 `--with-9b`。

在 Linux 或 WSL2 中解压到一个新目录。需要 Python 3.11+，实验隔离默认使用
Bubblewrap。选择的模型后端需要单独登录或配置 API。

本地 release 压缩包附带 Python wheel、源码分发包和启动脚本：

```bash
sha256sum -c SHA256SUMS
bash setup.sh
bash launch.sh
```

从 GitHub 源码目录安装时：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install '.[workspace]'
.venv/bin/simjecture web --runs-root artifacts
```

Windows 上先在 WSL 中完成环境安装，然后可运行 `Start-Free-Exploration.cmd`。
PowerShell 脚本的 `-Check` 检查本目录源码，`-Distro` 指定 WSL 发行版，`-Port`
调整端口。依赖安装需要联网；科学求解器按各自部署文档安装。

新研究的探索图默认由智能体判断，用户也可选择宏观探索树或简要探索图。已有研究
保留自己的启动合同、证据和时间限制。

官方示例见 [demos/README.md](demos/README.md)，课题组案例见
[X-pinch 示例](demos/xpinch_radial_protons/README.md)。完整 X-pinch 实验归档另行保留，
这里的省略清单明确了样例与完整重放所需数据的边界。
