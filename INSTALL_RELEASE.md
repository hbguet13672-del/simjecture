# 2026-12-06 科研版本

这份发布包基于 Simjecture 0.8.0，包含当前科研工作流、探索图、官方示例以及课题组
X-pinch 示例。`BUILD_INFO.json` 标识源码提交，`SHA256SUMS` 用于核对文件。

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
