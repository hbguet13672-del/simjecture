# 从课题组 GitHub 直接安装 Simjecture

安装来源：[hbguet13672-del/simjecture](https://github.com/hbguet13672-del/simjecture/tree/feat/research-workflow-versions)，分支 `feat/research-workflow-versions`。
安装器下载该分支的确定提交，自动准备 Python 3.12、uv、主程序及工作区依赖。
无需提前克隆仓库，也无需提前安装 Python、uv 或智能体 CLI。
已有 Git 时只下载程序需要的源码；没有 Git 时自动改为下载源码压缩包，下载量会更大。

**主程序和可选的 9B 科研顾问均可从本仓库在线安装。也可跳过 9B，或导入已有的本地完整包。**

发布示例目录只保留官方的 9 个示例目录，以及课题组的 1 个 X-pinch 案例。

## 1. 准备终端

支持 Linux，或 Windows 中的 WSL2。Windows 用户先在 PowerShell 中执行：

```powershell
wsl --install -d Ubuntu
```

按系统提示重启、创建 Ubuntu 用户，然后打开 **Ubuntu 终端**。后面的 Bash 命令
均在 Linux／Ubuntu 终端执行。使用普通用户安装，系统依赖安装时可能询问 sudo 密码。
需要联网访问 GitHub、Python 与依赖下载源；系统应提供 `curl` 或 `wget`。

## 2. 选择安装方式

### 方式 A：只安装主程序，推荐首次使用

复制整条命令：

```bash
curl -fsSL https://raw.githubusercontent.com/hbguet13672-del/simjecture/feat/research-workflow-versions/install.sh | bash -s -- --without-9b
```

默认安装到 `~/simjecture-research`，完成后启动网页工作区。浏览器打开
`http://localhost:8765`。终端会显示实际使用的地址与源码提交。

若只安装、稍后启动：

```bash
curl -fsSL https://raw.githubusercontent.com/hbguet13672-del/simjecture/feat/research-workflow-versions/install.sh | bash -s -- --without-9b --no-start
~/simjecture-research/start-workspace --port 8765
```

如果 8765 端口已被占用，将安装命令追加 `--port 8766`，然后访问
`http://localhost:8766`。

### 方式 B：主程序加本地 9B 模型

如果已有包含 9B 的完整 ZIP，可直接在安装主程序时选装模型：

```bash
curl -fsSL https://raw.githubusercontent.com/hbguet13672-del/simjecture/feat/research-workflow-versions/install.sh | bash -s -- --advisor-bundle /mnt/f/releases/simjecture-20261206/simjecture-0.8.0-research-20261206-9b.zip
```

将上面的 ZIP 路径换成你自己的文件位置。Windows 的 `D:\下载\完整包.zip` 在
WSL 中通常写作 `/mnt/d/下载/完整包.zip`，路径含空格时用双引号包住。
也可指定已解压的 `local-advisor` 目录。

模型导入会按源码清单校验权重及运行时，复制到安装目录。模型运行文件约 6.62 GB，
安装位置至少需要相应的额外空间。此步骤使用已提供的本地文件。

如果主程序已安装，之后再添加 9B：

```bash
~/simjecture-research/install-9b --bundle /你的路径/包含9B的完整包.zip
```

另开一个 Ubuntu／Linux 终端启动模型服务：

```bash
~/simjecture-research/start-9b
```

该入口使用附带的 Linux x64 CPU 运行时，默认上下文 16384 token。CPU 推理较慢，
运行时需要足够的内存。可以调整上下文，再启动：

```bash
SIMJECTURE_ADVISOR_CONTEXT=8192 ~/simjecture-research/start-9b
```

在工作区设置中选择 **增强版**，再启用 **本机 9B 科研顾问**。
主智能体继续负责科研执行并审查 9B 的建议。Windows NVIDIA GPU 模式可使用
完整包中的 `Start-Local-Advisor.cmd`，详见
[本地模型说明](docs/how-to/local-scientific-advisor.md)。

### 方式 C：主程序加在线下载的 9B 模型

在 Linux x64 或 WSL2 x64 中执行：

```bash
curl -fsSL https://raw.githubusercontent.com/hbguet13672-del/simjecture/feat/research-workflow-versions/install.sh | bash -s -- --with-9b
```

安装器从 [9B 发布页](https://github.com/hbguet13672-del/simjecture/releases/tag/research-20261206-9b)
下载分卷，核验分卷及完整 ZIP 的 SHA-256，再按清单校验模型与运行时。模型安装阶段
请在安装分区预留至少 **21 GB 可用空间**，用于分卷、重组 ZIP 和模型导入；临时文件
会在完成后清理，最终保留的模型及运行文件约 6.62 GB。下载暂存放在安装目录中。

主程序已安装时，也可以只添加在线模型：

```bash
~/simjecture-research/install-9b --download
```

安装完成后，另开 Ubuntu／Linux 终端启动模型服务：

```bash
~/simjecture-research/check-9b
~/simjecture-research/start-9b
```

保持该终端运行，在工作区设置中选择增强版并启用本机 9B 科研顾问。
Linux 入口使用 CPU 推理，默认上下文 16384 token；可按方式 B 调整。

## 3. 首次打开工作区

在“连接”中填写主模型的 API 地址与密钥，或选择本机已登录的智能体 CLI。
随后在会话中选择模型，发送研究问题。9B 是可选的科研顾问，主程序可以独立使用。

普通 Python 数值计算的依赖随工作区安装。FLASH 等外部科学求解器按对应部署说明
另行安装；工具的健康状态可在工作区查看。

## 4. 再次启动与更新

再次启动：

```bash
~/simjecture-research/start-workspace
```

更新时重新执行方式 A 的安装命令。新提交安装到独立程序目录，成功后切换启动器；
研究项目保存在 `~/simjecture-research/artifacts/projects/`，9B 文件保存在
`~/simjecture-research/local-advisor/`。

自定义安装位置：

```bash
curl -fsSL https://raw.githubusercontent.com/hbguet13672-del/simjecture/feat/research-workflow-versions/install.sh | bash -s -- --without-9b --install-dir "$HOME/我的科研工作区"
```

之后将本说明中 `~/simjecture-research` 换成所选目录。旧版安装在 `~/simjecture`
的用户可继续使用旧目录，也可将 `--install-dir "$HOME/simjecture"` 指向由安装器
管理的旧目录进行更新。已有的普通文件夹不能直接当作安装目录。

若隔离工具或系统图形库需要管理员安装，安装器会显示具体提示。
`--no-system-packages` 可跳过系统包安装，之后按健康检查结果补齐。
此流程不支持 macOS；附带的 9B 运行时适用于 x64 电脑。
