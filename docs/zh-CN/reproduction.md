[English](../en/reproduction.md) | [简体中文](reproduction.md)

# 完整复现指南

## 1. 选择可认证 release

严格复现应在正式 tag 的干净目录执行。仓库根目录的 `STABLE_RELEASE` 给出默认 release；对应的 `releases/<version>/release-lock.yaml` 必须存在，并锁定 Git commit、两个模型的备用下载源 revisions、本地验证过的逐文件哈希、镜像 digest、Cosign 身份、硬件指纹、workload 和参考结果。

如果 release 只有 `CANDIDATE` 状态，或者缺少本地 release lock，它还不能作为公开的一键复现版本。认证等级含义见[项目首页](../../README.zh-CN.md#验收结论)。

```bash
git clone https://github.com/Approaching-AI/qwen36-gb10-highspeed.git
cd qwen36-gb10-highspeed
git checkout "$(cat STABLE_RELEASE)"
```

## 2. 检查宿主机

目标环境是 Linux ARM64 与 NVIDIA GB10。安装 Python 3.11+、Docker Engine、Docker Compose v2、NVIDIA Container Toolkit、Cosign，并确认当前用户能运行 Docker、`nvidia-smi` 与 `nvidia-container-cli info`。严格检查包括架构、GPU、驱动、CUDA compatibility、固件、统一内存、温度、热降频、活跃 GPU 进程和磁盘空间。DGX Spark 的 `nvidia-smi` 不报告专用显存用量，因此内存门禁读取 `/proc/meminfo`。

DGX Spark 的供电适配器无法由软件可靠识别。先人工确认机器使用 NVIDIA 随附的 240W 适配器，再做显式声明：

```bash
export QWEN36_POWER_SUPPLY_ATTESTED=1
MODEL_ROOT=.data/models
python3 -m venv .venv
.venv/bin/pip install .
.venv/bin/qwen36-repro check-host --model-root "$MODEL_ROOT"
```

`--model-root` 让磁盘门禁检查模型和 `.part` 实际所在的文件系统；后续复现必须使用同一个值。返回非零表示环境不符合 release lock。标准 `--verify` 模式会在下载和启动前停止，并留下 `COMPATIBILITY_RUN` 报告。如果只是诊断兼容环境，可以省略 `--verify` 继续执行；该结果仍只能标记为 `COMPATIBILITY_RUN`。

报告中的 `device_identity_commitment_sha256` 是使用 release 锁内随机盐和本机 `/etc/machine-id` 计算的单向承诺。它不会公开原始机器 ID，并且不同候选版本不能直接关联；认证工具用它阻止把同一机器的两次运行伪装成双机结果。物理独立性仍由发布审批者人工确认。

严格测试前还应：

1. 确认使用 NVIDIA 随附的 240W 电源适配器。
2. 停止所有其他 GPU workload。
3. 保持机器散热稳定，避免热降频。
4. 在模型目录所在文件系统保留至少 160,000,000,000 bytes 可用空间。

## 3. 下载模型并执行

模型权重始终保存在宿主机。默认根目录为 `.data/models`，可用 `--model-root` 改为同一文件系统上的其他目录。目录不能由多个同时运行的下载进程共同写入。

```bash
./reproduce.sh cache-on --source auto --model-root "$MODEL_ROOT" --verify
./reproduce.sh cache-off --source auto --model-root "$MODEL_ROOT" --verify
```

来源模式：

- `--source auto`：按 Hugging Face、ModelScope 的顺序尝试每个锁定文件。
- `--source huggingface`：只访问锁定的 Hugging Face revision。
- `--source modelscope`：只访问锁定的 ModelScope revision，适合 Hugging Face 连接不稳定的网络。

已有文件只要大小与 SHA256 匹配 release manifest，就会在无网络访问的情况下直接复用。缺失或无效文件写入同目录的 `.part` 路径，支持 HTTP Range 时从已有偏移继续；只有大小和 SHA256 同时匹配后才会原子改名。任何与候选机验证 manifest 不一致的下载内容都会被拒绝。

执行器随后会：

1. 在下载前运行一次廉价 preflight；模型和镜像就绪后、服务启动前再捕获一次动态宿主机状态。
2. 用 release lock 中的 OIDC issuer 和 workflow identity 验证 Cosign 签名。
3. 按不可变 digest 拉取并复核容器镜像。
4. 将主模型和 DFlash 目录只读挂载到稳定的容器路径。
5. 启动所选 profile，等待健康检查完成。
6. 每轮清缓存、运行固定预热，再执行三轮核心 workload。
7. 对 `cache-on` 额外运行 `cache-hit` workload；补充成绩不参与核心认证。
8. 停止容器并写出已脱敏结果。

不要在下载或 benchmark 期间重启 Docker、更换供电、启动其他 GPU 作业或修改 workload 文件。任何锁定文件的哈希变化都会使运行停止。

## 4. 查看与复核结果

每次执行在 `runs` 下创建独立目录，其中包括：

```text
environment.json
release-lock.yaml
server.log
requests.jsonl
raw-results.json
summary.json
report.md
```

先查看 `report.md` 和 `summary.json`。核心状态解释见[基准测试方法](benchmark-methodology.md)。可在不重新启动服务的情况下，使用结果目录内复制的 release lock 重新计算判定：

```bash
./verify-result.sh runs/<run-id>
```

如果服务已由同一 release/profile 启动，可以单独重复核心 workload：

```bash
./benchmark.sh cache-on
./benchmark.sh cache-off
```

`benchmark.sh` 不负责启动服务或重新检查宿主机，因此其结果只适合诊断，不能单独证明端到端复现。

## 5. 分享证据

公开 Issue 只提交人工检查过的 `environment.json`、`summary.json` 和 `report.md`。本工具会清理常见用户名、内网地址、令牌和绝对路径，但自动脱敏不是保密保证。不要上传模型文件、`.part` 文件、完整服务日志、shell history 或环境变量转储。需要帮助时先看[故障排查](troubleshooting.md)和[安全策略](../../SECURITY.zh-CN.md)。
