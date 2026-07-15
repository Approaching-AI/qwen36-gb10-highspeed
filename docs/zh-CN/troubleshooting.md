[English](../en/troubleshooting.md) | [简体中文](troubleshooting.md)

# 故障排查

## 宿主机检查失败

先运行：

```bash
.venv/bin/qwen36-repro check-host --model-root /path/to/models
```

把示例路径换成后续复现实际使用的模型目录，否则磁盘检查会落在错误的文件系统。逐项处理输出中的架构、GPU、驱动、CUDA、固件、统一内存、温度/热降频、NVIDIA toolkit、供电声明、设备身份、活跃 GPU 进程或磁盘问题。`aarch64` 与 `arm64` 都可表示目标架构。DGX Spark 显示 `Memory-Usage: Not Supported` 是统一内存平台的预期行为；本项目读取 `/proc/meminfo`。只有在确认使用 NVIDIA 随附的 240W 适配器后，才设置 `QWEN36_POWER_SUPPLY_ATTESTED=1`。不要为了得到绿色状态而放宽 release lock；环境不同应保留 `COMPATIBILITY_RUN`。

## Hugging Face 下载超时

默认模式会先尝试 Hugging Face，再尝试 ModelScope：

```bash
./reproduce.sh cache-on --source auto --verify
```

在 Hugging Face 长期不可达的网络中直接使用：

```bash
./reproduce.sh cache-on --source modelscope --verify
```

已经校验成功的文件会复用，未完成文件保留为 `.part` 并在服务端支持 Range 时续传。不要手工改名或编辑分片。反复出现 checksum mismatch 时，删除对应 `.part`，检查透明代理或磁盘错误后重试；两个来源都不匹配时应停止并报告 release 与文件相对路径。

## 磁盘空间不足

运行必需权重为 72,874,798,157 bytes，严格 preflight 要求至少 160,000,000,000 bytes 可用空间。模型根目录和 `.part` 必须在同一文件系统，才能原子改名。可用 `--model-root` 指向容量足够的本地文件系统；避免网络文件系统和多个下载进程共享同一目录。

## Cosign 或镜像验证失败

确认安装了 Cosign，系统时钟正确，能访问 GHCR 和 Sigstore 服务。工具同时检查证书身份、OIDC issuer、镜像引用 digest 和 Docker 拉取后的 RepoDigest。不要改用浮动 tag，也不要使用 `--insecure-ignore-*` 绕过验证。若签名身份与 release tag 不一致，把它视为供应链错误。

## 服务未就绪

首次加载模型和编译 kernel 可能持续数分钟，健康检查最长等待 15 分钟。检查 GPU 是否被其他进程占用、模型文件是否全部通过校验、NVIDIA runtime 是否能把设备暴露给容器，以及 Docker daemon 是否有足够磁盘。不要把完整服务日志直接贴到公开 Issue；先在本地搜索错误并制作最小、脱敏摘录。

## `INVALID_RUN`

`INVALID_RUN` 表示至少一项核心指标三轮 CV 超过 3%，不是已确认的性能回退。常见原因包括热降频、供电不足、后台 GPU/CPU/IO workload、容器冷启动差异和网络存储。保持机器空闲、使用原装 240W 适配器并确保散热稳定后，重新执行全部三轮，不要只删除不理想的一轮。

## `NOT_REPRODUCED`

先确认不是兼容环境，然后比较结果目录中的 release lock、environment、三轮原始值和参考值。三项口径见[基准测试方法](benchmark-methodology.md)。如果环境与哈希都一致仍失败，请提交结构化复现 Issue，并附上人工检查过的 `environment.json`、`summary.json` 和 `report.md`。

## 缓存结果看起来异常

核心认证是 cold-cache。`cache-on` 的 cache-hit 文件只是补充数据，不参与 ±5% 判定；`cache-off` 必须带禁用 Radix Cache 的锁定参数。不要拿 cache-hit TTFT 与 cold-cache 参考值直接比较，也不要在运行中修改 profile。

公开附件必须遵守[安全策略](../../SECURITY.zh-CN.md)：禁止模型权重、secrets、完整 server logs、private network 信息和未脱敏绝对路径。
