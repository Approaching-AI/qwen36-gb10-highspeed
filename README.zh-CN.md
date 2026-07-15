[English](README.md) | [简体中文](README.zh-CN.md)

# Qwen3.6-35B-A3B on NVIDIA GB10

本仓库把两套经过实机优化的 SGLang 推理配置做成可审计、可下载、可重复验收的公开交付：

- `cache-on`：开启 Radix Cache，面向有前缀复用的服务场景；基线来自 R5ax。
- `cache-off`：关闭 Radix Cache，面向无缓存的冷请求场景；基线来自 R5ee。

两套配置都使用 Qwen3.6-35B-A3B BF16、DFlash speculative decoding、FlashInfer attention 和定制 Triton/SGLang 运行时。正式性能数值不写死在 README，而由每个 release 的 `release-lock.yaml` 锁定，避免代码、镜像或基线更新后文档仍展示旧成绩。

## 交付边界

官方复现目标仅覆盖 Linux `ARM64` 上的 `NVIDIA GB10`（例如同规格 DGX Spark）。其他 GPU、驱动、内核、固件或供电条件可以尝试运行，但不能取得严格复现结论。

模型权重不在镜像中，也不在 Git 仓库中。主模型和 DFlash 权重由宿主机从固定 revision 下载，逐文件校验后以只读目录挂载。模型权重不在镜像中这一设计让运行时镜像可以独立审计、升级和签名，也避免重复分发约 68 GiB 的权重。

锁定的运行必需模型文件合计 `72,874,798,157` bytes（约 67.87 GiB）：

- Qwen3.6-35B-A3B：71,926,788,304 bytes。
- Qwen3.6-35B-A3B-DFlash：948,009,853 bytes。

严格 preflight 要求模型根目录所在文件系统至少有 160,000,000,000 bytes 可用空间，用于权重、断点续传临时文件、运行时镜像和结果。

## 快速开始

前置条件：Python 3.11+、Docker Engine、Docker Compose v2、NVIDIA Container Toolkit（含 `nvidia-container-cli`）、`nvidia-smi` 和 Cosign。执行用户需要访问 Docker daemon；严格测试前应停止其他 GPU workload，使用 NVIDIA 随附的 240W 电源适配器，并满足 release 锁定的驱动、CUDA compatibility、固件与内核约束。DGX Spark 是统一内存架构，preflight 按 `/proc/meminfo` 校验内存，不把 `nvidia-smi` 的 `Memory-Usage: Not Supported` 误判为故障；这是 [NVIDIA 官方文档列出的预期行为](https://docs.nvidia.com/dgx/dgx-spark/known-issues.html#nvidia-smi-reports-memory-usage-not-supported)。

严格环境报告还包含按候选版本随机盐计算的设备身份承诺，用来区分两次认证是否来自不同的 Linux 机器身份；原始 `/etc/machine-id` 不会写入报告。正式双机认证同时要求不同承诺和人工的独立物理机器声明，因为普通软件报告本身不能替代硬件级远程证明。

仓库在第一台参考机验证期间保持 private；公开后沿用下面的固定 HTTPS 地址。以下命令只适用于已经发布的正式 tag；如果 `STABLE_RELEASE` 内容为 `UNRELEASED`，说明双机认证或发布审批尚未完成，仓库不会把一个不存在的 `v1.0.0` 冒充为可用 release。

```bash
git clone https://github.com/Approaching-AI/qwen36-gb10-highspeed.git
cd qwen36-gb10-highspeed
export QWEN36_POWER_SUPPLY_ATTESTED=1
./reproduce.sh cache-on --verify
./reproduce.sh cache-off --verify
```

默认 `--source auto` 先尝试 Hugging Face，失败后尝试 ModelScope。也可以固定来源：

```bash
./reproduce.sh cache-on --source auto --verify
./reproduce.sh cache-on --source huggingface --verify
./reproduce.sh cache-on --source modelscope --verify
```

首次执行会创建本地 Python 虚拟环境、下载并校验模型、验证镜像签名、按 digest 拉取镜像、启动服务并运行三轮 benchmark。详情见[完整复现指南](docs/zh-CN/reproduction.md)。

## 配置差异

| 项目 | `cache-on` | `cache-off` |
| --- | --- | --- |
| Radix Cache | 开启 | 关闭 |
| static memory fraction | 0.80 | 0.75 |
| Mamba scheduler | `extra_buffer` | `no_buffer` |
| DFlash block/window | 12 / 8192 | 12 / 8192 |
| target/draft attention | FlashInfer / FlashInfer | FlashInfer / FlashInfer |
| chunk/max prefill tokens | 32768 / 32768 | 32768 / 32768 |
| CUDA Graph batch sizes | 1、2、4 | 1、2、4 |

可审计的完整参数在 [`cache-on` profile](profiles/cache-on/profile.yaml) 和 [`cache-off` profile](profiles/cache-off/profile.yaml) 中；运行时源码与补丁清单在 [container/source-manifest.txt](container/source-manifest.txt) 中。

## 验收结论

核心 workload 对两套配置都采用 `cold-cache` 口径。TTFT、Prefill 和 Decode 分别计算三轮中位数；每项轮间 CV 必须不高于 3%，三项相对签名参考值都必须在 ±5% 内。

一次运行只会得到以下状态之一：

- `REPRODUCED`：三项均在 ±5%，且稳定性有效。
- `PERFORMANCE_PASS_BASELINE_DIVERGENCE`：没有性能回退，但至少一项好于基线 5% 以上，需要审计环境或计时口径。
- `NOT_REPRODUCED`：至少一项低于验收门槛，或运行过程失败。
- `INVALID_RUN`：至少一项轮间 CV 超过 3%，不把噪声误判成性能失败。
- `COMPATIBILITY_RUN`：硬件或软件指纹不是严格目标环境。

正式 release 还有两级实机认证：

- `REFERENCE_VALIDATED`：在原优化 GB10 上从干净环境验证。
- `REPRODUCED_ON_SECOND_GB10`：在第二台独立、同规格 GB10 上再次通过。只有达到此级别，才能声称“同硬件可复现”。

这里的“双机”门禁由不同的盐化设备身份承诺、独立原始结果和发布者人工确认共同组成；不声称它是 TPM 级物理设备证明。

候选构建会明确标记为 `CANDIDATE`，不能冒充上述任一级别。计算公式、缓存语义和统计口径见[基准测试方法](docs/zh-CN/benchmark-methodology.md)。

## 文档

- [完整复现指南](docs/zh-CN/reproduction.md)
- [基准测试方法](docs/zh-CN/benchmark-methodology.md)
- [从源码构建](docs/zh-CN/build-from-source.md)
- [候选构建与正式发布](docs/zh-CN/release-process.md)
- [私有参考机验证](docs/zh-CN/private-validation.md)
- [故障排查](docs/zh-CN/troubleshooting.md)
- [第三方许可清单](docs/zh-CN/licenses.md)
- [安全策略](SECURITY.zh-CN.md)

项目控制代码采用 [Apache License 2.0](LICENSE)。模型、基础镜像和第三方组件仍受各自条款约束；下载或使用前请阅读[第三方许可清单](docs/zh-CN/licenses.md)。
