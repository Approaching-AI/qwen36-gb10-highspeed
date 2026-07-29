[English](README.md) | [简体中文](README.zh-CN.md)

# Qwen3.6-35B-A3B on NVIDIA GB10

> **正式版本认证中。** 当前公开参考候选已达到
> `PRIVATE_REFERENCE_VALIDATED`；签名镜像和 Test15 独立复现写入 `v1.0.0`
> 之前，`STABLE_RELEASE` 仍保持 `UNRELEASED`。

这是面向 NVIDIA GB10 与 DGX Spark 的 Qwen3.6-35B-A3B 全 BF16 高速推理
交付，采用定制 SGLang 运行时、Qwen3.6-35B-A3B-DFlash 推测解码和
FlashInfer attention。

## 参考性能

| Profile | 缓存语义 | TTFT | Prefill | Decode |
| --- | --- | ---: | ---: | ---: |
| `cache-on` | 冷缓存核心 workload | 24.82 s | 4,263 tok/s | **74.6 tok/s** |
| `cache-on-hit` | 已预热前缀补充 workload | 7.90 s | 8,295 tok/s | **73.8 tok/s** |
| `cache-off` | 无缓存冷请求 | 25.06 s | 4,226 tok/s | **74.1 tok/s** |

这些是公开参考候选在单台 GB10 上得到的三轮中位数，不是最终双机结论。请查看
[候选汇总](validation/private-reference/20260714T134918Z-eb706d230c41/report.md)了解汇总，
以及逐轮的 [cache-on 冷缓存证据](validation/private-reference/20260714T134918Z-eb706d230c41/cache-on/raw-results.json)、
[cache-on 已预热前缀证据](validation/private-reference/20260714T134918Z-eb706d230c41/cache-on/cache-hit-raw.json)
和 [cache-off 冷请求证据](validation/private-reference/20260714T134918Z-eb706d230c41/cache-off/raw-results.json)。
正式 README 的数值将对照 `releases/v1.0.0/release-lock.yaml` 核验。

## 快速开始

以下是未来正式 tag 的命令；`STABLE_RELEASE` 仍为 `UNRELEASED` 时不能运行。
在此之前，请 Star 或 Watch 此仓库，并查看构建与基准测试方法。

```bash
git clone https://github.com/Approaching-AI/qwen36-gb10-highspeed.git
cd qwen36-gb10-highspeed
export QWEN36_POWER_SUPPLY_ATTESTED=1
./reproduce.sh cache-on --verify
./reproduce.sh cache-off --verify
```

## 为什么做这个项目

在 GB10 上把模型跑起来，不等于复现经过优化的结果。本项目锁定运行时、模型
文件、profile 参数、workload、主机约束和原始证据，让另一台 GB10 能测试同一交付。

## 正式版本锁定什么

官方复现目标仅覆盖 Linux `ARM64` 上的 `NVIDIA GB10`，包括同规格的 DGX Spark。
其他 GPU、驱动、内核、固件或供电条件可以兼容运行，但不能取得严格复现结论。

模型权重不在镜像中，也不在 Git 仓库中。宿主机先按 release manifest 逐文件校验
已有的主模型和 DFlash 权重，只从固定 revision 下载缺失或校验失败的文件，然后以
只读目录挂载。将权重置于镜像外，能让运行时镜像独立
审计、升级和签名，也避免重复分发约 68 GiB 的权重。

锁定的运行必需模型文件合计 `72,874,798,157` bytes（约 67.87 GiB）：

- Qwen3.6-35B-A3B：71,926,788,304 bytes。
- Qwen3.6-35B-A3B-DFlash：948,009,853 bytes。

严格 preflight 要求模型根目录所在文件系统至少有 160,000,000,000 bytes 可用空间，
用于权重、断点续传临时文件、运行时镜像和结果。正式 `release-lock.yaml` 还会锁定
Git commit、模型 revision 及逐文件哈希、profile 与 workload、参考结果、不可变镜像
digest、Cosign identity、SBOM 和构建 provenance。当前公开候选尚未提供这份最终的
签名正式版本契约。

## 复现标准

### 前置条件

安装 Python 3.11+、Docker Engine、Docker Compose v2、NVIDIA Container Toolkit
（含 `nvidia-container-cli`）、`nvidia-smi` 和 Cosign。执行用户需要访问 Docker
daemon。严格测试前应停止其他 GPU workload，使用 NVIDIA 随附的 240W 电源适配器，
并满足正式版本锁定的驱动、CUDA compatibility、固件与内核约束。DGX Spark 采用统一
内存，preflight 按 `/proc/meminfo` 校验，不把 `nvidia-smi` 的
`Memory-Usage: Not Supported` 误判为故障；这是 [NVIDIA 官方文档列出的预期行为](https://docs.nvidia.com/dgx/dgx-spark/known-issues.html#nvidia-smi-reports-memory-usage-not-supported)。

严格环境报告还包含使用候选版本专属的随机盐计算的设备身份承诺，用来区分两次认证是否来自
不同的 Linux 机器身份；原始 `/etc/machine-id` 不会写入报告。正式双机认证同时要求
不同承诺和人工确认两台物理机器相互独立，因为普通软件报告本身不能替代硬件级远程证明。

### 来源与执行

默认 `--source auto` 先尝试 Hugging Face，失败后尝试 ModelScope；也可以明确指定来源：

```bash
./reproduce.sh cache-on --source auto --verify
./reproduce.sh cache-on --source huggingface --verify
./reproduce.sh cache-on --source modelscope --verify
```

首次执行会创建本地 Python 虚拟环境，校验并复用匹配的本地模型（仅下载缺失或无效
文件），验证镜像签名、按 digest 拉取镜像、启动服务并运行三轮 benchmark。完整流程
见[完整复现指南](docs/zh-CN/reproduction.md)，
主机检查与镜像验证失败见[故障排查](docs/zh-CN/troubleshooting.md)。

### Profile 差异

`cache-on` 为复用前缀的服务启用 Radix Cache，基线来自 R5ax；`cache-off` 为无缓存
冷请求关闭 Radix Cache，基线来自 R5ee。两者均采用 Qwen3.6-35B-A3B BF16、DFlash
推测解码、FlashInfer attention 和定制 Triton/SGLang 运行时。

| 项目 | `cache-on` | `cache-off` |
| --- | --- | --- |
| Radix Cache | 开启 | 关闭 |
| static memory fraction | 0.80 | 0.75 |
| Mamba scheduler | `extra_buffer` | `no_buffer` |
| DFlash block/window | 12 / 8192 | 12 / 8192 |
| target/draft attention | FlashInfer / FlashInfer | FlashInfer / FlashInfer |
| chunk/max prefill tokens | 32768 / 32768 | 32768 / 32768 |
| CUDA Graph batch sizes | 1、2、4 | 1、2、4 |

可审计的完整参数在 [`cache-on` profile](profiles/cache-on/profile.yaml) 和
[`cache-off` profile](profiles/cache-off/profile.yaml) 中；运行时源码与补丁哈希见
[container/source-manifest.txt](container/source-manifest.txt)。

### 结果与认证

两套 profile 的核心 workload 都采用 `cold-cache` 口径。TTFT、Prefill 和 Decode
分别取三轮中位数；每项轮间 CV 必须不高于 3%，三项相对签名参考值都必须在 ±5% 内。

一次运行只会得到以下状态之一：

- `REPRODUCED`：三项均在 ±5%，且稳定性有效。
- `PERFORMANCE_PASS_BASELINE_DIVERGENCE`：没有性能回退，但至少一项好于基线 5% 以上，
  需要审计环境或计时口径。
- `NOT_REPRODUCED`：至少一项低于验收门槛，或运行过程失败。
- `INVALID_RUN`：至少一项轮间 CV 超过 3%，不把噪声误判成性能失败。
- `COMPATIBILITY_RUN`：硬件或软件指纹不是严格目标环境。

正式版本还有两级实机认证：

- `REFERENCE_VALIDATED`：在原优化 GB10 上从干净环境验证。
- `REPRODUCED_ON_SECOND_GB10`：在第二台独立、同规格 GB10 上再次通过；只有达到此级别，
  才能声称同硬件可复现。

双机门禁由不同的盐化设备身份承诺、独立原始结果和发布者人工确认共同组成；不声称
这是 TPM 级物理设备证明。候选构建会明确标记为 `CANDIDATE`，不能冒充上述任一级别。
计算公式、缓存语义和统计口径见[基准测试方法](docs/zh-CN/benchmark-methodology.md)。

## 社区参与

- Star 或 Watch 本仓库，关注完成认证的 `v1.0.0`。
- 正式 tag 发布后，在 GB10 上复现两套 profile，并通过
  [复现 Issue 模板](.github/ISSUE_TEMPLATE/reproduction-zh-CN.yml)分享脱敏证据。
- 提交运行时修改前请阅读 [CONTRIBUTING.zh-CN.md](CONTRIBUTING.zh-CN.md)。

## 文档

- [完整复现指南](docs/zh-CN/reproduction.md)
- [基准测试方法](docs/zh-CN/benchmark-methodology.md)
- [从源码构建](docs/zh-CN/build-from-source.md)
- [候选构建与正式发布](docs/zh-CN/release-process.md)
- [私有参考机验证](docs/zh-CN/private-validation.md)
- [故障排查](docs/zh-CN/troubleshooting.md)
- [第三方许可清单](docs/zh-CN/licenses.md)
- [安全策略](SECURITY.zh-CN.md)

项目控制代码采用 [Apache License 2.0](LICENSE)。模型、基础镜像和第三方组件仍受各自
条款约束；下载或使用前请阅读[第三方许可清单](docs/zh-CN/licenses.md)。
