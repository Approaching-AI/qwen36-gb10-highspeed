# Qwen3.6-35B-A3B GB10 公共可复现交付设计

- 状态：设计已批准
- 批准日期：2026-07-13
- 工作仓库名：`qwen36-gb10-repro`
- 目标平台：NVIDIA GB10、Linux ARM64

## 1. 背景

现有优化项目位于实验机器的非公开工作目录。当前最优方案依赖宿主机绝对路径、本地模型目录、本地定制镜像、完整 SGLang 源码挂载和单独的 MoE 配置。现有发布压缩包只包含小型脚本与结果，未包含可从公共来源重新取得并验证的全部运行依赖，因此不能直接通过 GitHub 克隆在另一台机器复现。

已确认的外部资产规模约为：

- 主模型 `Qwen/Qwen3.6-35B-A3B`：69 GB。
- DFlash 草稿模型 `z-lab/Qwen3.6-35B-A3B-DFlash`：0.9 GB。
- 当前定制运行时镜像：28.4 GB。
- 当前 SGLang 覆盖源码：63 MB。

当前基础镜像链含有可变的 `latest` 标签，定制运行时镜像只有本地 tag、没有公共 registry digest。这两点必须在正式发布前消除。

## 2. 目标

本项目面向公开社区交付两套 Qwen3.6-35B-A3B 最优推理 profile：

1. `cache-on`：生产默认方案，开启 Radix Cache。
2. `cache-off`：当前正式 512-token benchmark workload 的专用方案，关闭 Radix Cache。

社区用户在相同 GB10 硬件上克隆仓库后，应能通过一条命令完成环境检查、模型准备、镜像拉取、服务启动、基准测试和结果验收。严格复现要求 TTFT、Prefill、Decode 三项相对发布参考值均位于 ±5% 范围内。

## 3. 非目标

- 不在 GitHub、Git LFS、GHCR 镜像或 GitHub Release 中分发模型权重。
- 不承诺 AMD64、其他 NVIDIA GPU 或非 GB10 平台达到相同性能。
- 不承诺本地源码构建得到与官方镜像字节完全相同的 digest；本地构建必须独立通过功能和性能验收。
- 不把任意 workload 的最好成绩纳入承诺；只有锁定的正式 benchmark workload 受 ±5% 规则约束。
- 不在容器构建或容器启动过程中联网下载模型。

## 4. 总体架构

GitHub 仓库是控制面和唯一用户入口，GHCR 保存不可变运行时，Hugging Face 与 ModelScope 保存模型文件：

```text
GitHub tag
  └─ release-lock.yaml
       ├─ GHCR ARM64 image digest
       ├─ Hugging Face model revisions
       ├─ ModelScope model revisions
       ├─ required-file SHA256 manifests
       ├─ cache-on/cache-off profiles
       └─ benchmark workload and references
```

用户流程为：

```text
clone repository
  → preflight
  → download and verify host-side models
  → pull image by digest
  → mount models read-only
  → start selected profile
  → benchmark
  → verify ±5%
  → write auditable report
```

模型和镜像始终是两类独立资产。下载编排脚本在宿主机准备模型，容器只读取已校验的模型目录。

## 5. 仓库结构

```text
qwen36-gb10-repro/
├── README.md
├── LICENSE
├── NOTICE
├── SECURITY.md
├── reproduce.sh
├── benchmark.sh
├── verify-result.sh
├── releases/
│   └── v1.0.0/
│       ├── release-lock.yaml
│       ├── checksums.txt
│       └── release-notes.md
├── profiles/
│   ├── cache-on/
│   │   ├── profile.yaml
│   │   └── compose.yaml
│   └── cache-off/
│       ├── profile.yaml
│       └── compose.yaml
├── container/
│   ├── Dockerfile
│   ├── patches/
│   ├── moe-config/
│   └── verify-image.sh
├── scripts/
│   ├── check-host.sh
│   ├── download-models.sh
│   ├── pull-image.sh
│   └── start-server.sh
├── benchmark/
│   ├── workloads/
│   ├── runner/
│   └── verifier/
├── reference/
│   └── gb10/
│       ├── cache-on/
│       └── cache-off/
└── docs/
    ├── reproduction.md
    ├── benchmark-methodology.md
    ├── build-from-source.md
    ├── troubleshooting.md
    ├── licenses.md
    └── superpowers/specs/
```

`.data/models`、`.data/downloads` 和 `runs` 是本地生成目录，必须被 Git 忽略。

## 6. 不可变版本链

每个正式 GitHub tag 对应一个只读 `release-lock.yaml`。锁定文件至少包含：

- schema 版本和 release 版本。
- Git commit。
- 支持的平台与硬件指纹约束。
- 每个 profile 的镜像仓库、digest、SGLang commit、补丁清单和启动配置哈希。
- 每个模型在 Hugging Face 和 ModelScope 上各自的固定 revision。
- 全部运行必需模型文件的相对路径、大小和 SHA256。
- benchmark workload 的文件哈希、参数、计算公式、单位和参考值。
- 构建证明、SBOM、签名和参考结果的哈希。

禁止在复现路径使用 `latest`、可移动分支、未固定的模型 revision 或宿主机绝对路径。

主模型本地元数据已观察到 Hugging Face revision `995ad96eacd98c81ed38be0c5b274b04031597b0`。正式发布仍以 release manifest 中的全文件哈希为最终依据。

DFlash 的现有实验包未保留可直接证明的 Hugging Face revision。首个正式 release 必须先对实验机器上的 DFlash 目录生成完整文件清单，再定位与其逐文件一致的 Hugging Face 和 ModelScope revisions。无法证明双源文件一致时，发布流程必须停止。

## 7. 两套推理 profile

### 7.1 cache-on

- 基线标识：R5ax。
- 定制 SGLang：`0.5.12.post1` 基线。
- DFlash block size：12。
- DFlash window：8192。
- target attention backend：FlashInfer。
- draft attention backend：FlashInfer。
- Radix Cache：开启。
- static memory fraction：0.80。
- chunked prefill size：32768。
- max prefill tokens：32768。
- CUDA Graph batch sizes：1、2、4。
- Mamba scheduler strategy：`extra_buffer`。
- 当前实验镜像来源标识：`qwen36-r5ax-w2-fused-reduce-runtime:20260608T035732Z`。

### 7.2 cache-off

- 基线标识：R5ee。
- 定制 SGLang 与 DFlash 运行时。
- DFlash block size：12。
- DFlash window：8192。
- target attention backend：FlashInfer。
- draft attention backend：FlashInfer。
- Radix Cache：关闭，并在启动后主动验证。
- static memory fraction：0.75。
- CUDA Graph batch sizes：1、2、4。
- Mamba scheduler strategy：`no_buffer`。
- 其余启动参数从 R5ee 正式最佳运行证据逐项导入并写入只读 profile；缺少运行证据的参数不得由发布脚本猜测。

每个 profile 独立锁定镜像 digest。如果审计证明两套 profile 使用完全相同的运行时代码和依赖，则可共享一个 digest；否则发布两个 digest，不为减少镜像数量而强行合并。

## 8. 镜像设计

正式镜像只发布 `linux/arm64`，包含：

- 固定 digest 的 CUDA/SGLang 基础运行时。
- 固定 SGLang commit。
- 全部公开补丁和定制 Triton kernels。
- MoE tuning 配置。
- 镜像内自检程序。
- OCI labels：源码仓库、Git commit、SGLang commit、release 版本和许可证。

镜像不包含主模型、DFlash 权重、测试结果或访问凭据。运行时只允许挂载：

- 主模型目录，只读。
- DFlash 模型目录，只读。
- 结果目录，可写。
- GPU 和必要的系统设备。

当前 63 MB 的 SGLang 宿主机覆盖目录和单独 MoE 配置必须烘焙进镜像，不再通过 `PYTHONPATH` 或任何实验机器绝对路径挂载。

官方发布镜像必须提供 digest、SBOM、来源证明和签名。Dockerfile 与补丁作为透明构建路径公开；官方 ±5% 基线默认绑定预构建镜像 digest。

## 9. 模型双源下载

### 9.1 来源

主模型：

- Hugging Face：`Qwen/Qwen3.6-35B-A3B`。
- ModelScope：`Qwen/Qwen3.6-35B-A3B`。

DFlash：

- Hugging Face：`z-lab/Qwen3.6-35B-A3B-DFlash`。
- ModelScope：`z-lab/Qwen3.6-35B-A3B-DFlash`。

两个平台的 Git commit 可以不同。等价性由 required-file manifest 中的相对路径、大小和 SHA256 决定。

2026-07-13 的元数据核验结果表明：当前对应版本的主模型 26 个 safetensors 分片 SHA256 全部一致，DFlash 的 `model.safetensors` SHA256 一致。正式发布必须扩大到所有运行必需文件，不能只依赖这次发现。

### 9.2 选择策略

下载接口支持三种模式：

- `auto`：默认先使用 Hugging Face；发生 DNS、TLS、连接、读取超时、HTTP 408、429 或 5xx 时自动切换 ModelScope。
- `huggingface`：只使用 Hugging Face。
- `modelscope`：只使用 ModelScope，适合中国网络环境。

每个来源最多重试三次。认证错误、revision 不存在和文件清单不一致必须明确报告，不能静默使用浮动版本。

### 9.3 完整性与断点续传

- 文件先写入 `.part` 临时路径。
- 服务端支持 Range 时继续未完成分片；不支持时只重下当前分片。
- 已完成且 SHA256 正确的文件跨来源复用。
- 每个文件校验通过后原子重命名到最终目录。
- 校验失败时删除损坏分片并尝试备用源；两个来源均不匹配时停止。
- 下载完成后再次验证完整 required-file manifest，再允许启动容器。
- 报告记录每个文件的实际来源、revision、大小和哈希。

默认宿主机布局为：

```text
.data/models/
├── Qwen3.6-35B-A3B/
└── Qwen3.6-35B-A3B-DFlash/
```

用户可通过命令行参数修改模型根目录，但 profile 内只引用容器内稳定路径 `/models/main` 与 `/models/draft`。

## 10. 用户接口与数据流

标准入口为：

```bash
./reproduce.sh cache-on --verify
./reproduce.sh cache-off --verify
```

可指定模型来源：

```bash
./reproduce.sh cache-on --source modelscope --verify
```

`reproduce.sh` 依次执行：

1. 选择 release，默认使用仓库明确声明的稳定 release，而不是 registry 的 `latest`。
2. 验证锁定文件签名和 schema。
3. 运行宿主机 preflight。
4. 下载并校验模型。
5. 按 digest 拉取并验证 GHCR 镜像。
6. 启动 profile 并执行健康检查。
7. 完成 kernel、CUDA Graph 和服务预热。
8. 运行三轮正式 benchmark。
9. 生成报告并执行 ±5% 判定。

单独的 `benchmark.sh` 和 `verify-result.sh` 供重复测试与离线复核使用，但必须调用同一套内部 runner 和 verifier，不能产生第二套计算口径。

## 11. 宿主机检查

严格验证模式至少检查：

- 操作系统为 Linux，架构为 ARM64。
- GPU/SoC 型号为目标 GB10 平台。
- NVIDIA 驱动、CUDA compatibility、固件、内存和功耗模式满足 release 约束。
- Docker 及 NVIDIA 容器运行时可用。
- 按 manifest 计算模型、镜像、临时分片和结果所需磁盘空间。
- 没有其他活跃 GPU workload。
- 温度、降频和内存压力没有使测试失效。

环境存在兼容但非完全匹配的版本时，可以允许用户启动服务，但结果标记为 `COMPATIBILITY_RUN`，不能获得严格复现状态。`--verify` 默认采用严格模式。

## 12. Benchmark 与 ±5% 验收

### 12.1 锁定 workload

首个 release 必须从两套正式最佳结果中导入原始 benchmark workload，包括：

- Prompt 内容与 SHA256。
- 输入、输出 token 数。
- Batch、并发、请求数和请求顺序。
- Sampling 参数和随机种子。
- 预热次数、正式请求次数、超时和异常处理。
- 客户端与服务端版本。
- TTFT、Prefill、Decode 的原始字段和计算公式。

若历史结果缺少任何影响性能解释的参数，该结果不能直接作为公开参考，必须在相同最优 profile 上补跑并生成完整证据。

### 12.2 缓存语义

三项核心验收对两个 profile 使用同一个冷缓存 workload：

- 请求使用不同前缀，或在测量前清理缓存。
- `cache-on` 另运行缓存命中测试，只作为补充指标。
- `cache-off` 启动后验证 Radix Cache 确实关闭。

这避免核心成绩被偶然的 prefix cache 命中污染。

### 12.3 指标

- TTFT：客户端发出请求到收到第一个 token 的时间。
- Prefill：按锁定公式计算输入阶段吞吐。
- Decode：按锁定公式计算生成阶段吞吐。

每个 profile 运行三个独立轮次。每轮先完成固定预热，再采集正式请求；最终值取三个轮次的中位数。三个轮次中任一核心指标的变异系数超过 3% 时，测试标记为 `INVALID_RUN`，不判定性能失败。

严格复现公式为：

```text
abs(measured_median / reference - 1) <= 0.05
```

TTFT、Prefill、Decode 必须全部满足。某项优于参考值 5% 以上时标记为 `PERFORMANCE_PASS_BASELINE_DIVERGENCE`，说明性能达标但基线不等价，需要审计计时、驱动和功耗状态，不冒充严格复现。

## 13. 结果产物

每次执行生成独立目录：

```text
runs/run-id/
├── environment.json
├── release-lock.yaml
├── server.log
├── requests.jsonl
├── raw-results.json
├── summary.json
└── report.md
```

最终状态只有以下几类：

- `REPRODUCED`
- `NOT_REPRODUCED`
- `INVALID_RUN`
- `COMPATIBILITY_RUN`
- `PERFORMANCE_PASS_BASELINE_DIVERGENCE`

报告默认清除用户名、内部 IP、访问令牌、模型宿主机绝对路径和其他机器标识。原始服务日志在写入前经过同样的脱敏过滤。

## 14. 发布流水线

正式 release 顺序为：

1. 从干净 Git commit 创建候选版本。
2. 使用固定基础镜像 digest 构建 ARM64 镜像。
3. 运行镜像内自检、漏洞扫描和许可证检查。
4. 生成 SBOM、构建来源证明和签名。
5. 推送 GHCR 并取得不可变 digest。
6. 解析 HF/ModelScope revisions，验证 required-file manifest。
7. 在优化机器的干净目录执行 cache-on 和 cache-off 全流程。
8. 在第二台同型号 GB10 上从零复现。
9. 两套 profile 均通过后创建不可变 GitHub tag 与 Release。

发布状态分级：

- `CANDIDATE`：构建完成，但尚未完成正式性能验收。
- `REFERENCE_VALIDATED`：在优化机器上从干净环境通过。
- `REPRODUCED_ON_SECOND_GB10`：在第二台相同硬件上三项均通过 ±5%。

只有达到第三级，README 才能宣称“同硬件可复现”。没有第二台机器时可以公开候选版本，但必须明确显示当前状态。

## 15. CI 与安全边界

公开 PR 在 GitHub 托管 runner 上执行：

- Shell、Python、YAML 和 schema 检查。
- manifest 解析和完整性测试。
- Hugging Face/ModelScope source adapter 测试。
- 超时、限流、损坏分片、断点续传和 source fallback 测试。
- 小型假模型端到端测试。
- profile 参数、Dockerfile、许可证和敏感信息扫描。

GB10 自托管 runner 只接受：

- 受保护分支上的维护者提交。
- 维护者手动触发。
- 受保护的签名 release tag。

外部 fork PR、`pull_request_target` 中的不受信任代码和未经审核的 workflow 不能在 GB10 runner 上执行。runner 不保存长期 registry token；工作区和容器状态在正式测试前清理。公共 PR 默认不获得仓库写权限或发布 secret。

## 16. 版本与社区维护

- 已发布 tag、锁定文件、参考结果和镜像 digest 永不覆盖。
- 任何影响运行时、模型、profile 或 benchmark 口径的变化都创建新 release。
- 问题版本通过 release notes 标记，不删除历史证据；修复使用新的 patch release。
- 模型源漂移时哈希校验必须失败，不能自动接受新 revision。
- Issue 模板要求用户附上脱敏后的 `report.md`、`environment.json` 和 `summary.json`。
- 社区结果可进入兼容性表，但不会自动替换官方参考值。

## 17. 错误处理

| 失败 | 行为 |
|---|---|
| 硬件或架构不符 | 停止严格验证；可显式进入兼容运行 |
| 磁盘不足 | 下载前停止，并报告各资产所需空间 |
| Hugging Face 网络失败 | `auto` 模式重试后切换 ModelScope |
| ModelScope 网络失败 | 报告双源失败并保留可续传分片 |
| 文件哈希错误 | 删除损坏分片；尝试备用源；再次失败则停止 |
| revision 或文件清单漂移 | 停止，不允许使用新文件代替 |
| 镜像 digest 或签名错误 | 停止，不启动容器 |
| 服务健康检查失败 | 保存容器检查信息和日志后停止 |
| 核心指标波动系数大于 3% | 标记 `INVALID_RUN` |
| 任一核心指标超出 ±5% | 标记 `NOT_REPRODUCED` |
| 成绩优于参考值超过 5% | 标记基线偏离并要求审计 |

## 18. 测试策略

### 单元测试

- release lock schema 与拒绝浮动版本。
- source selection、重试分类和错误码。
- 文件 manifest、SHA256 和原子落盘。
- 性能统计、变异系数和状态判定。
- 日志脱敏。

### 集成测试

- 使用小型假仓库验证 HF 成功路径。
- 模拟 HF 失败、ModelScope 成功。
- 模拟跨来源断点续传。
- 模拟双源内容不同并确认拒绝。
- 使用假镜像验证只读模型挂载和结果输出。

### GB10 验收

- 从空模型缓存、空镜像缓存开始的安装测试。
- cache-on 行为验证和冷缓存核心 benchmark。
- cache-off 的 Radix Cache 关闭断言。
- 三轮方差门槛与三项 ±5% 判定。
- 第二台 GB10 的完整零起点复现。

## 19. 正式发布前置条件

首个正式 release 只有在以下条件全部满足后才可发布：

1. 从实验机器提取并证明 cache-on、cache-off 的完整启动参数与原始 benchmark workload。
2. 对实验机器现用主模型和 DFlash 生成全文件哈希，并映射到两个公共模型源的固定 revisions。
3. 保存两个固定模型 revisions 的许可证文件，并据此生成准确的 `NOTICE` 和第三方组件声明。
4. 将当前 SGLang 覆盖、Triton kernels 和 MoE 配置整理为可公开审计的源码与补丁。
5. 从固定基础镜像 digest 重建正式运行时并发布到公共 GHCR。
6. 清除 SSH 密码、用户名、内部 IP、token 和所有实验机器绝对路径。
7. 两套 profile 在优化机器干净环境通过。
8. 第二台相同 GB10 通过后，才授予跨机器可复现状态。

## 20. 验收标准

项目交付完成需同时满足：

- 新用户无需编辑路径或配置即可执行标准命令。
- HF 无法连接时，`auto` 模式可从 ModelScope 得到逐文件相同的模型。
- 模型不进入镜像，容器启动时不联网下载模型。
- 所有代码、镜像、模型、profile、workload 和参考结果都有不可变版本或哈希。
- 两套 profile 的实际启动状态与声明一致。
- TTFT、Prefill、Decode 的判定可由保存的原始结果离线重复计算。
- 同型号第二台 GB10 的三项指标均处于参考值 ±5%。
- 公共仓库不包含秘密、内网信息或不可公开资产。

## 21. 参考资料

- ModelScope 模型下载与 revision：<https://modelscope.cn/docs/models/download>
- ModelScope 主模型：<https://modelscope.cn/models/Qwen/Qwen3.6-35B-A3B>
- ModelScope DFlash 元数据：<https://modelscope.cn/api/v1/models/z-lab/Qwen3.6-35B-A3B-DFlash>
- Hugging Face 主模型：<https://huggingface.co/Qwen/Qwen3.6-35B-A3B>
- Hugging Face DFlash：<https://huggingface.co/z-lab/Qwen3.6-35B-A3B-DFlash>
- GitHub Container Registry：<https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry>
- GitHub 自托管 runner：<https://docs.github.com/en/actions/how-tos/manage-runners/self-hosted-runners/add-runners>
