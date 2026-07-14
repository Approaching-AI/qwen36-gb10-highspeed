# Qwen3.6-35B-A3B GB10 私有仓库与 Test15 验证设计

- 状态：书面设计已复核确认
- 日期：2026-07-14
- 目标仓库：`Approaching-AI/qwen36-gb10-highspeed`
- 仓库可见性：Private
- 验证设备：Test15（NVIDIA GB10、Linux ARM64）

## 1. 决策摘要

采用“标准复现仓库”方案：GitHub 仓库保存可审计的控制面、运行时构建材料、两套最优 profile、锁定 workload、测试和文档；模型权重保留在宿主机，不进入 Git、Git LFS、容器镜像或 GitHub Artifact。

本轮完成两个结果：

1. 创建一个名称、内容边界和默认分支均已标准化的私有 GitHub 仓库。
2. 在 Test15 从该仓库的干净 clone 中重新构建运行时，并完整执行 `cache-on` 与 `cache-off` 验证。

Test15 可以复用现有主模型与 DFlash 权重，但必须重新计算逐文件 SHA256。复用只减少约 70 GB 的重复下载，不允许复用旧优化项目的源码、宿主机覆盖目录或本地实验镜像。

本轮结果是私有首机候选验证，不是公开正式 release。`STABLE_RELEASE` 必须继续保持 `UNRELEASED`。

## 2. 目标与非目标

### 2.1 目标

- 其他维护者可以从 GitHub 获取完整工程，而不依赖 Test15 上的旧优化目录。
- ARM64 运行时可由仓库中的固定基础镜像、SGLang 源码版本、补丁、Triton kernels 和 MoE 配置重新构建。
- `cache-on` 和 `cache-off` 的实际服务状态、参数、缓存语义和性能数据可以自动检查。
- Test15 产生三个独立轮次的严格候选数据，替代只有单轮的历史证据。
- 输出经过脱敏，后续可以作为公开交付材料的基础。
- 下载器继续支持 Hugging Face 优先、ModelScope 失败回退和显式固定来源。

### 2.2 非目标

- 不在本轮公开仓库、创建正式 tag 或发布 GitHub Release。
- 不把本次复用的本地权重描述成 Hugging Face 与 ModelScope 的正式双源下载证明。
- 不把单台 Test15 的结果描述成“同硬件社区可复现”。
- 不在本轮把 Test15 注册成长期 GitHub Actions self-hosted runner。
- 不修改或清理 Test15 上原有的 `qwen36-gb10-bf16-optimization` 项目与历史结果。

## 3. GitHub 仓库设计

### 3.1 仓库元数据

- 所有者：`Approaching-AI`
- 名称：`qwen36-gb10-highspeed`
- 描述：`Reproducible high-speed Qwen3.6-35B-A3B inference on NVIDIA GB10`
- 可见性：Private
- 默认分支：`main`

### 3.2 初始历史

远端 `main` 使用当前经过审计的工作树创建一个干净根提交。现有本地开发历史继续保留在原本地仓库，但不推入新远端。这样完整保留交付文件，同时避免旧提交中的实验路径、临时证据或历史敏感内容随仓库一起发布。

推送前必须对将成为根提交的精确 Git tree 执行：

- 单元测试与文档契约测试；
- Python 编译检查；
- `git diff --check`；
- GitHub Actions 静态检查；
- 公共树敏感信息扫描；
- 大文件和模型权重扫描；
- 许可证与第三方来源清单检查。

### 3.3 仓库内容边界

仓库包含：

- `profiles/cache-on` 与 `profiles/cache-off`；
- 锁定 benchmark workload 和统一 runner；
- SGLang overlay、补丁、定制 Triton kernels 与 MoE 配置；
- ARM64 Dockerfile 和镜像内契约检查；
- 模型双源下载、断点续传和逐文件校验代码；
- 严格 GB10 preflight、结果判定和脱敏工具；
- CI、候选构建、正式发布门禁和使用文档。

仓库不包含：

- 主模型或 DFlash 权重；
- Docker image tar；
- `.data`、`.part`、虚拟环境或 Python cache；
- 未脱敏服务器日志、shell history、环境变量转储；
- 用户名、密码、内网地址、访问令牌或绝对宿主机路径。

README、clone 示例、OCI source label 和文档中的仓库目录名统一为 `qwen36-gb10-highspeed`。Python 包名和命令名可以继续使用稳定的 `qwen36_repro` / `qwen36-repro`，避免无收益的内部 API 改名。

## 4. 模型策略

### 4.1 标准社区路径

正式复现默认使用 `--source auto`：先访问锁定的 Hugging Face revision；遇到 DNS、TLS、超时、HTTP 408、429 或 5xx 时切换到锁定的 ModelScope revision。也支持 `--source huggingface` 和 `--source modelscope`。

所有运行必需文件都必须满足锁中的相对路径、大小和 SHA256。下载文件先写入 `.part`，校验通过后原子改名。模型始终由宿主机准备，并只读挂载为容器内的 `/models/main` 和 `/models/draft`。

### 4.2 Test15 复用路径

Test15 的私有验证允许通过 `--model-root` 指向已有模型根目录。验证器必须：

1. 拒绝缺失文件、符号链接逃逸和非常规文件；
2. 重新读取全部运行必需文件并计算 SHA256；
3. 记录相对路径、字节数、逐文件哈希与总 manifest 哈希；
4. 在镜像构建前和服务启动前保证 manifest 未变化；
5. 只读挂载模型目录。

这份 canonical manifest 证明本次运行使用的确切字节，不单独证明这些字节来自哪个公共平台。Hugging Face/ModelScope 正式双源证明仍保留为公开候选发布门禁。

## 5. Test15 验证入口与数据流

为私有首机验证提供一个明确入口：

```bash
export QWEN36_POWER_SUPPLY_ATTESTED=1
./validate-private.sh \
  --model-root "$MODEL_ROOT" \
  --profiles all
```

只有现场确认使用 NVIDIA 随附的 240W 电源适配器后才能设置供电声明。未声明时可以生成诊断报告，但不能取得严格验证结论。

该入口依次执行：

```text
clean GitHub clone
  -> repository self-check
  -> strict GB10 preflight
  -> existing-model full hash verification
  -> build fresh ARM64 runtime image
  -> verify image contract
  -> run cache-on
  -> stop and clean runtime
  -> run cache-off
  -> sanitize and verify evidence
  -> write private candidate report
```

### 5.1 干净 clone

- 在 Test15 新建独立验证目录并通过 SSH clone 私有仓库。
- 记录远端 URL、精确 commit 和工作树 clean 状态。
- 验证流程不得引用旧优化目录中的源码、Compose 文件、Python 模块或镜像 tag。
- 唯一允许复用的旧资产是用户明确授权的两个模型目录。

### 5.2 宿主机检查

严格 preflight 至少检查：

- Linux ARM64 与精确 GB10 设备名；
- 锁定的驱动、内核、CUDA compatibility 与固件；
- NVIDIA Container Toolkit 与 Docker ARM64 架构；
- 统一内存总量和可用量；
- 模型文件系统剩余空间；
- GPU 温度、热降频状态与其他活跃计算进程；
- 240W 原装电源人工声明；
- 盐化设备身份承诺，不公开原始 machine-id。

preflight 在任何大规模构建前执行一次，在每个 profile 启动前再刷新动态状态。严格门禁失败时停止性能认证，同时保留脱敏诊断结果。

### 5.3 新构建运行时

- 使用 Dockerfile 中固定 digest 的 ARM64 基础镜像；
- 使用固定 SGLang commit；
- 将 overlay、补丁、Triton kernels 和 MoE 配置烘焙进镜像；
- 不使用旧实验镜像 tag；
- 不把模型复制进 build context 或镜像层；
- 记录本次构建的 OCI image ID、源码 commit、Dockerfile/patch/source manifest 哈希；
- 运行镜像内 `postinstall` 和源码契约检查。

本地私有验证的 OCI image ID 用于绑定本次结果。正式公开 release 仍必须由受保护的 GitHub workflow 生成 GHCR registry digest、Cosign 签名、SBOM 和来源证明。

## 6. 两套 profile 的执行

### 6.1 `cache-on`

启动后必须检查：

- Radix Cache 开启；
- DFlash algorithm、block size 12、window 8192；
- target/draft attention 均为 FlashInfer；
- static memory fraction 为 0.80；
- chunk/max prefill 均为 32768；
- CUDA Graph batch sizes 为 1、2、4；
- Mamba scheduler 为 `extra_buffer`。

服务健康且状态匹配后，执行三个独立 cold-cache 轮次；每轮清缓存并完成固定预热。随后执行 cache-hit 补充 workload。cache-hit 数据单独报告，不混入 cold-cache 核心认证。

### 6.2 profile 间隔离

完成 `cache-on` 后必须：

- 停止并删除对应 Compose 容器；
- 确认 30000 端口已释放；
- 确认无遗留 GPU compute process；
- 刷新温度、可用内存和热降频状态；
- 使用不同的结果目录和 Compose project name。

### 6.3 `cache-off`

启动后必须检查：

- Radix Cache 已关闭，不能只依赖启动参数推断；
- static memory fraction 为 0.75；
- Mamba scheduler 为 `no_buffer`；
- 其余 DFlash、FlashInfer、prefill 和 CUDA Graph 约束与锁定 profile 一致。

通过服务状态检查后，同样执行三个独立 cold-cache 轮次。

## 7. 性能判定

每个 profile 对 TTFT、Prefill TPS 和 Decode TPS 分别计算三轮中位数与变异系数。任一核心指标 CV 超过 3% 时，本次数据标记为 `INVALID_RUN`，不能成为候选参考。

现有 R5ax/R5ee 证据只有单个测量轮次，并且 `cache-on` 历史结果包含缓存命中，不能直接作为新的 cold-cache 严格 reference。因此：

- 历史数据只在 workload 与缓存语义可比时做诊断性 ±5% 对照；
- 本次三个稳定轮次的中位数形成首个私有候选 reference；
- 不通过“拿结果与自身比较”的方式伪造 `REPRODUCED` 状态；
- 后续第二台独立 GB10 必须相对该候选 reference 在 TTFT、Prefill 和 Decode 三项均处于 ±5%，才能支持同硬件复现声明。

本轮私有验证成功需同时满足：

1. 仓库测试、编译、Actions lint 和敏感信息扫描通过；
2. 宿主机严格 preflight 通过；
3. 模型全量 manifest 生成并在运行期间保持一致；
4. 镜像从干净 clone 重新构建且契约检查通过；
5. 两个 profile 的实际服务状态与锁定参数一致；
6. 两套三轮核心 workload 均完整，无请求失败；
7. 每项核心指标 CV 不超过 3%；
8. 结果可离线重算，验证后无遗留容器或 GPU 进程；
9. 所有拟提交证据通过脱敏和大文件扫描。

满足这些条件后，报告使用“私有首机候选验证完成”措辞；不得写成正式公开 release 或双机复现完成。

## 8. 结果与隐私

本地运行目录保留完整排障材料，但进入 Git 的候选证据只包括：

- Git commit、profile/workload/Compose 哈希；
- OCI image ID 和构建输入哈希；
- 模型 manifest 哈希及必要的逐文件公开清单；
- 脱敏宿主机报告和盐化设备身份承诺；
- 三轮原始性能数值、汇总 JSON 与 Markdown 报告；
- cache-on 补充 cache-hit 结果。

以下内容不得提交：

- 密码、令牌、SSH material；
- 用户名、私有地址、绝对 home 路径；
- 原始 machine-id 或可直接追踪个人的设备标识；
- 模型文件、临时分片或镜像层；
- 未检查的完整服务日志和环境变量。

证据在提交前必须经过自动扫描和人工抽查。自动脱敏不是保密保证。

## 9. 错误处理与恢复

- clone、preflight、模型校验、镜像构建、服务状态或 benchmark 任一步失败都立即停止后续认证。
- 运行脚本使用 trap 确保容器停止，但不得删除旧优化项目、模型或其他用户资产。
- 模型校验失败时只报告具体相对文件；未经用户授权不自动覆盖现有权重。
- 性能 CV 超限时保存该次无效结果，待机器冷却和环境稳定后使用新的 run ID 重跑，不覆盖原始证据。
- 与历史可比指标偏差超过 5% 时先检查计时口径、缓存状态、构建输入和热状态，再决定是否重跑或修改候选。
- GitHub 仓库创建或首次推送失败时保留本地提交，不改动同组织其他仓库。

## 10. 后续公开门禁

私有首机验证完成后，正式公开仍需：

1. 对 Hugging Face 与 ModelScope 固定 revision 完成全部运行必需文件的双源证明；
2. 完成 DFlash 许可与再分发边界审查；
3. 通过受保护 GitHub workflow 构建、签名和扫描 GHCR 镜像；
4. 在第二台独立同规格 GB10 上完成 ±5% 复现；
5. 物化 final release lock、checksums、SBOM、provenance 和双机证据；
6. 经所有者明确授权后再改为公开、创建 tag 和 GitHub Release。

在这些门禁完成前，仓库可以用于私有协作和首机验证，但必须保持 `UNRELEASED`。
