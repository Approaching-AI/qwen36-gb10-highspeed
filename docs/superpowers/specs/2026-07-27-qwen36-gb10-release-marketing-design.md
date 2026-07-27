# Qwen3.6-35B-A3B GB10 正式发布与 Marketing 一体化设计

## 1. 背景与目标

仓库 `Approaching-AI/qwen36-gb10-highspeed` 已交付 Qwen3.6-35B-A3B 在
NVIDIA GB10 上的 BF16 高速推理实现，包括 SGLang 定制运行时、DFlash
推测解码、FlashInfer attention、两套缓存 profile、双源模型下载和严格的
性能验收工具。当前公开仓库仍处于 `UNRELEASED` 状态，没有 Git tag、GitHub
Release、签名 GHCR 候选镜像或最终 `release-lock.yaml`。现有 Test15 以前的
测试结果与私有参考证据可以帮助核对环境和性能，但还没有绑定到一个正式候选
commit 与签名镜像 digest。

本次工作把“可信正式发布”和“更容易被发现”视为同一条交付链，而不是两个互不
相关的文档任务。最终目标是：

1. 发布经过两台独立 NVIDIA GB10 验证的 BF16 `v1.0.0`；
2. 让目标用户在 README 首屏 30 秒内看懂模型、硬件、性能、可信度和复现入口；
3. 让 GitHub、搜索引擎和社区转发准确索引完整模型名、硬件与推理技术；
4. 建立 `Star → Reproduce → Share` 的社区增长路径；
5. 保持所有公开性能声明可回溯到最终 release evidence。

## 2. 目标用户与转化目标

用户优先级如下：

1. 已拥有 DGX Spark 或其他 NVIDIA GB10 系统、正在寻找高性能
   Qwen3.6-35B-A3B 部署方案的人；
2. 关注本地 LLM、SGLang、推测解码与推理性能的开发者社区；
3. 正在评估是否采购 GB10 设备的团队或个人。

首要转化路径为：

1. 访客理解项目价值并 Star；
2. GB10 用户执行正式 release 的复现命令；
3. 用户通过结构化 Issue 分享复现结果；
4. 社区证据、技术文章与后续 release 持续带来搜索和转发流量。

## 3. 设计原则

### 3.1 完整模型命名

模型第一次出现时必须使用完整名称 `Qwen3.6-35B-A3B`。分享图、README
标题、GitHub description、Release 标题和技术文章标题不得只写
`Qwen3.6`。完整名称建立上下文后，正文才可以使用 `Qwen3.6 35B` 等简称。

主模型、草稿模型和精度应分别明确为：

- `Qwen3.6-35B-A3B`
- `Qwen3.6-35B-A3B-DFlash`
- BF16

### 3.2 证据优先

README 和分享图可以突出性能，但最终数值必须与正式 release lock 一致。旧
Test15 结果只用于交叉核验和环境定位，不能作为新候选镜像的正式复现证据。

### 3.3 一个正式 BF16 范围

`v1.0.0` 只覆盖当前经过验证的 BF16 运行时。PR #2
“remove `--moe-runner-backend triton_kernel` for NVFP4 compatibility”不并入该
release。该 PR 面向 compressed-tensors NVFP4，会修改当前已验证的
`cache-on` 启动参数；合并后必须重新定义模型、profile 和性能基线。NVFP4
应作为后续独立 profile 或 release 设计。

### 3.4 不提前宣称完成

在新候选镜像完成双机认证前：

- README 不显示“reproduced on two systems”；
- 分享图不显示双机认证徽标；
- 仓库保持清晰的 pre-release 状态；
- GitHub description 可以描述技术范围，但不宣称尚未完成的正式认证。

## 4. 总体架构

发布与 Marketing 共用一条事实链：

```text
本地 release-ready 源码
  ├─ BF16 运行时与发布阻断修复
  ├─ README / 双语文档
  ├─ Social Preview / GitHub metadata
  └─ release notes 与证据模板
          │
          ▼
优化机（高速线另一端，参考机）
  ├─ 从锁定 commit 构建候选镜像
  ├─ 生成 SBOM、provenance 与 Cosign 签名
  ├─ 锁定模型 manifests 和 workload
  └─ 运行 cache-on / cache-off 参考测试
          │
          ▼
Test15（第二台独立 GB10）
  ├─ 干净 checkout 同一 commit
  ├─ 使用同一签名镜像 digest
  ├─ 校验同一模型和 workload
  └─ 独立运行 cache-on / cache-off
          │
          ▼
最终 v1.0.0
  ├─ release-lock.yaml
  ├─ checksums.txt
  ├─ 双机 certification evidence
  ├─ release-notes.md
  ├─ Git tag / GitHub Release
  └─ README 与分享图的正式认证状态
```

参考机负责生成候选交付和正式参考基线。Test15 只消费该交付，不从参考机复制
本地镜像、脚本或原始结果。两台机器必须生成不同的设备身份承诺和独立原始结果。

## 5. README 信息架构

### 5.1 首屏

正式发布后的英文首屏使用以下信息层级：

1. 完整标题：`Qwen3.6-35B-A3B at 74+ tok/s on a single NVIDIA GB10`；
2. 一句副标题：说明 BF16、DFlash、定制 SGLang、签名交付和双机复现；
3. release、GB10/ARM64、SGLang、Apache-2.0 与双机认证徽标；
4. 三个关键数据：decode、prefill 与 ±5% 复现门槛；
5. 一条可复制的正式复现命令；
6. “Evidence, not screenshots”可信度说明。

标题中的 `74+ tok/s` 是最终目标表达。实现时必须从最终 release lock 复核数值；
如果正式参考值与当前私有候选中约 `74.6 tok/s` 的结果不一致，则同步修订标题与
性能卡片。

### 5.2 正文顺序

README 后续按以下顺序组织：

1. `Why this exists`：GB10 上通用推理栈的部署与复现摩擦；
2. `Performance`：`cache-on`、`cache-on-hit`、`cache-off` 的完整结果与测试口径；
3. `Quick start`：前置条件、磁盘需求、下载来源和一键命令；
4. `What is locked`：commit、镜像 digest、模型 revision、哈希和 workload；
5. `How reproduction is judged`：TTFT、prefill、decode、CV 与 ±5%；
6. `Trust and security`：Cosign、SBOM、provenance、checksums 与敏感信息边界；
7. `Community`：Star、复现、Issue、故障排查与贡献入口；
8. `Documentation`：完整双语文档导航。

中文 README 保持相同的信息顺序和事实，不做逐字机械翻译。

### 5.3 性能表达

首屏突出一个最容易理解的 decode 数字，同时给出 prefill 与验收门槛。完整表格必须
补充：

- profile；
- workload 与缓存语义；
- TTFT；
- prefill tokens/s；
- decode tokens/s；
- 三轮中位数；
- CV；
- certification level；
- release evidence 链接。

不做与 vLLM、llama.cpp 或 NVFP4 的不等价速度对比，除非后续建立相同模型、精度、
硬件、prompt、输出长度和统计口径的对照测试。

## 6. 可发现性与视觉资产

### 6.1 GitHub description

正式 description 为：

> Reproducible full-BF16 Qwen3.6-35B-A3B inference on NVIDIA GB10 / DGX
> Spark, powered by tuned SGLang and DFlash.

description 使用英文以服务全球 GitHub 搜索，并同时覆盖完整模型名、GB10、
DGX Spark、SGLang 与 DFlash。

### 6.2 GitHub topics

topics 扩展为：

- `qwen3-6`
- `qwen`
- `dgx-spark`
- `nvidia-gb10`
- `sglang`
- `speculative-decoding`
- `dflash`
- `local-llm`
- `llm-inference`
- `reproducible-benchmark`
- `arm64`
- `benchmark`

实现时先确认 GitHub 接受的 topic 格式，并去除无索引价值的重复项。

### 6.3 Social Preview

生成 1280×640 深色技术风格分享图，包含：

- `Approaching AI · High-Speed Engine`
- 完整模型名 `Qwen3.6-35B-A3B`
- `NVIDIA GB10`
- BF16 和最终 decode 性能；
- SGLang、DFlash、DGX Spark 与 one-command reproduction；
- 双机认证完成后才启用的认证文字。

视觉层级以完整模型名为第一标题，硬件为第二标题，性能数字为证明点。不得只写
`Qwen3.6`。

### 6.4 内容复用

正式 release 产生一套可复用信息包：

- GitHub Release：结果、证据、命令和限制；
- 技术文章：BF16、DFlash、SGLang 与 GB10 优化方法；
- 社区帖子：核心数字、复现邀请和证据链接；
- 复现 Issue：收集社区真实结果。

内容复用只改变篇幅和叙事，不改变性能事实。

## 7. 正式发布数据流

### 7.1 本地仓库阶段

本地修改形成一个 release-ready commit，包括：

- BF16 发布路径所需的源码和工作流修复；
- 重构后的英文与中文 README；
- Social Preview 源文件与最终 PNG；
- GitHub description 和 topics 的待应用值；
- release notes、证据目录与最终 request 模板；
- 文档与状态一致性测试。

PR #2 保持独立，不修改 `v1.0.0` 的 profile。

### 7.2 参考机候选阶段

优化机从 release-ready commit 运行受保护的 candidate workflow：

1. 校验 GB10、ARM64、驱动、CUDA、固件、内存、功耗和磁盘；
2. 构建 ARM64 候选镜像；
3. 生成并保存不可变镜像 digest；
4. 生成 SBOM、GitHub provenance 与 Cosign 签名；
5. 校验 Hugging Face / ModelScope 模型等价与逐文件哈希；
6. 运行 `cache-on`、`cache-on-hit` 和 `cache-off`；
7. 物化候选 lock 和第一台机器证据；
8. 生成只包含公开安全数据的 candidate handoff。

### 7.3 Test15 独立复现阶段

Test15：

1. 从 candidate lock 记录的 commit 做干净 checkout；
2. 展开 candidate handoff；
3. 按 digest 拉取并验证签名镜像；
4. 按锁定 revision 下载或复用经 SHA256 校验的模型；
5. 运行两套严格 profile；
6. 为每套 profile 生成独立 `environment.json`、`raw-results.json`、
   `summary.json` 和 `report.md`；
7. 生成与第一台机器不同的设备身份承诺；
8. 经人工确认后记录独立物理机器声明。

### 7.4 最终物化与发布阶段

把两台机器证据、法律审批、签名 bundle、SBOM、provenance、模型 manifests 和
参考结果交给 `materialize_release.py --state final`。工具生成
`releases/v1.0.0/`，随后：

1. 写入 `release-notes.md`；
2. 把 `STABLE_RELEASE` 更新为 `v1.0.0`；
3. 运行全部验证；
4. 向项目所有者展示最终 commit、镜像 digest、模型 revisions、双机性能和
   敏感信息扫描结果；
5. 得到最终发布确认后创建同名 tag；
6. release workflow 验证已提交的正式 release 并创建 GitHub Release；
7. 更新 GitHub description、topics 和 Social Preview。

## 8. 异常与安全处理

以下任一条件会阻止正式发布：

- 参考机或 Test15 的任一核心指标不满足 ±5%；
- 任一 profile 的轮间 CV 超过 3%；
- 两台机器使用的 commit、镜像 digest、模型哈希、profile 或 workload 不一致；
- 两台机器的设备身份承诺或原始结果哈希相同；
- 候选镜像缺少 Cosign 签名、SBOM 或 provenance；
- DFlash 法律审批未完成；
- public-tree 扫描发现凭据、内网地址、用户名、主机名或绝对路径；
- 最终 evidence checksum 不一致；
- README、分享图或 release notes 的性能数字与 release lock 不一致。

运行失败时保留经过脱敏的诊断证据，但不把失败结果改写为通过。性能明显高于基线时
使用既有 `PERFORMANCE_PASS_BASELINE_DIVERGENCE` 状态并审计环境，不直接扩大营销
结论。

## 9. 验证策略

### 9.1 本地自动验证

- 全量 `pytest`；
- README 与双语文档契约测试；
- 完整模型名称与状态文案检查；
- README 命令示例的 Shell 语法检查；
- `actionlint`；
- workflow `run` block 的 Shell 语法检查；
- `compileall`；
- `git diff --check`；
- public-tree 敏感信息扫描；
- Social Preview 尺寸检查。

### 9.2 候选与最终发布验证

- 模型双源文件名、大小和 SHA256 等价；
- 镜像 digest、Cosign identity、OIDC issuer 和 provenance；
- release checksums；
- 两台机器的 HostReport 严格约束；
- 两台机器原始结果重新计算；
- 两个 profile 的 ±5% 与 CV 判定；
- `verify_final_release.py`；
- README 与 final lock 的性能值人工复核。

### 9.3 人工视觉验证

- README 首屏在 GitHub 桌面宽度下无需展开即可理解；
- 完整模型名没有被截断或错误简称；
- Social Preview 在 GitHub 和社区卡片裁切下仍保留模型、硬件和性能；
- 中英文事实与链接一致；
- pre-release 和 final 两种状态不会混淆。

## 10. 不在本次范围内

- 新增 NVFP4 正式 profile；
- 建立 vLLM、llama.cpp 或 NVIDIA NIM 的同口径对照基准；
- 为非 GB10、非 Linux ARM64 平台提供正式性能承诺；
- 建立独立营销网站；
- 自动把社区 Issue 结果升级为官方基线；
- 改变现有 ±5%、三轮中位数和 3% CV 的核心验收规则。

## 11. 完成标准

本次工作完成时应同时满足：

1. `v1.0.0` 的签名镜像、正式 lock、checksums 与双机证据可验证；
2. 优化机和 Test15 两套 profile 都通过；
3. GitHub Release 已发布，`STABLE_RELEASE` 指向该版本；
4. README 首屏使用完整模型名并展示与 final lock 一致的性能；
5. GitHub description、topics 和 Social Preview 已更新；
6. 社区用户可以从正式 tag 一条命令开始复现；
7. 公开树不包含敏感信息；
8. 自动测试、工作流校验和人工视觉检查全部通过。
