[English](../en/release-process.md) | [简体中文](release-process.md)

# 候选构建与正式发布流程

本项目把“构建并跑 GPU 性能”和“创建正式 Git tag”拆成两个信任阶段。这样，正式 tag 在创建时已经包含 `releases/<version>/release-lock.yaml`、checksum 和全部公开证据；发布工作流不可能先构建镜像、再生成一个不属于该 tag 的锁文件。

## 1. 受保护环境

仓库管理员需要配置两个 GitHub Environment：

- `gb10-candidate`：只允许受信维护者批准，绑定 `[self-hosted, linux, ARM64, gb10]` runner；不接受 PR 代码。
- `gb10-release`：批准最终 GitHub Release；使用 GitHub-hosted runner，不接触模型目录或 GPU runner。

在首个正式版本完成前，`STABLE_RELEASE` 必须保持 `UNRELEASED`。不得提前写入 `v1.0.0`，否则首页的一键命令会指向不存在的锁。

## 私有参考机候选

正式候选工作流投入使用前，维护者可以按[私有参考机验证](private-validation.md)在原优化机器上验证两套 profile。这个阶段必须从私有仓库 `main` 的干净 checkout 开始，在本机用固定基础镜像执行无缓存构建，并将宿主机已有模型完整重算 SHA256。结果只能是 `PRIVATE_REFERENCE_VALIDATED` 或 `INVALID_RUN`，不能写成 `REFERENCE_VALIDATED`、`REPRODUCED` 或 `REPRODUCED_ON_SECOND_GB10`。

私有证据仅用于冻结第一台机器的参考性能和排查交付流程。它不包含候选 registry digest、Cosign 签名、SBOM、法律批准或第二台独立 GB10 证据。因此，完成私有参考机验证后，`STABLE_RELEASE` 仍须保持 `UNRELEASED`，不能创建正式 tag 或 GitHub Release。

## 2. 生成候选交付包

从将要构建的受保护分支 commit 手动运行 `.github/workflows/candidate.yml`，输入预期版本，例如 `v1.0.0`。该工作流会：

1. 在任何 GHCR 登录、构建或签名前完成廉价 GB10 preflight，并要求供电与独立物理机器两项人工声明。
2. 从固定基础镜像构建 ARM64 image，并只用 digest 继续执行。
3. 通过候选工作流的 GitHub OIDC 身份完成 Cosign 签名和构建来源证明。
4. 生成 SPDX SBOM，以 Grype 阻止 High/Critical 漏洞。
5. 对 runner 上已有的固定版本主模型和 DFlash 计算逐文件大小与 SHA256 清单，直接用这些文件验证推理，并在 benchmark 后再次计算和比对。lock 仍保留 Hugging Face 与 ModelScope 的固定 revision 作为缺失文件的下载位置，但候选验证不重复下载未变化的权重。
6. 在每个 profile 启动前重新捕获温度、可用统一内存、热降频、GPU 占用与工具链状态，再运行 `cache-on`、`cache-on-hit` 和 `cache-off`。
7. 写出第一台机器的可重算认证文件，并运行 `materialize_release.py --state candidate`。
8. 把 `.data/release/...` 和 `.data/candidate/<version>/...` 原样打入一个 `tar.gz`，再上传 candidate handoff artifact。使用 tar 是为了保留顶层隐藏目录 `.data`；GitHub artifact 外层 ZIP 的目录归一化不会改变 tar 内部布局。

候选 image 的 tag 只用于发现，认证始终绑定 registry digest。candidate handoff 不是正式 GitHub Release，也不能标记为 `REPRODUCED_ON_SECOND_GB10`。

## 3. 第二台 GB10 复现

在第二台独立、同规格 GB10 上，从候选 lock 记录的 `provenance.git_commit` 做干净 checkout。下载并展开 GitHub artifact 外层 ZIP 后，把其中唯一的 candidate `tar.gz` 放在仓库根目录并执行：

```bash
VERSION=v1.0.0
HANDOFF="qwen36-${VERSION}-<github-run-id>-candidate.tar.gz"
tar -xzf "$HANDOFF"
test -f ".data/candidate/$VERSION/release-lock.yaml"
mkdir -p "releases/$VERSION"
cp ".data/candidate/$VERSION/release-lock.yaml" \
  "releases/$VERSION/release-lock.yaml"
export QWEN36_POWER_SUPPLY_ATTESTED=1  # Confirm the second machine uses the NVIDIA-supplied 240W adapter
./reproduce.sh cache-on --release "$VERSION" --source auto --verify
./reproduce.sh cache-off --release "$VERSION" --source auto --verify
```

两次运行都必须得到 `REPRODUCED`。使用 candidate artifact 中的 `machine-1.json` 作为公开 schema，创建第二台机器的证据文件：给出不同的非敏感 `machine_id`，绑定同一 release、image digest、profile/Compose/workload SHA256，并引用两次运行的 `raw-results.json` 与 `environment.json`。第二台证据中的 `hardware_fingerprint_sha256` 应使用该机器环境报告里的实测值；两台机器可以有每台机器自己的硬件指纹，只要都满足同一组锁定约束，且至少一台与候选参考指纹一致。

如果第二台机器已有文件与 release manifest 完全匹配，`reproduce.sh` 会校验并直接复用，不下载模型权重。

同时复制环境报告中的 `device_identity_commitment_sha256`，并且只有在人工确认它是另一台独立物理 GB10 后，才设置 `independent_physical_machine_attested: true`。候选随机盐使承诺不能跨候选版本直接关联，原始 machine-id 不公开；不同承诺只能证明不同 Linux 机器身份，物理独立性仍是明确的人工信任门禁，不是 TPM 远程证明。不要复制第一台机器的原始结果或承诺；物化工具会拒绝相同设备身份、相同 raw-result hash 或缺少人工声明，并重算三项指标及完整 HostReport（`strict_ok`、空 `issues`、Linux/ARM64、精确 GB10 型号、driver、CUDA、固件、Docker 架构、统一内存、温度/热降频、供电声明、磁盘和由实测字段重算的硬件指纹）。

## 4. 物化正式目录

先由有权审查者完成 `reference/legal/dflash-review.yaml`；其格式和限制见[第三方许可清单](licenses.md)。审批必须针对 lock 中的两个 DFlash revision，且只允许上游下载，保持 `redistribution_allowed: false`。

在候选源码 commit 的后继提交中，将 candidate `request.yaml` 复制为 final request，仅做以下三类变更：

- `state: final`；
- `legal_review: reference/legal/dflash-review.yaml`；
- `certification_evidence` 同时列出第一台和第二台机器的证据文件。

保持候选 image digest、Cosign identity、`git_commit`、模型 revision、profile 和原始参考结果不变，然后执行：

```bash
python tools/materialize_release.py \
  --request .data/final-request.yaml \
  --repository-root . \
  --output-dir "releases/$VERSION"
```

工具会原子创建正式目录，把签名 bundle、SBOM、来源证明、漏洞报告、模型 manifest、参考 raw results、硬件记录、法律审批和两台机器证据复制到 `releases/<version>/evidence/`，并让 `checksums.txt` 中的每条路径都能从仓库根目录验证。随后补充 `releases/<version>/release-notes.md`，把 `STABLE_RELEASE` 改为该版本，运行完整测试、actionlint、公开树扫描和 checksum 校验，再提交这些文件。

## 5. 创建 tag 并发布

正式 tag 必须指向已经包含 final lock 的提交。只有在所有者明确授权后，才推送该提交并创建同名 tag。tag 触发 `.github/workflows/release.yml`；它会验证：

- final lock 与 tag、`STABLE_RELEASE` 一致；
- 构建源码 commit 是 tag 的祖先，二者之间只增加 release、公开认证、法律审批和稳定版指针；
- 所有 checksum、控制平面完整性、两台机器证据、Cosign 身份和 GitHub 构建来源证明有效；
- image 仍是 candidate 阶段签名的同一个 digest。

`release.yml` 不重新构建镜像、不下载模型、不运行 benchmark，也不在 tag 上重新物化 lock。全部门禁通过后，它只把已提交的 lock、checksum、release notes 和 `evidence/*` 附加到 GitHub Release。
