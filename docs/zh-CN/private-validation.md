[English](../en/private-validation.md) | [简体中文](private-validation.md)

# 私有参考机验证

本流程用于在公开发布前，从私有仓库的干净 `main` checkout 验证原优化 GB10 上的 `cache-on` 与 `cache-off` 配置。通过后状态为 `PRIVATE_REFERENCE_VALIDATED`。它只建立第一台参考机的候选基线，不等于公开正式版本，也不证明其他人已经能在同硬件上复现。

在 DFlash 法律审核、本地模型逐文件清单校验、镜像签名与供应链材料，以及第二台独立 GB10 验证全部完成前，`STABLE_RELEASE` 必须保持 `UNRELEASED`。

## 1. 安全边界

私有验证必须满足以下条件：

1. 从 `Approaching-AI/qwen36-gb10-highspeed` 的 `main` 分支运行，工作树没有未提交文件，`origin` 必须是该仓库的 SSH 或 HTTPS 地址。
2. 只复用宿主机已有的主模型和 DFlash 模型目录；不复用旧项目源码、旧虚拟环境或旧容器镜像。
3. 构建固定基础镜像时使用 `--pull --no-cache`，并记录本机 image ID。私有 image ID 不是可公开拉取的 registry digest。
4. 主模型与 DFlash 的每个文件都在镜像构建前后重算 SHA256；任何变化都会中止验证。
5. `cache-on` 先运行三轮 cold-cache 核心 workload，再运行三轮 cache-hit 补充 workload；`cache-off` 运行三轮 cold-cache 核心 workload。两套 profile 的每项 CV 都必须不高于 3%。
6. 运行前人工确认使用 NVIDIA 随附的 240W 电源适配器，再设置供电声明。不要为了通过门禁而虚假设置。

模型不会进入 Git、artifact 或镜像。公开正式候选会在推理前为已有的固定版本模型目录重新计算完整 manifest，并在 benchmark 后再次计算和比对。Hugging Face 与 ModelScope 的固定 revision 仍作为用户缺失文件的备用下载位置，但不会为了验证推理引擎而重复下载未变化的权重。

## 2. 运行两套配置

在私有仓库根目录创建干净环境，指定宿主机模型根目录。该目录下必须包含 `Qwen3.6-35B-A3B` 和 `Qwen3.6-35B-A3B-DFlash` 两个子目录：

```bash
git clone git@github.com:Approaching-AI/qwen36-gb10-highspeed.git
cd qwen36-gb10-highspeed
test "$(git branch --show-current)" = main
test -z "$(git status --porcelain)"

export QWEN36_POWER_SUPPLY_ATTESTED=1  # Set only after manually confirming the supplied 240W adapter
./validate-private.sh \
  --model-root /path/to/models \
  --profiles all
```

`validate-private.sh` 会依次执行仓库身份检查、模型 manifest、固定环境 preflight、全新本地镜像构建、服务状态核验和 benchmark。无论成功或失败，它都会清理本次启动的容器。默认结果写入未跟踪的 `private-runs/`；也可使用 `--runs-root` 指向其他本地目录。

不要在命令、日志或文档中填写 SSH 密码、令牌、用户名、内网地址或真实机器标识。验证期间不要运行其他 GPU workload，也不要修改模型文件。

## 3. 核验候选结果

成功目录至少包含 `candidate.json`、两份模型 manifest，以及两套 profile 的环境、服务状态、原始三轮数据和汇总。`candidate.json` 中两套 profile 都必须是 `PRIVATE_REFERENCE_VALIDATED`；稳定性失败则是 `INVALID_RUN`，不能作为参考值提交。

本阶段没有既有正式签名基线，因此不会让新结果与自身比较后伪造 `REPRODUCED`。第一台机器的三轮中位数将作为待审计的私有参考候选；真正的公开复现判定要在正式 release lock 和第二台机器上完成。

## 4. 生成可提交的脱敏证据

不要直接复制整个运行目录。仅使用 allowlist 物化器创建新目录；输出目录必须尚不存在：

```bash
CANDIDATE_DIR="$(readlink private-runs/LATEST)"
CANDIDATE_ID="$(basename "$CANDIDATE_DIR")"
python tools/materialize_private_validation.py \
  --run "$CANDIDATE_DIR" \
  --output "validation/private-reference/$CANDIDATE_ID"
python tools/scan_public_tree.py --root validation/private-reference
```

物化器会重新计算三轮统计、验证两套运行来自同一设备身份承诺、校验模型 manifest 绑定关系，仅复制允许的 JSON/YAML，并再次脱敏和扫描。输出不允许包含模型权重、镜像层、完整服务日志、私有路径、内网地址、用户名、凭据或原始机器 ID。提交前仍需人工阅读每个文件。

## 5. 从私有候选走向公开版本

私有证据通过后仍需执行正式候选流程：

1. 在受保护 runner 上重新计算并锁定已有固定版本模型的完整 manifest，并证明推理 benchmark 前后文件未变化。
2. 构建并按 registry digest 锁定镜像，生成 Cosign 签名、来源证明、SBOM 与漏洞报告。
3. 完成 DFlash 下载和交付边界的法律审核。
4. 在第二台独立、同规格 GB10 上从干净环境复现两套 profile，并通过不同设备身份承诺与人工声明完成双机门禁。
5. 物化 final release，更新 `STABLE_RELEASE`，再创建正式 tag 和 GitHub Release。

完整门禁见[候选构建与正式发布流程](release-process.md)。以上条件全部满足前，仓库保持 private/`UNRELEASED`，不得宣传为社区可一键复现的正式版本。
