[English](../en/build-from-source.md) | [简体中文](build-from-source.md)

# 从源码构建运行时

正式 ±5% 基线默认绑定 release lock 中经过签名的 ARM64 镜像 digest。公开 Dockerfile、补丁和调优文件用于透明审计与派生构建，不表示任意本地重建都会得到相同 image digest 或自动继承官方认证。

## 固定输入

- 基础镜像：`docker.io/lmsysorg/sglang@sha256:f9860e7a07845585ccf082ec97bba712086bf10ef9ddaa317085a4a0316a4b8e`。
- SGLang 源码身份：`5a15cde858ea09b77116212a39356f2fc51b8584`。
- Triton Kernels 上游：Triton `v3.6.0`，本仓库应用可见补丁。
- 无网络安装的 `distro 1.9.0` wheel。
- 完整文件哈希：[source-manifest.txt](../../container/source-manifest.txt)。

构建内容位于 [container/Dockerfile](../../container/Dockerfile)，SGLang 差异在 [sglang-overlay.patch](../../container/patches/sglang-overlay.patch)，Triton 差异在 [triton-matmul-ogs.patch](../../container/patches/triton-matmul-ogs.patch)。Dockerfile 会在覆盖前后执行镜像内自检；安全更新从 PyPI 和 Ubuntu 官方精确软件包地址获取，版本与 SHA-256 均已锁定，下载内容不匹配时构建会直接失败。

## 示例

在 Linux ARM64/GB10 上，从干净 tag 构建：

```bash
SOURCE_COMMIT="$(git rev-parse HEAD)"
docker buildx build \
  --platform linux/arm64 \
  --no-cache \
  --load \
  --build-arg SOURCE_REPOSITORY="$PUBLIC_REPOSITORY_URL" \
  --build-arg SOURCE_COMMIT="$SOURCE_COMMIT" \
  --build-arg SGLANG_COMMIT=5a15cde858ea09b77116212a39356f2fc51b8584 \
  --build-arg RELEASE_VERSION=local-source-build \
  -t qwen36-gb10:local-source-build \
  container
docker run --rm --entrypoint python3 qwen36-gb10:local-source-build \
  /opt/qwen36/verify_image.py postinstall
```

构建时 Docker 需要能按固定 digest 获取基础镜像，并访问 PyPI 与 `ports.ubuntu.com` 的精确软件包地址。本仓库不保证网络可用性，但只接受与已提交版本和 SHA-256 锁一致的安全更新内容。构建不会把主模型或 DFlash 权重放进镜像。

记录本地镜像的 content digest、构建器版本、Git commit、基础镜像 digest 和自检输出。如果镜像只存在本地 tag，可先用 `docker image inspect` 记录 image ID；正式发布必须推送后按 registry digest 引用。

## 认证边界

源码构建结果与官方 digest 不同，就必须重新认证：在严格 GB10 环境对 `cache-on` 和 `cache-off` 各运行三轮 cold-cache benchmark，满足 CV 与 ±5% 规则，并把新 digest、SBOM、签名、来源证明和两台机器证据写入新的 release lock。

本地自检通过只说明预期文件和导入关系成立，不证明性能相同。改变基础镜像、补丁、Python 包、编译器、驱动、环境变量或启动参数后都必须重新认证，不能沿用原 release 的 `REPRODUCED_ON_SECOND_GB10` 状态。

第三方来源、许可证和精确哈希见[许可清单](licenses.md)。
