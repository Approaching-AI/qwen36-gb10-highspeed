ARG BASE_IMAGE=docker.io/lmsysorg/sglang@sha256:f9860e7a07845585ccf082ec97bba712086bf10ef9ddaa317085a4a0316a4b8e
FROM ${BASE_IMAGE}

ARG BASE_IMAGE
ARG SOURCE_REPOSITORY
ARG SOURCE_COMMIT
ARG SGLANG_COMMIT
ARG RELEASE_VERSION

LABEL org.opencontainers.image.source="${SOURCE_REPOSITORY}" \
      org.opencontainers.image.revision="${SOURCE_COMMIT}" \
      org.opencontainers.image.version="${RELEASE_VERSION}" \
      io.qwen36.base.image="${BASE_IMAGE}" \
      io.qwen36.sglang.commit="${SGLANG_COMMIT}"

RUN test "${BASE_IMAGE#*@sha256:}" != "${BASE_IMAGE}" \
    && test "$(printf %s "${BASE_IMAGE##*@sha256:}" | wc -c)" -eq 64

COPY source-manifest.txt /opt/qwen36/source-manifest.txt
COPY verify_image.py /opt/qwen36/verify_image.py
COPY licenses/ /opt/qwen36/source/licenses/
COPY licenses/ /opt/qwen36/licenses/
COPY patches/ /opt/qwen36/source/patches/
COPY sglang-overlay/ /opt/qwen36/source/sglang-overlay/
COPY triton_kernels/ /opt/qwen36/source/triton_kernels/
COPY moe-config/ /opt/qwen36/source/moe-config/
COPY vendor/ /opt/qwen36/source/vendor/

RUN python3 /opt/qwen36/verify_image.py preinstall
RUN python3 -m pip install \
      --disable-pip-version-check \
      --no-cache-dir \
      --no-deps \
      --no-index \
      /opt/qwen36/source/vendor/distro-1.9.0-py3-none-any.whl
RUN mkdir -p \
      /opt/qwen36/patches \
      /opt/qwen36/moe-config \
    && cp -a /opt/qwen36/source/patches/. /opt/qwen36/patches/ \
    && cp -a /opt/qwen36/source/moe-config/. /opt/qwen36/moe-config/ \
    && cp -a /opt/qwen36/source/sglang-overlay/python/. \
      /sgl-workspace/sglang/python/ \
    && cp /opt/qwen36/source/triton_kernels/matmul_ogs.py \
      /usr/local/lib/python3.12/dist-packages/triton_kernels/matmul_ogs.py
RUN python3 /opt/qwen36/verify_image.py postinstall

ENV SGLANG_ENABLE_SPEC_V2=1 \
    SGLANG_FORCE_SHARED_EXPERT_FUSION=1 \
    SGLANG_MOE_CONFIG_DIR=/opt/qwen36/moe-config \
    SGLANG_TORCH_NATIVE_SDPA_BACKEND=flash \
    SGLANG_TORCH_NATIVE_SDPA_LOWER_RIGHT=1 \
    SGLANG_TRITON_KERNELS_CORRECT_SHARED_FUSION=1 \
    SGLANG_TRITON_KERNELS_FAST_SHARED_APPEND=1 \
    SGLANG_TRITON_KERNELS_FUSED_SWIGLU=1 \
    SGLANG_TRITON_KERNELS_NATIVE_SHARED_FUSION=1 \
    SGLANG_TRITON_KERNELS_OPT_FLAGS='{"is_persistent":false,"block_m":64,"block_k":32,"num_stages":3}' \
    SGLANG_TRITON_KERNELS_PREALLOC_SECOND_OUTPUT=1 \
    TRITON_KERNELS_MATMUL_OGS_W2_FUSED_REDUCE=1

WORKDIR /workspace
ENTRYPOINT ["/opt/nvidia/nvidia_entrypoint.sh", "python3", "-m", "sglang.launch_server"]
