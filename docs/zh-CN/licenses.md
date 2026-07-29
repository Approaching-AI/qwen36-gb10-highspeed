[English](../en/licenses.md) | [简体中文](licenses.md)

# 第三方来源与许可清单

本文记录首个公开复现 release 的固定来源和证据。它不是法律意见。仓库根目录的 [LICENSE](../../LICENSE) 只覆盖本项目原创控制代码、文档、profile、补丁和配置；模型、基础镜像与第三方代码仍受各自条款约束。正式 release 还应附带 SPDX SBOM，以列出基础镜像中的传递依赖。

## SGLang

- 组件：SGLang 定制运行时与本仓库公开 overlay。
- 固定源码身份：`5a15cde858ea09b77116212a39356f2fc51b8584`。
- 来源：<https://github.com/sgl-project/sglang/commit/5a15cde858ea09b77116212a39356f2fc51b8584>。
- 许可证据：<https://raw.githubusercontent.com/sgl-project/sglang/5a15cde858ea09b77116212a39356f2fc51b8584/LICENSE>。
- 许可证：Apache License 2.0。
- 固定 LICENSE SHA256：`1495e1e757ef4d0925a2350563cf5754bb23c51701a8ec4fb3c5cdcbedae6747`。
- 本地差异：[sglang-overlay.patch](../../container/patches/sglang-overlay.patch)，SHA256 `b379e44e67fc277e3b209aad9a40f34ee6e1c12253ca6727069ffd346c5a683e`。

## 固定基础运行时镜像

- 组件：`docker.io/lmsysorg/sglang` ARM64 运行时。
- 固定 digest：`sha256:f9860e7a07845585ccf082ec97bba712086bf10ef9ddaa317085a4a0316a4b8e`。
- 来源：<https://hub.docker.com/r/lmsysorg/sglang>。
- 继承的 SGLang 代码按 Apache-2.0；CUDA、系统包、Python wheels 及其他内容按各自许可证或使用条款。
- 约束：正式镜像必须附 SPDX SBOM 与构建来源证明；SBOM 是基础镜像传递组件的逐项清单，本页不替代它。

## Triton Kernels

- 组件：Triton `v3.6.0` 中的 `python/triton_kernels`，以及本项目对 `matmul_ogs.py` 的显式修改。
- 上游 tag commit：`7c56a5e40f7fd928dfd5c72902d5def0097db73a`。
- 上游文件：<https://raw.githubusercontent.com/triton-lang/triton/v3.6.0/python/triton_kernels/triton_kernels/matmul_ogs.py>，SHA256 `d7bd30cb5a1092dcf783b23c7abde88914acb29f6489c9b8f25fcb6243ea3e58`。
- 许可证据：<https://raw.githubusercontent.com/triton-lang/triton/v3.6.0/LICENSE>，MIT，SHA256 `92640fb97222fd0a698ff28ce0c3782c172623f8d6c609b557636a80f28fb946`。
- 修改后文件：[matmul_ogs.py](../../container/triton_kernels/matmul_ogs.py)，SHA256 `382167ec96c1d47cdacbe3b5d3bfc227ce6fd1be2beca4f2840c92d69d9172b5`。
- 可审计差异：[triton-matmul-ogs.patch](../../container/patches/triton-matmul-ogs.patch)，SHA256 `8a8f1788e734e7af216bebaaa1e327c9efd2ad0e66618ad86e0978ca98e463af`。

修改后文件属于上游 MIT 代码的衍生版本；再分发者必须保留上游版权与许可声明。

## Qwen3.6-35B-A3B

- 组件：主模型权重与运行必需配置，模型权重不进入 Git 或镜像。
- Hugging Face：<https://huggingface.co/Qwen/Qwen3.6-35B-A3B/tree/995ad96eacd98c81ed38be0c5b274b04031597b0>，revision `995ad96eacd98c81ed38be0c5b274b04031597b0`。
- ModelScope：<https://modelscope.cn/models/Qwen/Qwen3.6-35B-A3B/files>，revision `a005c49d476ed5a283c9ec0d2a6b524723f4d925`。
- 许可证据：Hugging Face 固定 revision 的 `LICENSE`，Apache License 2.0，SHA256 `50cbab8a892c5f2993b8c7351a99182507472def3b1374558308605d99b86b32`。
- 完整性：正式 release manifest 记录候选推理所用固定版本模型的全部 36 个运行必需文件路径、大小和 SHA256；主模型合计 71,926,788,304 bytes。固定上游 revision 只作为下载位置，下载文件必须与该 manifest 匹配才会被接受。

用户从上游自行下载，并负责接受和遵守模型条款。本项目不重新分发模型文件。

## Qwen3.6-35B-A3B-DFlash

- 组件：DFlash draft model 权重与配置，模型权重不进入 Git 或镜像。
- Hugging Face：<https://huggingface.co/z-lab/Qwen3.6-35B-A3B-DFlash/tree/42d3b34d588423cdae7ba8f53a8cf7789346a719>，revision `42d3b34d588423cdae7ba8f53a8cf7789346a719`。
- ModelScope：<https://modelscope.cn/models/z-lab/Qwen3.6-35B-A3B-DFlash/files>，revision `7606824016476fcf1032f7c47f1e8f8882d71b27`。
- 模型卡证据：Hugging Face 固定 revision 的 `README.md` front matter 声明 `license: mit`，SHA256 `d7356a01881d84e2986e8c127d4ffc85ca9a03504e9c170e73258a409e89796a`。
- 完整性：正式 release manifest 记录候选推理所用固定版本模型的 3 个运行必需文件路径、大小和 SHA256；DFlash 合计 948,009,853 bytes。固定上游 revision 只作为下载位置，下载文件必须与该 manifest 匹配才会被接受。

`LEGAL_REVIEW_REQUIRED`：上述两个固定树均未发现独立 `LICENSE` 文件。模型卡的许可证元数据不一定充分说明权重来源、授权主体和再分发义务。因此，在法律审查记录确认适用条款前，正式 `final` release 与任何 DFlash 权重再分发都必须被阻止。当前设计只允许用户从上游自行下载，不把 DFlash 权重放入 Git、镜像或 release asset；这不能替代用户自己的合规判断。

正式版的法律门禁要求在 `reference/legal/dflash-review.yaml` 提交一份真实、可公开审计的审批记录。仓库不会预置或伪造这份审批；在有权作出判断的审查者完成审查前，该文件应保持不存在，候选版仍可用于技术验证。记录必须符合以下结构，并与 release 锁定的两个 revision 完全一致：

```yaml
schema_version: 1
component: Qwen3.6-35B-A3B-DFlash
source_revisions:
  huggingface: 42d3b34d588423cdae7ba8f53a8cf7789346a719
  modelscope: 7606824016476fcf1032f7c47f1e8f8882d71b27
decision: approved-upstream-download-only
redistribution_allowed: false
reviewed_at: YYYY-MM-DD
reviewer: reviewer name, team, or traceable role
```

`approved-upstream-download-only` 只表示本项目可以让用户直接从两个上游固定 revision 下载；`redistribution_allowed: false` 仍然禁止把 DFlash 权重放入 Git、容器镜像或 release asset。物化工具会校验结构、revision 和决定，并把审批文件 SHA256 写入 release lock。

候选版和正式版都必须同时提供 SPDX JSON SBOM、GitHub 构建来源证明以及 Grype JSON 漏洞报告。三份文件的路径和 SHA256 会写入同一个 release lock；漏洞报告出现 High/Critical 项时，工作流和物化工具都会阻止发布。

## distro 1.9.0

- 组件：镜像内离线安装的 `distro 1.9.0` pure-Python wheel。
- 来源：<https://pypi.org/project/distro/1.9.0/>；上游 <https://github.com/python-distro/distro>。
- vendored wheel：[distro-1.9.0-py3-none-any.whl](../../container/vendor/distro-1.9.0-py3-none-any.whl)，SHA256 `7bffd925d65168f85027d8da9af6bddab658135b840670a223589bc0c8ef02b2`。
- 许可证：Apache License 2.0；wheel 内 `distro-1.9.0.dist-info/LICENSE` SHA256 `cb5e8e7e5f4a3988e1063c142c60dc2df75605f4c46515e776e3aca6df976e14`。

## 仓库依赖

控制平面还固定使用 PyYAML 6.0.3，测试使用 pytest 9.1.1。它们不被复制到运行时镜像 overlay；安装本项目时由 Python 包管理器取得，并受各自许可证约束。精确运行时依赖以 release SBOM 为准。
