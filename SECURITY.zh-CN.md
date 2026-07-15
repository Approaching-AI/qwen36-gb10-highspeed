[English](SECURITY.md) | [简体中文](SECURITY.zh-CN.md)

# 安全策略

## 支持范围

正式 release tag 的控制平面、容器构建文件和签名验证路径属于支持范围。未发布的分支、本地修改镜像、第三方模型镜像和兼容环境仅作为尽力支持。

## 私下报告漏洞

请不要通过公开 Issue 报告可能导致凭据泄露、任意代码执行、路径穿越、签名绕过或供应链替换的问题。使用 GitHub Security Advisory 私下联系维护者，并提供受影响的 commit/tag、最小复现和影响说明。不要附带真实令牌、模型文件或包含隐私信息的完整日志。

维护者确认后会在私有分支修复、增加回归测试，并在适当时发布安全公告。正式响应时间取决于维护者可用性；本项目不承诺商业 SLA。

## 信任边界

- 模型来自锁定的 Hugging Face 或 ModelScope revision，并在启动前逐文件校验。
- 容器按 registry digest 与 Cosign 身份验证，不信任浮动 tag。
- `--trust-remote-code` 只在锁定、哈希验证后的模型目录中使用；模型 revision 变化需要新 release。
- 宿主机 Docker daemon、NVIDIA 驱动/固件、内核和 root 权限属于用户信任边界。
- 脱敏工具只能降低意外泄露风险，不能替代人工检查。
- DFlash 的独立许可证文件仍缺失；正式发布受 `LEGAL_REVIEW_REQUIRED` 门禁约束，模型权重不得进入 Git、镜像或 release asset。

公开提交复现问题前，请按[故障排查指南](docs/zh-CN/troubleshooting.md)只附上已脱敏的 `environment.json`、`summary.json` 和 `report.md`。不要上传模型权重、完整 server logs、secrets、private network 地址或未检查的环境变量。许可与供应链边界见[第三方许可清单](docs/zh-CN/licenses.md)。
