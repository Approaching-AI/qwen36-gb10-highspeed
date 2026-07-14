# 安全策略

## 支持范围

安全修复只保证覆盖最新正式 release 及默认分支。候选构建、历史 tag、自行修改的 Dockerfile 或未锁定的镜像不在支持承诺内。

## 私下报告漏洞

请使用本仓库 GitHub 页面中的 **Security → Advisories → Report a vulnerability** 私下报告。不要用公开 Issue 披露尚未修复的漏洞。报告应包含受影响 release、最小复现步骤、影响和建议缓解方式；请先删除凭据、内部地址、用户名和本地绝对路径。

如果仓库尚未启用 GitHub Private Vulnerability Reporting，请联系仓库所有者并要求启用；在安全渠道建立前不要公开漏洞细节。维护者应在 7 天内确认收到，并在完成影响评估后协调披露时间。

## 信任边界

- `reproduce.sh` 会下载大量文件、调用 Cosign、访问 Docker daemon，并启动能使用 GPU 的容器。只在受信任的 release tag 上运行。
- 正式镜像必须由 `release-lock.yaml` 中的不可变 digest 和 OIDC 身份共同验证。不要跳过签名验证，也不要替换为浮动 tag。
- 模型文件来自两个公开上游，但最终信任依据是 release 锁定的逐文件大小和 SHA256，不是仓库名称或下载域名。
- 模型目录以只读方式挂载；结果目录可写。不要把访问令牌放入 profile、Compose 文件或结果目录。
- Docker 访问通常等价于宿主机高权限。不要在共享或不受信任的机器上运行第三方修改版本。

公开提交复现问题前，请按[故障排查指南](docs/troubleshooting.md)只附上已脱敏的 `environment.json`、`summary.json` 和 `report.md`。不要上传模型权重、完整 server logs、secrets、private network 地址或未检查的环境变量。许可与供应链边界见[第三方许可清单](docs/licenses.md)。
