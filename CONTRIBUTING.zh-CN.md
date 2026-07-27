[English](CONTRIBUTING.md) | [简体中文](CONTRIBUTING.zh-CN.md)

# 参与贡献

## 分享复现结果

正式的不可变发布 tag 发布后，请运行两套正式 profile。打开
[复现 Issue 模板](.github/ISSUE_TEMPLATE/reproduction-zh-CN.yml)，且仅附上经人工
审阅的 `report.md`、`environment.json` 和 `summary.json`。

## 报告运行时问题

请提供发布版本、profile、完整命令、预期结果、实际结果，以及能说明失败的最小的脱敏日志片段。

## 提议运行时或 profile 修改

说明模型精度、目标硬件、变更的参数或源码、正确性证据，以及相同 workload 的前后对比基准。运行时或 profile 修改必须发布新版本并重新认证。

## 运行仅 CPU 检查

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
python -m compileall -q src tools benchmark
python tools/scan_public_tree.py --root .
git diff --check
```

## 安全与隐私

绝不上传模型权重、`.part` 文件、完整服务端日志、包括凭据、令牌在内的密钥等敏感信息、私有网络值、用户名、主机名、绝对路径、Shell 历史记录或未经审阅的环境转储。安全问题请通过
[SECURITY.md](SECURITY.md) 报告，不要提交公开 Issue。
