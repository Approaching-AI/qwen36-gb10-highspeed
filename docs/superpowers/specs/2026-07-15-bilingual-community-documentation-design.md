# Qwen3.6 GB10 中英文社区文档设计

**日期：** 2026-07-15  
**状态：** 已经用户确认，待实施  
**目标仓库：** `Approaching-AI/qwen36-gb10-highspeed`（private）

## 目标

把仓库的全部用户使用文档改造成完整、等价且可持续维护的中英文双语交付。英文作为 GitHub 默认社区入口，简体中文作为完整对应版本。双语化不改变推理引擎、容器、模型、性能数据、验证状态或发布边界。

## 背景

当前 `README.md`、`SECURITY.md` 和主要使用文档以中文为主，不适合面向国际公开社区。仓库已经完成第一台 GB10 的私有参考验证，但仍处于 `PRIVATE_REFERENCE_VALIDATED` / `UNRELEASED` 阶段。因此，双语文档既要方便国际用户阅读，也必须继续准确表达“尚未形成公开正式 release、尚未完成第二台独立 GB10 复现”的限制。

## 范围

### 纳入双语交付

- 根目录 README；
- `docs/` 下七份用户使用文档；
- 安全策略；
- GitHub 复现 Issue 表单；
- 私有验证证据说明；
- 上述文档的导航、内部链接和文档契约测试；
- 正式发布工具、候选工作流和 NOTICE 中的许可证文档路径契约。

### 不翻译

- Python、Shell、Docker、YAML 等源码和配置键；
- 命令行、文件路径、模型仓库名、revision、digest、哈希和状态码；
- 原始或脱敏后的机器生成性能数据；
- `docs/superpowers/plans/` 与 `docs/superpowers/specs/` 下的历史设计和实施记录；
- 第三方许可证原文。

这些内容保持原样，避免翻译导致命令不可执行、标识失真或历史记录被重写。

## 信息架构

### 根入口

| 英文 | 简体中文 |
| --- | --- |
| `README.md` | `README.zh-CN.md` |
| `SECURITY.md` | `SECURITY.zh-CN.md` |
| `validation/README.md` | `validation/README.zh-CN.md` |

`README.md` 是 GitHub 默认展示页。每一对文件顶部都提供 `English | 简体中文` 相互切换链接。

### 使用文档

现有根级使用文档迁移为两个结构完全对应的目录：

```text
docs/
├── licenses.md                 # 兼容 NOTICE 的双语导航页，不复制许可正文
├── en/
│   ├── benchmark-methodology.md
│   ├── build-from-source.md
│   ├── licenses.md
│   ├── private-validation.md
│   ├── release-process.md
│   ├── reproduction.md
│   └── troubleshooting.md
├── zh-CN/
│   ├── benchmark-methodology.md
│   ├── build-from-source.md
│   ├── licenses.md
│   ├── private-validation.md
│   ├── release-process.md
│   ├── reproduction.md
│   └── troubleshooting.md
└── superpowers/
    ├── plans/
    └── specs/
```

除 `docs/licenses.md` 外，旧的 `docs/*.md` 用户文档在迁移后删除，防止出现第三份无人维护的副本。`docs/licenses.md` 只作为根 NOTICE 与既有供应链路径的双语导航页，分别链接两份完整许可证清单，不复制许可正文。英文文档之间只链接 `docs/en/`，中文文档之间只链接 `docs/zh-CN/`；每页顶部的语言切换链接指向另一目录中的同名文件。

### 许可证发布契约迁移

当前正式发布工具和 NOTICE 把 `docs/licenses.md` 写死为供应链入口。直接删除该文件会破坏候选物化、最终发布验证和既有 NOTICE。仓库尚未产生正式 release，因此在本次双语改造中保留该路径作为导航页，并原子地把发布契约升级为同时要求：

- `docs/licenses.md`（双语导航页）；
- `docs/en/licenses.md`；
- `docs/zh-CN/licenses.md`。

迁移范围包括 `tools/materialize_release.py`、`tools/verify_final_release.py`、`.github/workflows/candidate.yml`、`.github/workflows/release.yml`，以及相应测试夹具和断言。根目录与容器内的 NOTICE 保持不变，因而不需要修改 `container/source-manifest.txt`，也不会改变已验证镜像内容。release lock 的 `licenses` 字段已经是路径列表，无需修改 schema version。迁移只加强许可证清单路径要求，不改变容器运行时、推理代码、模型、性能数据或法律审核门禁。

### Issue 表单

- `.github/ISSUE_TEMPLATE/reproduction.yml`：英文表单；
- `.github/ISSUE_TEMPLATE/reproduction-zh-CN.yml`：完整中文表单。

两个表单收集相同字段，并在 GitHub 模板选择界面明确标注语言。字段标识符、验证要求和隐私警告保持对应。

## 内容等价规则

1. 中文版不是摘要，必须覆盖英文版的全部技术事实、步骤、警告与发布限制。
2. 两种语言中的代码块、可执行命令、参数名、环境变量、路径、版本、哈希、性能数值和状态码保持一致。
3. 链接文本可以本地化，但目标必须指向同语言页面；跨语言链接只用于页面顶部的语言切换。
4. 两版都明确记录模型权重不进入 Git 或镜像，下载顺序为 Hugging Face 优先、ModelScope 回退，并执行固定 revision 与文件校验。
5. 两版都明确记录当前仓库为 private reference，`STABLE_RELEASE` 仍是 `UNRELEASED`，不能声称已经完成公开社区的同硬件复现。
6. 安全、许可证和 DFlash 法律审核边界不得因翻译而弱化。
7. 机器生成的验证结果只保留一份；双语说明链接到同一份证据，不复制或改写数据。
8. 正式候选和 release 必须同时锁定许可证导航页和中英文两份完整清单，不接受只有旧单文件路径的请求。

## 导航规则

- `README.md` 顶部：`[English](README.md) | [简体中文](README.zh-CN.md)`；
- `README.zh-CN.md` 使用相同两个目标；
- `docs/en/<name>.md` 顶部链接自身和 `../zh-CN/<name>.md`；
- `docs/zh-CN/<name>.md` 顶部链接 `../en/<name>.md` 和自身；
- 安全策略与验证说明采用相同的成对导航方式；
- README 的文档索引只指向自身语言目录。

所有相对链接必须从文件所在位置解析成功。

## 测试与失败处理

扩展 `tests/test_docs_contract.py`，并在需要时增加小型测试辅助函数，验证：

1. 根入口、安全策略、验证说明和七份使用文档都有精确的一一对应语言版本；
2. 每份双语文件包含正确的语言切换链接；
3. 两种语言的文档集合文件名完全一致；
4. 所有本地 Markdown 链接都指向存在的文件或目录；
5. 两种语言都包含关键状态 `PRIVATE_REFERENCE_VALIDATED`、`UNRELEASED`，以及 Hugging Face / ModelScope 回退说明；
6. README 中的关键复现命令和 profile 名称没有丢失；
7. Issue 表单字段标识符集合一致；
8. 除许可证导航页外，旧的根级 `docs/*.md` 用户文档不再存在；
9. 候选物化、最终发布验证和两个发布工作流均锁定许可证导航页及两份完整清单，且拒绝缺少任一语言的请求；
10. 根目录 NOTICE、容器 NOTICE 和 `container/source-manifest.txt` 保持字节不变。

任何文档缺失、链接断裂、关键发布边界丢失或表单字段不一致都会让测试失败。测试只检查结构和关键不可变事实，不用逐句字符串比较两种自然语言，以免把正常翻译差异误判为错误。

完整门禁仍包括：

- 全部 pytest 测试；
- Python `compileall`；
- 公共树敏感信息扫描；
- `actionlint`；
- Git whitespace 检查；
- `STABLE_RELEASE` 必须保持 `UNRELEASED`。

## 实施与 GitHub 交付

1. 从当前私有仓库 `main` 创建 `docs/bilingual-delivery` 分支；
2. 先增加会失败的双语文档契约测试；
3. 迁移中文文件、编写完整英文对应版本并修复全部链接；
4. 以测试驱动方式把发布工具和候选工作流的许可证路径从单文件迁移为中英文双文件；
5. 运行完整本地门禁；
6. 使用带 `[skip ci]` 的提交推送分支，避免触发需要 GitHub 托管 runner 的私有 Actions；
7. 创建 PR，人工核对文件对照、关键命令、发布边界和敏感信息扫描结果；
8. 审核通过后合并到 `main` 并删除临时远端分支；
9. 不创建 tag、GitHub Release 或公开镜像，`STABLE_RELEASE` 保持 `UNRELEASED`。

设计规格本身可以先作为该分支的独立提交；用户批准书面规格后再编写实施计划和修改用户文档。

## 验收标准

- GitHub 默认打开英文 README，并能一键切换完整中文版本；
- 七份用户文档、安全策略、验证说明和复现 Issue 表单均具有完整中英文版本；
- 双语页面之间导航正确，同语言内部链接无断链；
- 关键命令、配置、模型来源、性能口径、许可证警告与发布状态在两种语言中一致；
- 候选物化和最终发布验证同时要求 `docs/licenses.md`、`docs/en/licenses.md` 与 `docs/zh-CN/licenses.md`，不能只提交旧路径；
- 所有自动化门禁通过；
- PR 已合并到 private 仓库 `main`，远端临时分支已删除；
- 最终提交没有触发 GitHub 托管 Actions；
- 模型权重、镜像层、凭据、私有地址和未脱敏日志仍未进入 Git。

## 非目标

- 不改变运行时、profile、benchmark 或性能参考值；
- 不下载、打包或重新分发模型；
- 不解决 DFlash 法律审核、正式双源下载证明、镜像签名或第二台 GB10 验证；
- 不将仓库设为 public；
- 不创建正式 release。
