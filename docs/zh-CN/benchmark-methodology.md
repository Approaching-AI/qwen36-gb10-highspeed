[English](../en/benchmark-methodology.md) | [简体中文](benchmark-methodology.md)

# 基准测试方法

## 冻结范围

每个正式 release 同时锁定 profile、容器 digest、主模型与 DFlash 文件、请求 token IDs、采样参数、预热请求、并发、三轮执行顺序和参考值。修改其中任何一项都会产生新口径，不能和旧 release 的 ±5% 结论混用。

两套 profile 的核心验收都使用相同语义的 `cold-cache` workload：每轮开始先调用服务的 cache flush 接口，预热请求与正式请求的 token 序列不同。`cache-on` 的 `cache-hit` workload 只作为补充观测，不改变核心状态；`cache-off` 通过启动参数禁用 Radix Cache。

## 客户端计时与公式

客户端在发出流式 HTTP 请求前记录单调时钟，在收到第一个非空 token 时记录首 token 时间，在收到带 usage 的结束事件时记录完成时间。

```text
ttft_s = first_token_time - request_start_time
decode_s = response_end_time - first_token_time
TTFT_ms = ttft_s * 1000
Prefill_tokens_per_second = prompt_tokens / ttft_s
Decode_tokens_per_second = (completion_tokens - 1) / decode_s
```

也就是说，Prefill 的固定代码公式是 `prompt_tokens / ttft_s`，Decode 的固定代码公式是 `(completion_tokens - 1) / decode_s`。第一个输出 token 已计入 TTFT，因此从 Decode 分子中减一。服务必须返回最终 token usage；缺失首 token、usage 或有效计时间隔会使该请求失败。

这些是端到端客户端指标，包含 HTTP 和调度开销，不等同于服务端 kernel-only 指标。TTFT 越低越好，Prefill 与 Decode 越高越好。

## 三轮与稳定性

每个 profile 运行三轮独立测量。每轮执行顺序固定为：清缓存、固定预热、正式请求。先对每轮内的样本取中位数，再对三轮中位数取最终中位数。

对每项核心指标计算三轮中位数的总体变异系数：

```text
CV = population_standard_deviation(round_medians) / mean(round_medians)
```

TTFT、Prefill、Decode 中任一项 `CV ≤ 3%` 不成立时，状态为 `INVALID_RUN`。此时应先排查噪声、热降频、后台 workload 或环境变化，不判定性能是否复现。

## ±5% 判定

稳定性通过后，对三项分别计算：

```text
ratio = measured_median / signed_reference
abs(ratio - 1) <= 0.05
```

三项都满足 `±5%` 才是 `REPRODUCED`。如果 TTFT 不高于参考值 105%，且 Prefill/Decode 不低于参考值 95%，同时至少一项好于参考值 5% 以上，则为 `PERFORMANCE_PASS_BASELINE_DIVERGENCE`。这是性能通过但基线明显漂移的提示，需要审计驱动、功耗、计时和构建来源。

其余稳定运行是 `NOT_REPRODUCED`。宿主机指纹不完全一致时是 `COMPATIBILITY_RUN`，无论数字多好都不能升级为严格复现。

参考数值只从对应 release 的 `release-lock.yaml` 读取，不从 README、Issue 或手工表格读取。若本地仓库尚无正式 release 目录，则没有可认证参考值；锁文件的生成与校验逻辑可在 [materialize_release.py](../../tools/materialize_release.py) 中审计。
