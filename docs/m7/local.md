# M7.2 · 本地 Qwen2.5 小试

**种子 901 已完成，正式实验暂停。** [真实结果与失败案例](local-report.md) · [CSV](local/counts.csv) · [SVG](local/figure.svg) · [脱敏汇总](local/pilot.json)

[实验配置](../../experiments/m7-local.json) · [本地适配器](../../echoshift/ollama.py) · [分析入口](../../echoshift/study/local.py) · [独立的云端研究设计](../m7.md)

**范围**　`m7-local-v1` 仅接入 Ollama 本地模型。以 900 做兼容性检查，以 901 评估可行性。1000–1099 保留给后续正式研究，本阶段没有正式采集入口。两个本地标签与云端 `m7-v1` 有不同的协议摘要、记录根目录、模型校验和报告。云端接口仍要求 HTTPS 和显式授权，本地不调用该适配器。

## 采集前约定

使用官方 [Qwen2.5 0.5B](https://ollama.com/library/qwen2.5:0.5b) 和 [Qwen2.5 1.5B](https://ollama.com/library/qwen2.5:1.5b)，均为 Instruct、GGUF、Q4_K_M、Apache 2.0。标签可变，实际身份以配置中的完整 manifest 与 GGUF 权重层 SHA-256 为准。记录 Ollama 版本、参数量与模板。仅限本机默认模型库。若本地清单、权重、服务响应与锁定版本不符，停止并调查，不能自动替换。

| 问题 | 计划比较 | 读数 |
| --- | --- | --- |
| H1 | 24 轮、距离 8、Update、完整窗口、基础提示、Fixed，1.5B 减 0.5B | A/B 两侧均正确的成对通过率差 |
| H2 | 距离 1，6、12、24、48 轮，48 减 6 | 信息保留率 |
| H3 | 24 轮，距离 1、4、8、16，16 减 1 | 旧信息误用率 |
| H4 | 在 H1 的输入上追加同一段显式核对提示 | 更新成功率、成对通过率、覆盖率 |
| H5 | 6 轮、距离 1，Interactive 减 Fixed | 成对通过率、覆盖率 |

- 每模型 15 对。H1 加新增、删除、冲突、干扰共 5 对，长度 4 对，距离额外 2 对，提示 1 对，窗口 10 与 8 共 2 对，逐轮交互 1 对。最后一对每侧 5 次主轮与 1 次检查，合计每模型最多 40 次推理。兼容性检查每模型单独执行一对 6 轮 Fixed，无论事实得分如何，核验接口、原文存储与 M3 解析。该阶段的 4 次调用不并入小试。
- 沿用 M1 状态重放、M2 配对和 M3 的[八项计数](../../README.md#eval--如何评分)。Fixed 对齐每对的条件、请求与实际消息摘要。Interactive 保留各自历史，单独解释。聚合时累计分子与分母。报告五任务基线与全 15 对两个口径，后者包含截断诊断，任务权重不均。报告中 `visible`、`hidden` 和 `unavailable` 维持整对，不把覆盖率当正确率。
- 固定数据种子 901，条件顺序种子 72109。为保护 8 GiB 主机，按 0.5B → 1.5B 分组串行，每组相同条件顺序，A 后 B。验证卸载后再切换。时间漂移、热状态、推理缓存与顺序可能影响速度。两模型训练和参数量均可能不同，不能从此次结果识别规模的因果效应。
- 所有检查共用 M4 的两个系统提示版本和未改动的用户消息。[本地 chat](https://docs.ollama.com/api/chat) 非流式，4096 上下文，生成上限 512，temperature 0、top_p 1、采样种子 7201，客户端总超时 120 秒，重试 0。发送 `truncate=false`，记录实际 token 计数。客户端窗口另按完整轮控制。接口文档未承诺该字段的行为，需结合 token 余量检查。
- 两个标签使用同一份 ChatML 模板。按角色添加 `<|im_start|>`、角色名、换行、内容和 `<|im_end|>`，末尾打开 assistant 角色。请求显式指定 [M4 system 消息](../../echoshift/runner.py)，不传 tools，也不把模型包自带的英文默认 system 拼进对话。模板边界和固定回复都消耗输入 token。Trace 的摘要覆盖送入 Ollama 的实际 JSON 请求体，模板以 /api/show 返回的全文计算摘要。
- 最终提问使用相同的 [JSON Schema 结构化生成](https://docs.ollama.com/capabilities/structured-outputs)，标识为 `facts-schema-v1`。语法提供公共实体、属性、状态词表及 value 类型，不提供本题对象、事实、答案、事件标签或事实数。允许空数组。普通交互轮不加约束。Schema 限制了自由格式拒答和输出空间，不能据此推断无约束指令遵循。M3 直接判原文，不剥代码围栏、不修复、不补全。
- 任一模型有效作答不足 27/30，或发生截断、传输故障、身份变化、资源异常时，保留全部结果并先排查。更改协议需另立版本。仅一个独立种子，统计量只做描述，不做显著性、置信区间、模型排名或正式结论。功效估算另用假定参数。

## 正式实验估算方法

每模型每种子 14 对 Fixed。每个方案取前五分之一的种子，加做一对 Interactive 和两对 H1 重复。设种子数为 n，子集大小为 s，两模型合计 2 × (28n + 16s) 次调用。复测只用于检查稳定性。按每个条件的实测客户端时间分别加权。以小试数据库与逐对原始 Trace 的逻辑字节数按对数外推磁盘，模型串行复用。此处不实际运行正式矩阵。

单模型 H1 比率以 50% 为设计点估计 Wilson 95% 区间半宽。沿用配对双侧精确 McNemar 检验，α = 0.05。假设两模型结果不一致的概率为 30%，真实差为 10、15、20 个百分点，对不一致对数及其方向的二项分布求和估算功效。该假设独立于小试结果。其他指标按整个种子重采样，探索性对照遵循 [M7.1 的分析限制](../m7.md)。

## 本地复现

先查看 `df -h .`、`ollama --version`、`ollama list` 和 `ollama ps`，保证有磁盘和统一内存余量，不要并行运行其他模型。在 Mac 的独立终端运行以下命令，沿用已有 Ollama。首次下载只向官方模型库请求权重。若标签已漂移，请勿覆盖已有模型。

```bash
env -i HOME="$HOME" PATH="/opt/homebrew/bin:/usr/bin:/bin" \
  OLLAMA_HOST=127.0.0.1:11435 OLLAMA_NO_CLOUD=1 OLLAMA_NOPRUNE=1 \
  OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_CONTEXT_LENGTH=4096 \
  ollama serve
```

在仓库根目录的另一终端运行。仅在缺少对应模型时执行 pull。脚本无需供应商 SDK、密钥或联网推理。若没有 Python 3.12 虚拟环境，可先执行 `python3.12 -m venv .venv`。

```bash
env -i HOME="$HOME" OLLAMA_HOST=127.0.0.1:11435 /opt/homebrew/bin/ollama pull qwen2.5:0.5b
env -i HOME="$HOME" OLLAMA_HOST=127.0.0.1:11435 /opt/homebrew/bin/ollama pull qwen2.5:1.5b
env -i HOME="$HOME" .venv/bin/python -m echoshift.study.local compat
env -i HOME="$HOME" .venv/bin/python -m echoshift.study.local pilot
env -i HOME="$HOME" .venv/bin/python -m echoshift.study.local report
```

- **Eval**　人工检查兼容性结果后再启动 pilot。report 只读数据库，按预定任务重新运行输入构造和评分，可在关闭服务后生成统计文件。验证同一批采集的复算一致性，独立重新生成仍可能受到数值精度和推理后端影响。
- **Trace**　`traces/m7-local-v1/{compat,pilot}/` 存放私有 SQLite、每对的 M4 原始 Trace 与运行时间记录。可用无密钥环境下的 `python -m echoshift.trace 文件路径` 单独核验。每次调用保存正文摘要、选项、原始文本、结束原因、耗时和用量。输出截断、格式错误、明确拒答、请求错误、主轮受阻与有效但有事实错误分别计数。
- **Deploy**　重复运行同一命令从已提交的观测恢复。完整任务不会再次推理。未决占位会阻止自动恢复，先检查服务端和数据库。中断时不要删除数据库、改种子或覆盖旧 Trace。正常完成时卸载模型，服务由启动者关闭。模型常驻量以 Ollama 的 `/api/ps` 采样，macOS 每对之间记录全系统交换空间，较阶段启动增加超过 1 GiB 时暂停。临界情况仍需关注系统内存压力。
- **Security**　只使用 127.0.0.1:11435，不读代理、不跟随重定向、不自动拉取、不提供云端回退。CLI 检测到付费密钥变量名会退出。请使用上述隔离环境。禁止上传私有记录和模型文件。仅在复核后公开汇总、CSV 与 SVG。
