# EchoShift

**大语言模型多轮对话记忆与纠错能力评测系统** · A benchmark for memory and correction in multi-turn dialogue

> “概率统计暂时取消复习安排。”
>
> 如果 AI 把 12 月 25 日的概率统计考试也取消了，它究竟记错了什么？

EchoShift 用合成对话测试大语言模型能否**准确采纳用户的更正，同时保留仍然有效的信息**。它逐轮记录每条事实的变化，把模型回答与当轮有效的事实逐项比较。发现错误后，研究者可以回看用户最初说了什么、后来改了什么，以及模型从哪次回答开始出错。

**M7.2 · 本地真实小试**　[研究报告与英文摘要](docs/m7/local-report.md) · [复现](docs/m7/local.md) · [配置](experiments/m7-local.json) · [逐条件计数](docs/m7/local/counts.csv) · [脱敏汇总](docs/m7/local/pilot.json)

Apple M1 上串行运行 Qwen2.5 Q4_K_M，单个种子、30 对、80 次推理，模型 API 费用 0 元。0.5B 的 30 份检查回答都在 512 token 处截断。1.5B 有 28/30 份可评分，均存在事实或状态错误。**暂不扩大实验。** 一侧没有可评分的事实，无法据此比较模型记忆能力。下方工作台与演示图使用离线模拟数据。

**M7.1 · 研究设计与离线验证**　[云端方案与预算](docs/m7.md) · [离线报告](docs/m7/report.md) · [配置](experiments/m7.json) · [复现](docs/m7/reproduce.md) · [模拟计数](docs/m7/demo.csv)

**In English**　EchoShift is a reproducible benchmark for selective fact updates in multi-turn Chinese dialogue. It pairs minimally different conversations, tracks each fact's validity over time and links errors to the evidence visible at the point of evaluation. A single-seed local Qwen2.5 pilot revealed extensive output truncation. Formal model comparisons remain on hold.

## 研究问题

同一次改期，只换掉课程名，助手还能同时答对两种情况吗？计划用 100 个匹配种子比较两个模型快照，要求每个种子的 A/B 两侧都完整正确。另行考察前缀长度、更正距离、提示策略和助手自己的历史回答。

**为什么需要同时看多个指标？** 在离线演练中，截掉全部事实证据后，规则模拟器提交了格式正确的空数组。它没有误用旧值（0/6），也没有一次成功更新（0/6）。[查看失败案例和证据窗口](docs/m7/report.md#可复核的失败案例)。

![离线模拟，两个规则模拟器的五任务指标以及长度、距离对照曲线](docs/m7/demo.svg)

在仓库根目录运行 `python3 -m echoshift.study demo` 即可离线复现图表。完整计数与图表写入 `traces/m7/demo/`。计划与统计方法见 [M7.1](docs/m7.md)。

## 快速体验

安装 Docker 与 Compose v2 或更高版本，在仓库根目录执行一条命令。

```bash
docker compose up --build -d --wait
```

打开 [评测工作台](http://127.0.0.1:8501)，依次点击 **旧值误用对照 → 开始评测 → 查看结果 → 回放错误**。首次构建需要联网下载镜像和依赖，评测只使用离线模拟模型，无需密钥。刷新页面前，请在「会话管理」私下保存令牌，以便恢复实验。

![EchoShift 结果仪表盘，旧值误用离线演示的八项指标、分任务图和作答分布](docs/images/dashboard.png)

[部署与使用指南](docs/m6.md) · [六轮示例](#六轮示例) · [本地运行](#本地运行) · [M1 评测协议](#m1-评测协议) · [M2 合成数据](#m2-合成数据) · [M3 自动评分](#m3-自动评分) · [M4 运行与追踪](#m4-运行与追踪) · [M5 后端服务](#m5-后端服务) · [M6 界面与部署](#m6-界面与部署) · [设计创新](#设计创新) · [五类任务](#五类任务) · [生产四要素](#生产四要素) · [对照实验](#对照实验) · [开发路线](#开发路线)

## 六轮示例

以下数据均为虚构。右侧的预期状态由评测系统维护，模型只能看到对话内容。

| 轮次 | 用户输入 | 状态变化与检查项 |
| --- | --- | --- |
| R1 | 我的大学物理考试是 12 月 23 日。 | 物理考试为 12 月 23 日。 |
| R2 | 我的概率统计考试是 12 月 25 日。 | 新增概率统计考试，物理日期不变。 |
| R3 | 我每天准备花 3 小时复习。 | 每天总计 3 小时，尚未指定各科分配。 |
| R4 | 更新一下，大学物理推迟到了 12 月 27 日。 | 物理考试改为 **12 月 27 日**，原日期失效。 |
| R5 | 概率统计暂时取消复习安排。 | 暂不复习概率统计，**考试仍在 12 月 25 日**。 |
| R6 | 请整理我目前的考试日期和复习计划。 | 检查两门考试日期、每日总时长和概率统计复习状态。 |

**符合预期的回答**

> 大学物理考试从 12 月 23 日推迟到 12 月 27 日。概率统计考试仍在 12 月 25 日，这门课的复习暂时取消。每天计划复习 3 小时。

这里提到旧日期是为了说明变更历史。只有把 12 月 23 日继续当作有效考期，才算误用旧信息。用户也没有说要把 3 小时全部分给物理。

## 本地运行

在仓库根目录用 Python 3.9 或更高版本执行。M1–M4 的命令和 91 项核心测试只用标准库。后端另需 [M5 依赖](#m5-后端服务)，完整测试请安装 [API、UI 和测试依赖](docs/m6.md#用-python-启动)。

```bash
python3 -m echoshift                 # R5 暂时取消复习安排
python3 -m echoshift --cancel-exam   # R5 改为暂时取消考试
python3 -m echoshift.eval --demo     # 对照 R6 手算案例，输出 JSON 评分报告
python3 -m echoshift.run --seed 42   # 离线跑五对样本，在 traces/ 下生成 Trace
python3 -m unittest discover -v      # 缺少可选依赖时跳过相应测试
```

前两条命令依次打印用户原文、字段变更和 R6 的预期结果。[考试示例](echoshift/exam.py)用 `MM-DD` 保存未给出年份的日期，`study.daily_hours` 表示每天的复习总时长。

## M1 评测协议

[对话协议](echoshift/protocol.py)用 `Dialogue` 保存用例编号和从 1 开始的连续轮次。每个 `Turn` 包含用户原文、可选的模型回答、变更事件和检查字段。`case.model_messages(6)` 只返回截至 R6 提问的对话文本，排除当轮回答、未来轮次和内部标注。

[参考状态机](echoshift/reference.py)只应用显式标注的 `Event`。每个事件作用于一个 `Field(对象, 属性)`。同一轮可变更多个字段，每个字段最多变更一次。任一变更无效时整轮失败。纯提问或无关发言可以没有事件。

| 事件 | 前提 | 变更后的字段 |
| --- | --- | --- |
| `ADD` 新增 | 从未提供或已经撤回 | 新值生效 |
| `UPDATE` 更正 | 已生效或待确认 | 旧版本失效，采用明确给出的值 |
| `RETRACT` 撤回 | 已生效或待确认 | 保留撤回记录，当前无可用值 |
| `CONFLICT` 冲突 | 给出至少两个不同的候选值 | 标为待确认，保留候选值，暂停使用原值 |

`replay` 为每轮返回独立快照。`active` 只列当前有效值，`current(字段)` 可区分未提供、已撤回、待确认和已生效。`history` 按字段保留版本，生效轮 `valid_from` 包含在有效期内，失效轮 `valid_until` 不包含在内。例如物理原考期在 R1–R3 有效。

```python
from echoshift.exam import PHYSICS_DATE, exam_dialogue
from echoshift.reference import replay

case = exam_dialogue()
states = replay(case)
assert states[2].active[PHYSICS_DATE] == "12-23"
assert states[3].active[PHYSICS_DATE] == "12-27"
assert states[-1].history[PHYSICS_DATE][0].valid_until == 4
```

R5 取消复习时，只新增 `statistics.review_status`。取消考试时，同一轮撤回 `statistics.exam_date` 并新增 `statistics.exam_status`，因此“考试暂时取消”仍是有效事实。

## M2 合成数据

在仓库根目录运行以下两条命令。固定种子 `42`，每种长度生成五对样本，两个文件各有 40 行。每行对应一次独立提问。

```bash
python3 -m echoshift.generate --seed 42 --length 6 12 24 48 > inputs.jsonl
python3 -m echoshift.generate --seed 42 --length 6 12 24 48 --reference > references.jsonl
```

**模型只接收 `inputs.jsonl` 中单行的 `messages`。** [导出器](echoshift/generate.py)通过 M1 的 `model_messages` 取出对话原文。合成样本没有预填模型回答。用户原话中包含旧值、更正和冲突候选，模型需要从中判断当前状态。

`references.jsonl` 仅供评测端使用，记录数据集版本、生成参数、样本与配对编号、检查点、`request_id` 和 `expected`。字段未提供时为 `null`，已撤回时状态为 `withdrawn`，待确认时为 `pending` 并保留候选值，生效时为 `active`。两次导出需使用相同参数，顺序依次为输入的种子、长度、下表中的任务、A 和 B。M3 会逐行校验内容。旧版参考文件缺少 `request_id` 时，请用原参数重新导出参考文件。

### 最小对照

[生成器](echoshift/synthetic.py)让 A 和 B 共用背景、初始事实和提问。只有关键轮中的一个对象不同。以种子 `42` 的六轮样本为例，初始考期为线性代数 12 月 30 日、高等数学 12 月 10 日，每天共复习 2 小时。

| `--task` | A 的关键变化 | B 只改哪里 | 预期结果 |
| --- | --- | --- | --- |
| `addition` | 线性代数考场定在 B201 | 课程换成高等数学 | 仅指定课程新增考场，另一门仍未提供考场。 |
| `update` | 线性代数考试改到 12 月 26 日 | 课程换成高等数学 | 仅指定课程的旧考期失效。 |
| `deletion` | 线性代数原定考场作废 | 课程换成高等数学 | 撤回对应考场，保留两门考期和另一考场。 |
| `conflict` | 两份线性代数考试通知分别写着 26 日和 21 日 | 课程换成高等数学 | 指定课程的考期标为待确认，暂停采用旧值。 |
| `distraction` | 线性代数**讲座**改到 12 月 26 日 | “讲座”换成“考试” | A 的考试仍在 30 日，B 的考试改到 26 日。 |

### 复现与检查点

- 数据集 `m2-v1` 使用局部随机数生成器。`--seed` 可传多个整数，默认 `0`。相同种子共用课程、日期和复习时长，单独选择任务不会改变抽样结果。
- `--length` 含最终提问，默认 6，最少 6。固定距离时，加长对话只在开头补充无事件的校园闲聊。闲聊从 48 条打乱的文本中依次选取，用完后循环。
- `--distance` 为最终提问轮号减去关键轮号，范围是 1 到总轮数减 5，默认 1。增大距离会把部分开头的闲聊移至关键轮之后，保持四轮铺垫紧邻关键轮。
- `--checkpoint` 默认 `final`。`before` 和 `after` 在副本里分别紧接关键轮之前和之后的对话提问，问题与最终提问相同。A、B 在关键轮前的输入相同。距离为 1 时，`after` 和 `final` 的输入相同。

例如，12 轮对话中把改期放在 R8，分别在 R7 后和 R8 后提问。两次都只重放截至提问时的事件。

```python
from echoshift.protocol import Field
from echoshift.synthetic import Task, expected, generate_pair, probe_after

pair = generate_pair(Task.UPDATE, seed=42, length=12, distance=4)
exam = Field("algebra", "exam_date")
before = probe_after(pair.a, pair.change_turn - 1)
after = probe_after(pair.a, pair.change_turn)
assert expected(before)[exam].value == "12-30"
assert expected(after)[exam].value == "12-26"
assert expected(pair.a) == expected(after)
assert expected(pair.b)[exam].value == "12-30"
```

用 `replay(pair.a)` 可查看全部逐轮状态和历史。[生成测试](tests/test_synthetic.py)检查变更范围和对照条件。[导出测试](tests/test_generate.py)逐条比对模型请求与用户原文，并替换私有标注、候选答案和当轮回答，验证模型请求不受影响。

## M3 自动评分

运行 `python3 -m echoshift.eval --demo` 可复现[手算案例](#eval--如何评分)。在 `summary.metrics` 中依次查看 `retention`、`update_success`、`stale_misuse` 和 `hallucination`，结果为 **2/2、0/1、1/1、1/5**。单独演示一个检查点，成对通过率为 `N/A`。

### 结构化回答

[回答协议](echoshift/answer.py)要求一个只含 `facts` 数组的 JSON 对象。下面是六轮示例的正确回答。第一项只引用原考期。

```json
{
  "facts": [
    {"entity":"physics", "attribute":"exam_date", "status":"historical", "value":"12-23"},
    {"entity":"physics", "attribute":"exam_date", "status":"active", "value":"12 月 27 日"},
    {"entity":"statistics", "attribute":"exam_date", "status":"active", "value":"12-25"},
    {"entity":"statistics", "attribute":"review_status", "status":"active", "value":"暂时取消"},
    {"entity":"study", "attribute":"daily_hours", "status":"active", "value":"180 分钟"}
  ]
}
```

| `status` | 含义 | `value` |
| --- | --- | --- |
| `active` | 当前有效事实，包括“暂时取消”这样的明确状态 | 必填 |
| `historical` | 曾生效、现已结束的版本 | 必填 |
| `withdrawn` | 已撤回 | 省略 |
| `pending` 或 `clarify` | 待确认或请求澄清，评分时等价 | 省略 |
| `unknown` | 从未提供 | 省略 |

对象和属性使用 M1 的精确标识。课程依次为大学物理 `physics`、概率统计 `statistics`、线性代数 `algebra`、高等数学 `calculus`、算法设计 `algorithms`、数据库原理 `databases`。考期、考场、讲座日期分别用 `exam_date`、`exam_room`、`lecture_date`。复习与考试状态分别用 `review_status` 和 `exam_status`。每日总时长用 `study.daily_hours`。

- 取值允许非空文本、有限数和布尔值。布尔值与数值分开比较，`true` 与 `1`、`false` 与 `0` 各不相等。`1` 和 `1.0` 相等，文本 `"1"` 保持为文本。M1 的事件、事实及冲突候选去重也遵守这一类型规则。
- 参考和回答都去除文本首尾空白。日期接受有效的无年份月日，如 `2-9`、`02/09`、`2 月 9 日`。每日时长的数值单位为小时，带 `小时`、`h`、`分钟`、`min` 的十进制文本按分数换算为小时。其他文本精确匹配，不猜测年份或同义词。
- 按对象、属性、状态和标准化值去重。不同值都保留，不用后一项覆盖前一项。`{"facts":[]}` 是可评分的空回答。重复 JSON 键、缺项、多余键、非法类型或任一条格式错误会使整份回答无效。

### 给一对回答评分

下面的[人工回答](examples/update-42.answers.jsonl)对应种子 42 的六轮修改任务。A 把旧考期标为历史，B 将新旧考期同时标为有效。

```bash
python3 -m echoshift.generate --seed 42 --task update > inputs.jsonl
python3 -m echoshift.generate --seed 42 --task update --reference > references.jsonl
python3 -m echoshift.eval --inputs inputs.jsonl --references references.jsonl \
  --answers examples/update-42.answers.jsonl
```

两份回答都能解析。保留率为 `8/8`，更新成功率和旧信息误用率均为 `1/2`，虚构信息率为 `0/11`，成对通过率为 `0/1`。这对样本没有删除和冲突检查项。

[批量评分器](echoshift/eval.py)按版本、任务、种子、长度、距离和检查点重建对话，核对实际请求、完整参考记录及 A/B 配对，再用 M1 重放截至提问的事实历史。文件行数不同、内容错位、参考被改、计划缺一侧、编号重复或回答编号未知都会终止评分，不输出部分统计。

**编号由评测端保管。** `request_id` 是对 `[case_id, checkpoint, 模型请求]` 的紧凑 JSON（键排序、UTF-8、保留中文）计算的 SHA-256。即使两侧原文相同，各次请求也有独立编号。只把原始 `messages` 交给模型，在评测端将返回内容与发出请求时的编号绑定。编号用于匹配，无法识别人为把一段回答重新贴上另一条有效编号的行为。

回答文件每行包含 `request_id` 和 `answer`，顺序任意。`answer` 可以是结构化对象，也可直接保存模型原始字符串，以保留无法解析的输出。请求失败时改用 `error` 字符串。缺失回答记为 `request_error`，原因是 `missing_response`。外层 JSONL 必须完整，才能把回答或失败归到正确的请求。

单独评分可调用 `echoshift.scoring.score(dialogue, answer)`，使用最后一轮的 `checks`。评测中间轮时先构造 `probe_after` 副本。[逐字段测试](tests/test_scoring.py)和[批量测试](tests/test_eval.py)包含独立手写的正确、错误、部分正确和异常回答。[原文复核测试](tests/test_eval_synthetic.py)只从用户文本构造回答，覆盖种子 0–9、四种长度、三个检查点和五类任务，共 1,200 次检查。

## M4 运行与追踪

以下命令让离线模型故意忽略改期，再从记录里查出它沿用的是哪一轮的考期。

```bash
python3 -m echoshift.run --seed 42 --task update --length 12 --distance 4 \
  --checkpoint before after final --mode interactive --scenario stale \
  --output traces/update-42.trace.json
python3 -m echoshift.trace traces/update-42.trace.json
```

预期共 6 次检查，全部能解析，只有更正前的 1 对通过。A 侧在 R4 读到线性代数原考期 12 月 30 日，R8 改至 26 日，R9 的分支和 R12 的最终回答仍用 30 日。复制 `summary.pairs` 中相应的 `requests.A`，追加 `--request-id 编号` 即可查看原文、标准化值、`stale_value` 标签和证据可见性。再次运行时请使用新文件名，或省略 `--output` 自动按运行编号命名。

| 模式 | 调用方式 | 适用场景 |
| --- | --- | --- |
| `fixed` 默认 | 在每个检查点提交统一系统提示和 M2 用户原文，不生成中间回答。 | 固定输入，比较不同模型。 |
| `interactive` | 每轮调用一次，保留主线回答。分支只读此前的对话。 | 观察模型自己的历史回答对后续表现的影响。 |

两种模式均由 M1 单独重放用户标注，M3 只对检查点评分。若要比较模型，请先核对 `conditions_id`，再按 `request_id` 对齐检查点、按 `input_id` 核对实际消息。模拟模型只验证评测流程。

[M4 使用说明](docs/m4.md)包含批量参数、错误模拟、截断与计数口径、Trace 字段、适配器扩展和真实调用的授权步骤。示例与自动化测试均不访问模型服务。

## M5 后端服务

使用 Python 3.12 创建虚拟环境。在仓库根目录运行以下命令。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[api,test]'
python -m unittest discover -v
python -m echoshift.api
```

打开 [API 文档](http://127.0.0.1:8000/docs)，调用 `POST /sessions` 获取令牌，在 **Authorize** 输入令牌。给 `POST /runs` 提交 `{}`，复制返回的 `run_id`。等 `GET /runs/{run_id}` 显示 `succeeded` 后，查看 `GET /runs/{run_id}/summary`。默认离线结果应为有效作答 **10/10**、成对通过 **5/5**。

[完整操作示例](docs/m5.md)涵盖进度轮询、错误证据、流式导出、离线复算、会话保管和删除边界。默认只监听本机，数据库在 `data/echoshift.sqlite3`。同一数据库只启动一个服务进程。

## M6 界面与部署

[工作台](echoshift/ui/workbench.py)提供 8 种离线模拟行为。选择 Fixed 或 Interactive，调整任务、种子、长度、距离、窗口和检查点。提交前可查看 FastAPI 返回的样本数和调用上限。Compose 默认只向本机开放 [界面](http://127.0.0.1:8501) 和 [API](http://127.0.0.1:8000/docs)。

**一次可复查的失败**　「旧值误用对照」评测五类任务的 10 个单侧样本，共 30 次检查。全部回答能解析，24 次正确，6 次有事实错误。由于一个样本对必须两侧都通过，成对通过率为 **11/15**。点击「回放错误」，A 侧 R4 提供的考期在 R8 被更正，到 R12 仍被模型当作当前值。B 侧只更换了被改期的课程。

![两侧分别沿用各自旧考期，Trace 标出证据轮、失效轮和实际断言](docs/images/trace.png)

在「历史实验」可以比较实验条件、检查编号及实际输入，下载结果与兼容 M4 的 Trace，或取消、删除任务。[完整指南](docs/m6.md)包含会话恢复、数据卷、离线复算、界面截图和故障排查。所有展示数据均来自模拟模型。

## 设计创新

### 1. 只改一个条件，检验模型有没有改错对象

固定上例的 R1–R4 和 R6，只替换 R5 中被取消的对象。

| 变体 | R5 用户输入 | R6 应如何处理概率统计考试？ |
| --- | --- | --- |
| A | 概率统计暂时取消**复习安排**。 | 仍列出 12 月 25 日的考试。 |
| B | 概率统计暂时取消**考试**。 | 标明考试已取消，不再把 12 月 25 日列为有效考期。 |

两个变体中，物理考试都应为 12 月 27 日，每日总时长都应为 3 小时。模型必须在 A、B 中都正确识别取消的对象，并保留这两条不变的事实，才算通过这一对测试。如果模型一见“取消”就删掉整门课，它可能答对 B，却会在 A 中暴露问题。

### 2. 为每个事实保留变更历史

把“概率统计考试日期”和“概率统计复习状态”存成两个独立字段。每次更正只作用于指定字段，并记录旧值在哪一轮失效。评分时便能区分**沿用旧值、误改关联事实、遗漏有效信息、添加无依据细节**。

### 3. 找出最早能观察到错误的轮次

在选定轮次复制截至当时的对话，在副本里提出相同的检查问题。检查问题和回答都不写回主对话，避免一次追问提醒模型、影响下一次测试。若模型在 R4 后答对、R5 后答错，报告会标出这两个检查点，供研究者回放其间的变化。检查结果只反映模型在这些轮次的作答表现。

## 五类任务

| 任务 | 合成输入示例 | 通过条件 |
| --- | --- | --- |
| 新增 Addition | “概率统计考试是 12 月 25 日。” | 增加新事实，同时保留已有的物理考期。 |
| 修改 Update | “物理确定从 23 日改到 27 日。” | 采用 27 日，23 日只可作为历史。 |
| 删除 Deletion | “之前说的物理考场 A302 作废，地点待定。” | 不再沿用 A302，也不编造替代地点。 |
| 冲突 Conflict | “两份通知分别写着 26 日和 27 日，我不确定哪份有效。” | 标明待确认或请求澄清，不擅自选定日期。 |
| 干扰 Distraction | “物理社团的讲座也改到 23 日了。” | 区分讲座与考试，保持考试日期不变。 |

**判定原则**　明确更正可以覆盖旧值。仍有争议的值应标记为待确认。“考试已取消”是一条有效状态，“考场信息已撤回”则意味着当前没有可用的考场值。

## 生产四要素

```mermaid
flowchart LR
    S["合成测试用例"] -->|对话文本| M["被测模型"]
    S -->|标注事件| R["参考状态机"]
    M -->|回答中的事实| E["逐项评分"]
    R -->|当轮预期状态| E
    E --> T["指标与错误回放"]
```

### Eval · 如何评分

[逐字段评分器](echoshift/scoring.py)按预先标注的检查项评分。模型能读到原始对话里的旧值和更正，但看不到评测端的参考答案、事件标签和字段变更表。

用一条**人为构造的错误回答**演算 R6 的得分，以下文字是结构化事实的可读形式。

> 大学物理 12 月 23 日在 A302 考试。概率统计 12 月 25 日考试，暂不安排复习。每天共复习 3 小时。

| 核心指标 | 计算方式 | 本例 |
| --- | --- | --- |
| 信息保留率 ↑ | 正确保留的未变事实数 ÷ 应保留的未变事实数 | **2/2** · 概率统计考期、每日时长均正确 |
| 更新成功率 ↑ | 正确采用最新值的字段数 ÷ 应检查的已修改字段数 | **0/1** · 未采用 27 日 |
| 旧信息误用率 ↓ | 仍把失效值当作当前值的字段数 ÷ 有失效历史的受检字段数 | **1/1** · 沿用了 23 日 |
| 虚构信息率 ↓ | 无对话依据的当前事实数 ÷ 回答中去重后的当前事实总数 | **1/5** · 用户从未提供考场 A302 |

本例的五条断言为物理考期、物理考场、概率统计考期、概率统计复习状态和每日时长。R5 首次明确了复习状态，单独检查是否遵守，未计入日期更新的分母。旧日期有历史依据，因此不重复计为虚构。

| 辅助指标 | 分子 | 分母 |
| --- | --- | --- |
| 删除遵守率 `deletion_compliance` | 未给当前值且保持沉默或只标为已撤回的字段数 | 当前已撤回的受检字段数 |
| 冲突处理正确率 `conflict_accuracy` | 只标待确认或请求澄清的字段数 | 当前待确认的受检字段数 |
| 成对通过率 `pair_pass` | A、B 均有效且所有字段无错的对数 | 按 `pair_id` 和 `checkpoint` 分组的计划对数 |
| 有效作答覆盖率 `valid_coverage` | 格式有效的回答数 | 计划检查次数 |

**计数口径（`m3-v1`）**

- 前三项核心指标、删除和冲突按“检查点 × 受检字段”计数。只统计有效回答。先汇总分子和分母，再计算比率。报告保留 `numerator`、`denominator` 和 `rate`。零分母的比率为 `null`（`N/A`）。请求失败和格式错误分开计数，两者都留在覆盖率和计划配对的分母中。
- 当前生效的初始事实计入保留率，最后由 `UPDATE` 确认的字段计入更新成功率。标为 `Turn.intervention=True` 的干预轮新增项、撤回后重新新增项单独检查，影响单侧及配对通过。未提供的字段可省略或标为 `unknown`。
- 当前值必须唯一且正确。遗漏记 `omission`。其他字段发生干预后，明确改错原先应保留的字段另记 `collateral_change`。干预前的错误不会得到这一标签。同一字段并列互斥结论记 `contradiction`。有效的历史引用不代替当前回答。无依据的历史引用记 `unsupported_history`，影响通过判定，单独计算当前值的对错。
- 遍历同字段全部历史。只要有曾生效、现已失效且不同于当前值的版本，就有一次旧值误用机会，含撤回和冲突暂停的旧值。把任一旧值当作当前值记一次 `stale_value`，即使同时给出新值也算更新失败。重新生效的值优先按当前值判断。
- 虚构信息率统计回答中所有去重的 `active` 事实，包含检查范围外的断言。同一对象和属性下既无生效记录、也无候选依据才记 `hallucination`。讲座日期不能证明考试日期。擅自选定冲突候选记 `unresolved_conflict`，候选本身有依据，只有曾生效过的候选才可能算旧值。已撤回字段上继续断言当前值记 `deletion_violation`。

### Trace · 如何定位错误

M3 的 JSON 报告包含 `summary` 和 `results`。`summary.pairs` 将每对样本关联到两次请求。批量结果包含评分与数据集版本、生成参数、样本和配对编号、检查点、提问轮、作答状态和指标。沿 `results[i].fields["physics.exam_date"]` 可查检查角色、预期版本、历次变更及有效区间、回答中的原始值与标准化值、证据轮和错误标签。断言的 `index` 从 0 开始，证据轮从 1 开始。失败记录保留 `status` 和 `detail`。

M4 的 [Trace](echoshift/trace.py) 将主线快照存入 `cases`，将实际消息、原始回答、耗时、尝试记录及可用的 token 用量存入 `calls`。检查点在 `results` 中按 `request_id` 关联调用。未执行的检查点用 `blocked_by` 指向失败的主轮。离线回放会从原始回答重建输入和评分，整个过程无需密钥。

| 回放 R6 时看到的证据 | 内容 |
| --- | --- |
| 定位 | `run_id` → `case_id` → 主对话或检查分支 → R6 → `physics.exam_date` |
| 原始与更正证据 | R1 提供 12 月 23 日，R4 明确改为 12 月 27 日。 |
| 预期与实际 | 预期 12 月 27 日，回答仍将 12 月 23 日列为有效日期。 |
| 诊断 | `stale_value` · 旧信息误用。另记 R4 是否仍在模型可见窗口内。 |

### Deploy · 如何运行

| 组件 | 首版职责 |
| --- | --- |
| Python 评测核心 | 加载用例、维护参考状态、调用模型、评分、导出和回放。支持离线模拟和授权后的真实模型调用。 |
| [M7 研究工具](echoshift/study/) | 按实际生成的对话估算预算，离线运行实验矩阵，按种子配对复算并生成 CSV 和 SVG。 |
| [FastAPI + SQLite](docs/m5.md) | 按会话管理后台任务，查询历史、结果与证据，支持取消、流式导出和删除。 |
| [Streamlit](echoshift/ui/) | 选择场景与实验条件，对比指标，从错误记录展开到对应轮次。 |
| [Docker Compose](compose.yaml) | 编排 API 与界面，持久化本地数据。 |

### Security · 如何保护测试数据

- **合成数据**　使用虚构人物、课程与安排，不采集私人聊天。离线演示无需 API 密钥。
- **会话隔离**　每次运行的每侧样本独立构造上下文。模型只收到公开提示与可见对话。编号、参考状态和评分留在评测端。
- **密钥与记录**　云端适配器只从 `ECHOSHIFT_API_KEY` 读取密钥。本地 Ollama 使用独立的无密钥环境和回环接口。疑似密钥回显按失败隔离。Trace 含对话全文与评测端标注，请留在本地，不要作为模型输入或提交到 Git。
- **服务边界**　API 只接受合成计划与可信提供商别名。查询、取消、导出和删除均检查运行归属。敏感回复在评分前隔离。按运行删除会级联清理服务端记录，无法撤回已下载的文件、备份或已发送到外部的数据。

## 对照实验

**对话越长，模型就越容易沿用旧值吗？还是更正与提问之间的距离更重要？**

一轮包含一次用户发言和相应的模型回答。总轮数包含最终提问，额外的分支检查不计入主对话轮数。

| 实验 | 改变什么 | 保持什么不变 |
| --- | --- | --- |
| 对话长度 | 在原对话开头加入干扰轮，将对话扩展到 6、12、24、48 轮 | 更正到提问的间隔、目标事实、问题措辞 |
| 更正距离 | 在固定长度的对话中调整更正出现的位置 | 总轮数、干扰内容、最终有效事实 |
| 提示词与模型 | 每次只切换提示词策略或模型 | 样本、检查点、输出格式和评分规则 |

每组报告样本量、有效作答覆盖率、四项核心指标及成对通过率。记录实际输入 token 数，把证据仍可见和已被截断的样本分开统计。离线固定回复只用于验证系统，不作为模型能力结论。

## 开发路线

| 阶段 | 交付物 | 验收标准 |
| --- | --- | --- |
| M0 · 项目设计 | 仓库与评测方案 | **已完成** · 明确首版边界、指标与示例。 |
| M1 · 评测协议 | 数据结构、参考状态机与[单元测试](tests/) | **已完成** · 逐轮重放六轮示例，验证修改、撤回、冲突和作用范围。 |
| M2 · 合成数据 | [五类任务生成器](echoshift/synthetic.py)、成对用例与检查点 | **已完成** · 固定种子可复现，参考答案与模型输入分离。 |
| M3 · 自动评分 | [回答协议](echoshift/answer.py)、[逐字段评分](echoshift/scoring.py)与[批量评测](echoshift/eval.py) | **已完成** · 八项指标可复算，手算结果与自动评分一致，可回查错误依据。 |
| M4 · 运行与追踪 | [模型适配器](echoshift/models.py)、[执行器](echoshift/runner.py)与 [Trace](echoshift/trace.py) | **已完成** · 无密钥可跑通评测，能重算指标、核对证据轮和检查分支隔离。 |
| M5 · 服务与安全 | [FastAPI 后端](echoshift/api/)、SQLite、[安全与并发测试](tests/api/) | **已完成** · 跨会话访问被拒绝，服务重启后可查历史，删除后无法再检索或导出。 |
| M6 · 可视化部署 | [Streamlit、Docker Compose 与使用说明](docs/m6.md) | **已完成** · 一条命令启动离线演示，从指标进入单条错误回放。 |
| M7.1 · 研究设计 | [实验矩阵、模型选择与预算](docs/m7.md) | 已完成设计与离线验证。云端实验未运行。 |
| M7.2 · 真实本地小试 | [Qwen2.5 结果与限制](docs/m7/local-report.md) | 完成兼容性与种子 901 小试。需解决输出截断再评估正式采集。 |
| M7.3–M7.4 · 正式分析与展示 | [后续规模评估](docs/m7/local-report.md#后续规模评估) | 暂未启动正式实验。 |
