# 复现 M7.1 与离线演练

真实本地模型使用独立的 [M7.2 复现步骤](local.md#本地复现)和记录目录。

在仓库根目录用 Python 3.12 运行。M7 的标准库 CLI 与 M6 的 Compose 服务相互独立。全量测试还要安装已有 API、UI 与测试依赖。命令均不调用真实模型。

## 1　记录代码版本并核对预算

```bash
git rev-parse HEAD
python3.12 -m venv .venv
source .venv/bin/activate
python -m echoshift.study plan
```

默认按每个 Unicode 字符约 1 token 粗算，`encoding=characters`，无需联网。报告采用分词版。以下命令安装固定版本，首次使用可能联网下载公开词表，分词在本地进行，未上传对话。已有专用虚拟环境时可以复用。

```bash
python -m pip install 'tiktoken==0.12.0'
mkdir -p traces/m7
python -m echoshift.study plan --o200k > traces/m7/budget.json
diff -u docs/m7/budget.json traces/m7/budget.json
```

预期无差异。[配置](../../experiments/m7.json)中的价格按每百万 token 记，顺序是输入、输出。预算文件的 `per_model_by_cell` 为单个快照的最大计划次数及情景用量，`combined` 合计两个快照，`stress_*` 为压力假设。`study_id` 绑定配置、提示正文、模型名及数据和评分协议，不替代 Git 提交号或账单。估算没有扣除上游失败可能节省的调用。

## 2　运行、恢复与复算

```bash
python -m echoshift.study demo
python -m echoshift.study report demo
diff -u docs/m7/demo.csv traces/m7/demo/counts.csv
diff -u docs/m7/demo.svg traces/m7/demo/figure.svg
```

两次 diff 都应为空。`demo` 只构造 `MockModel`，环境中即使有模型密钥也不会切换。首次执行 264 次模拟调用，102 个 A/B 对，204 次检查。再次执行从同一目录恢复，已有成功、格式失败或请求失败均不重发。`report` 以只读模式打开数据库，从原始观测重建 M4 的输入、历史、判分和校验值，检查全部计划项及 Fixed 两模型输入。缺项、未完成或不一致会中止。结果文件在成功复算后重新生成。请勿将上一次生成的文件当成本次运行结果。

| 产物 | 用途 |
| --- | --- |
| `traces/m7/demo/observations.sqlite3` | 私有，逐调用占位、原始回答或受控失败、版本、耗时、用量及摘要。 |
| `summary.json` | 分条件八指标、证据分组、覆盖率、调用与错误统计、首个失败的种子与侧别、对照差值。 |
| `counts.csv` | 每条件每项一行，含独立种子数、计划检查、分子分母、比率、可用的 95% 区间。空值为未定义或未估计。 |
| `figure.svg` | 五任务汇总及两条单因素曲线。图中标明数据来源，不依赖网络或脚本。 |

`baseline` 是 anchor 和另四个任务的汇总，不能再与子项相加。图里的 `near` 参与两条曲线，`anchor` 同时用于提示比较和距离曲线。每项对照的 `difference` 为右减左的比例差，乘 100 得百分点。`both_pairs_valid` 是两臂 A/B 四份回答均有效的种子数。字段标签按单次检查去重，一个回答可能有多个标签。报告中的服务端版本只分为匹配、缺失、不同，精确返回值留在私有记录。

## 3　回放一例

```bash
python -m echoshift.study export demo mock-stale-v1/anchor/41
```

上一步打印一条本地 `.trace.json` 路径，文件权限为 0600，不会覆盖同名文件。把路径传入 `python -m echoshift.trace`。在 `summary.pairs[0].requests.A` 中找到请求编号，用同一路径加 `--request-id` 和该编号即可检查 `result.fields["algebra.exam_date"]`。这个例子中 R12 的原值在 R16 失效。不要分享原始 Trace 或数据库。

## 4　运行测试

```bash
python -m pip install -e '.[api,ui,test]'
python -m unittest discover -v
```

只验证 M7 时可直接运行 `python -m unittest tests.test_study tests.test_study_stats -v`，无需安装可选依赖或词表。测试核对调用预算、变更提示后的回放、种子聚类、配对方向、零分母、故障恢复与公开文件的一致性。

## 5　数据与费用边界

- **Eval**　保持 M3 分母规则。纯模拟和小试不做推断。正式阶段要求完整配对、输入一致且返回版本已核实。缺少用量保留为 null，不能按免费处理。
- **Trace**　每次请求发送前先提交唯一占位，按任务、调用序号、参数和消息摘要匹配。中断后已提交的主轮重建助手历史。存在未决占位时拒绝继续，须人工核对服务端用量并记录处置。不能承诺跨系统恰好一次。不要通过删库、改目录或改配置绕过保护。完整性校验不能证明来源。
- **Deploy**　`demo` 是 M7 CLI 唯一采集入口。另两阶段的 `report` 与 `export` 只读取已有私有记录。通用采集函数接收外部事先创建的 M4 适配器，不管理金额授权。真实批量启动、服务端费用限制与逐次停机复核留到方案确认后。M5/M6 不开放额外请求参数，也不修改已有服务的中断处理。
- **Security**　实验只使用 M2 合成输入。M5 与 M7 共用响应隔离逻辑，命中敏感规则的回复在进入历史和存储前整条隔离。过滤可能漏检。私有数据放在 Git 忽略的 `traces/`，不上传原始文本、运行库、请求头、环境文件或截图。公开前复核汇总和图表。密钥仅通过受控环境注入，切勿把密钥写在参数、配置、日志、PR 或聊天中。
