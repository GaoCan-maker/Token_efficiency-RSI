# Token-efficient harness evolution

从同一份 Terminus-2 出发，研究能否减少进化中的 Token 消耗，同时保留未见任务上的性能。自研方法、Meta-Harness、AHE 共用 Harbor 执行器、DeepSeek 官方接口和用量记录。仓库不含密钥、基准题目、参考答案、运行日志或实验成绩。

## 先用模拟题运行

在 Linux 上使用 Python 3.12。以下命令只用标准库和本地模拟响应，不调用模型，不运行基准测试。

```bash
python -m unittest discover -s tests -v
python -m rsi ours --run demo-01 --demo
python -m rsi meta --run demo-meta --rounds 3 --demo
python -m rsi ahe --run demo-ahe --rounds 3 --demo
python -m rsi ours --run plan-01
```

最后一条只显示配置。真实执行必须显式指定 `--execute` 和 `--budget`，并在当前会话提供 `DEEPSEEK_API_KEY`。不要把密钥写进源码、命令行参数或版本库。

## 三种自动进化流程

| 命令 | 从哪一版改 | 怎么测新版 | 下一轮怎么选，最后交哪一版 |
|---|---|---|---|
| [ours](rsi/search.py) | 当前正式版 | 先抽测，估计能多做对题才补齐，单题一次 | 全测后严格提升才替换，最后交当前正式版 |
| [meta](rsi/baselines.py) | 可搜索所有已全测的版本，任选父版本，可借用其他版本的做法 | 每版全测，默认每题两次 | 保留全部候选、逐题最高分和总分最高版，最后交总分最高的单一版本 |
| [ahe](rsi/baselines.py) | 最新版，附逐题诊断和上轮改动报告 | 每版全测，默认每题两次，核对每项改动预测的修复和退步 | 沿最新版修改，是否回滚由下一轮提案模型决定，最后交历史最高分版本 |

基线按公开流程适配。三种方法统一每轮提出一个候选，可包含多处修改。基线可用 `--repeats 1` 做相同重复次数的对照。AHE 的 Agent Debugger 只部分开源，这里用 DeepSeek 读取轨迹摘录并给出诊断。详见 [实现差异和对照测试](docs/baselines.md)。

## 自研方法的一轮

1. H0 在 89 道 Terminal-Bench 2.1 搜索题上各执行一次。保存结果、轨迹、实际执行的代码行和 Token。初始全测用量记作 C₀。
2. 提案模型只可读取当前版的代码、逐题结果和轨迹。允许在这些材料中查找字符串、分段读取，并对现有 Python 文件和提示词做多处修改。每轮只生成一个候选。上一轮失败时额外传入简短的拒绝记录。
3. 另开上下文，默认每 8 道题将短记录和同一份代码差异交给 DeepSeek，预测本次修改导致成败翻转的概率 q。实测前每题成绩变化按零计。
4. 令 wᵢ = √(max(qᵢ, 0.01) / max(cᵢ, 1))。二分求乘数 λ，使 πᵢ = clip(λwᵢ, 0.1, 1) 对应的预期执行开销为当前全测成本的 40%。各题独立抽签，实际花费随抽样和执行变化。
5. 对抽中题计算 Σ(新成绩 − 旧成绩) / πᵢ。估计净增为正才补齐其余题。空样本直接全测。已全测时只比较真实成绩。只有完整通过数严格增加，才把候选替换为当前版。抽测有误拒风险。
6. 自上次换版以来累计用量达到 2C₀ 时停止。总预算或最大轮数先到也会停止。只冻结完整评测过的版本，评估集独立计费。

`full` 关闭抽测和停滞早停，`random` 等概率 40% 抽题，`no-stop` 关闭停滞早停。搜索冻结后，`audit` 只补测被筛掉版本的剩余题，单独统计漏掉的好版本和额外费用。`assess` 只用冻结版本跑独立测试集。估分思路参考 [Active Statistical Inference](https://proceedings.mlr.press/v235/zrnic24a.html)。

## 运行环境

真实运行从预先准备好的实验根目录启动，项目目录需在 PYTHONPATH 中。依赖见 pyproject.toml。服务器需要 Linux x86_64、Docker Compose、独立 Python 3.12 虚拟环境、已缓存的基础镜像及 Harbor 本地格式的任务。运行 `python -m infra.bootstrap` 可从指定版本 Harbor 提取 H0 和 tmux。评测器读取工作目录里的以下文件。

- `harnesses/H0/agent_impl` 与 `locks/seed.json` 固定初始代码。
- `manifests/{tb89,terminal100,deep113}.json` 各含 split 和 tasks 数组。每个任务含 id、path、sha256。锁文件 `locks/splits.json` 记录三份清单的文件哈希，任务目录哈希算法见 `rsi/storage.py`。
- `locks/base-images.json` 固定 Docker 镜像，`locks/tmux-linux-amd64.tar.gz`、`cache/uv/` 和 `.tmp/` 供容器准备及判题使用。详见 [运行说明](docs/operations.md)。

统一执行、预测和提案调用 [DeepSeek 官方平台](https://api-docs.deepseek.com/) 的 `deepseek-flash`。固定非思考模式，单次最多 8192 个生成 Token。输入包含缓存命中量。用官方返回的输入加输出记账，缓存命中量仅单列。每次调用前预留输入和输出空间，接近预算时可能提前停止。实际用量以 API 响应为准。

候选在断网的单独 Docker 容器中执行。宿主只转发纯文本模型请求和当前任务环境中的命令。真实轨迹和 API 返回值保存在私有运行目录，不能提交到仓库。请使用独立的实验服务器。容器隔离不能保证任意不受信任程序的安全性。
