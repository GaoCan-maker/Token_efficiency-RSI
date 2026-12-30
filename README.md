# Token-efficient harness evolution

从同一份 Terminus-2 出发，研究能否减少进化中的 Token 消耗，同时保留未见任务上的性能。自研方法、Meta-Harness、AHE 共用 Harbor 执行器和用量记录。仓库不含密钥、基准题目、参考答案、运行日志或实验成绩。

## 先用模拟题运行

在 Linux 上使用 Python 3.12。以下命令只用标准库和本地模拟响应，不调用模型，不运行基准测试。

```bash
python -m unittest discover -s tests -v
python -m rsi ours --run demo-01 --demo
python -m rsi meta --run demo-meta --rounds 3 --qwen-executor --demo
python -m rsi ahe --run demo-ahe --rounds 3 --qwen-executor --demo
python -m rsi ours --run plan-01
```

最后一条只显示配置。真实进化需要显式指定 `--execute`。执行器优先读取 `DEEPSEEK_API_KEY`，也支持从[服务器私有文件](docs/operations.md#密钥加载)自动读取。进化按轮数停止，不设总 Token 上限。独立测试和误拒检查仍须另外指定 `--budget`。不要把密钥写进源码、命令行参数或版本库。

## 三种自动进化流程

| 命令 | 从哪一版改 | 怎么测新版 | 下一轮怎么选，最后交哪一版 |
|---|---|---|---|
| [ours](rsi/search.py) | 当前正式版 | 按题抽测，每题执行一次，估计通过率提高才补齐 | 全测后严格提升才替换，最后交当前正式版 |
| [meta](rsi/baselines.py) | 可搜索所有已全测的版本，任选父版本，可借用其他版本的做法 | 每版全测，默认每题两次 | 保留全部候选、逐题最高分和总分最高版，最后交总分最高的单一版本 |
| [ahe](rsi/baselines.py) | 最新版，附逐题诊断和上轮改动报告 | 每版全测，默认每题两次，核对每项改动预测的修复和退步 | 沿最新版修改，是否回滚由下一轮提案模型决定，最后交历史最高分版本 |

三种方法默认使用 10 轮，每次提案只提交一个候选，可包含多处修改。Meta-Harness 在初始版 H0 全测结束后再迭代 10 轮。AHE 的第 1 轮就评测 H0，第 2 至 10 轮最多评测 9 个新版。自研方法在 H0 后最多尝试 10 个候选，满足停滞条件时提前结束。

**双模型基线**使用 `--qwen-executor` 选择 Qwen4-35B-A3B 执行任务，DeepSeek Flash 提案并负责 AHE 诊断。两者均开启思考。每个版本默认每题一次，Meta-Harness 和 AHE 各最多同时执行两题，和自研方法[共享 24 GiB 任务预算](docs/operations.md#并行与记账)。两条基线不带此选项时沿用单模型串行配置，默认每题两次。详见[实现差异和对照测试](docs/baselines.md)。

## 自研方法的一轮

1. `ours` 默认由 Qwen4-35B-A3B 执行任务，DeepSeek Flash 提案并预测。H0 每题执行一次，得分为 0 或 1。初始评测、抽测、补测各最多同时执行两道题。初始全测用量记作 C₀。
2. 提案模型只可读取当前版的代码、逐题结果和轨迹。允许在这些材料中查找字符串、分段读取，并对现有 Python 文件和提示词做多处修改。每轮只生成一个候选。上一轮失败时额外传入简短的拒绝记录。
3. 默认每 8 道题把旧版的执行摘要和代码差异交给 DeepSeek。模型预测新版答错和答对的概率。旧版答错时取新版答对的概率，旧版答对时取新版答错的概率，得到结果发生变化的概率 mᵢ。
4. cᵢ 为旧版在这道题上执行一次的 Token 用量。Ours 采用权重 wᵢ = √max(mᵢ, 0.01) / cᵢ^0.1，每题独立抽签一次。按旧版成本估算，抽测预期开销为全测的 40%。详见[预测、抽样和估分公式](docs/sampling.md)。
5. 每道抽中的题用新版做一次，补测时复用已有成绩。用实测得分差除以各题抽中概率再求和，估计净增为正才补测剩余题。空样本直接全测。全部测完后，只有新版平均通过率严格超过当前版才换版。抽测有误拒风险。
6. 每轮结束后，如果距离上次换版已花费至少 2C₀，仍未找到更好的版本，就提前停止。换版后重新计数。最晚在第 10 轮结束。只冻结完整评测过的版本，评估集独立计费。

`full` 关闭抽测和停滞早停，`random` 等概率 40% 抽题，`no-stop` 关闭停滞早停。搜索冻结后，`audit` 只补测被筛掉版本的剩余题，单独统计漏掉的好版本和额外费用。`assess` 只用冻结版本跑独立测试集。估分思路参考 [Active Statistical Inference](https://proceedings.mlr.press/v235/zrnic24a.html)。

## 运行环境

真实运行从预先准备好的实验根目录启动，项目目录需在 PYTHONPATH 中。依赖见 pyproject.toml。服务器需要 Linux x86_64、Docker Compose、独立 Python 3.12 虚拟环境、已缓存的基础镜像及 Harbor 本地格式的任务。运行 `python -m infra.bootstrap` 可从指定版本 Harbor 提取 H0 和 tmux。评测器读取工作目录里的以下文件。

- `harnesses/H0/agent_impl` 与 `locks/seed.json` 固定初始代码。
- `manifests/{tb89,terminal100,deep113}.json` 各含 split 和 tasks 数组。每个任务含 id、path、sha256。锁文件 `locks/splits.json` 记录三份清单的文件哈希，任务目录哈希算法见 `rsi/storage.py`。
- `locks/base-images.json` 固定 Docker 镜像，`locks/tmux-linux-amd64.tar.gz`、`cache/uv/` 和 `.tmp/` 供容器准备及判题使用。详见 [运行说明](docs/operations.md)。

执行、诊断、预测和提案统一调用 [DeepSeek 官方平台](https://api-docs.deepseek.com/) 的 `deepseek-flash`，开启[思考模式](https://api-docs.deepseek.com/guides/thinking_mode/)，推理强度为 `high`。每次请求最多生成 32,768 Token，包含思考和最终回答。总用量等于平台报告的实际输入加输出，缓存命中已包含在输入中，推理 Token 已包含在输出中。两项明细均单列，避免重复计费。

候选在断网的单独 Docker 容器中执行。宿主只转发纯文本模型请求和当前任务环境中的命令。真实轨迹和 API 返回值保存在私有运行目录，不能提交到仓库。请使用独立的实验服务器。容器隔离不能保证任意不受信任程序的安全性。
