# 两条基线如何接入

目标是比较同一个执行环境里的进化流程。下文的每题两次指单模型默认配置。双模型基线配置 `--qwen-executor` 将执行模型换为 Qwen4-35B-A3B，每个版本默认每题一次，每个方法最多并行两题。提案和 AHE 诊断保留 DeepSeek Flash。不同模型或重复次数的结果应分开报告。这是统一环境下的适配实现。

## 共同设置

所有策略使用 Harbor 0.25.0 的 Terminus-2、同一份锁定的初始代码、同一组搜索任务、相同的判分规则和 DeepSeek 官方接口。三个执行入口都在 [rsi/__main__.py](../rsi/__main__.py)。执行器对生成的版本先做静态检查，再在断网容器里检查入口和初始化。生成的代码只通过固定接口发起模型请求和操作任务容器。

每轮最多提交一版，每版可以对已有 Python 文件和模板做至多 12 处精确替换。提案模型可用 read 和 grep 检索限定目录，每轮最多读取 9 次。解析失败允许纠正两次，所有尝试均计入用量。模型不能通过提案工具访问独立测试集、密钥或任意宿主路径。

每个方法按自己的流程跑 H0，初始开销都计入。三种方法都开启 DeepSeek Flash 的高强度思考，进化均不设总 Token 上限。只从已完整评测的版本里定版。独立测试每题执行一次。

## Meta-Harness

参照 [官方 Terminal-Bench 实现](https://github.com/stanford-iris-lab/meta-harness/tree/58628b7db8421af94e1cb1b23bb743e8451b200b/reference_examples/terminal_bench_2)。

1. 在搜索集上评测 H0。将每个版本的代码、分数、执行轨迹和差异放进提案模型可检索的历史记录。
2. 提案模型可以读多个旧版本、从任一已全测版本开始编辑。提交时指明一个父版本，借用其他版本的做法也要写成相对该父版本的改动。
3. 整套搜索题每题默认做两次。逐题记录最高通过率和对应版本，整体分数用成功次数除以全部尝试次数。相同成绩保留较早的版本。
4. 即使总分退步，新版仍会进入可供下一轮检索的历史。最终交付整体分数最高的一份代码。逐题最佳的拼接成绩不能作为最终版成绩。

按[论文附录 A](https://arxiv.org/html/2603.28052v1#A1) 的 Terminal-Bench 设置，评测完初始版后再运行 10 轮搜索。适配改动包括用 DeepSeek 和受限文件工具实现 Proposer，将 Terminal-Bench 2.0 示例换为 2.1，将每轮候选数固定为一。

## AHE

参照 [公开的 evolve.py](https://github.com/china-qijizhifeng/agentic-harness-engineering/blob/182ea06e578df7b1d503eca537503c1e4c5a8a58/evolve.py) 和 [默认配置](https://github.com/china-qijizhifeng/agentic-harness-engineering/blob/182ea06e578df7b1d503eca537503c1e4c5a8a58/configs/base.yaml)。

1. 评测当前版。每题默认做两次。只要某道题有一次失败，诊断模型就会收到这道题各次执行的关键步骤、错误、代码路径和搜索集判分反馈。全部通过的题直接记下成功。
2. Evolve Agent 获取逐题摘要，可查看详细诊断、当前代码和原始轨迹，也能查历次成绩和改动报告。只允许从当前版改写。报告多个改动时，每项都要对应实际编辑位置，并提前列出预计修好的题和可能退步的题。
3. 把这一版放到完整搜索集上执行。对比前后两版时，任务从至少一次失败变为全部成功才算修复。全部成功变成至少一次失败才算退步。两次中只成功一次的情况保留在明细中。
4. 对照预测分别记录全部命中、部分命中、无效、修复伴随退步或只有退步。多条改动一起测试时，这些判定只能说明预测是否兑现。下一轮由 Evolve Agent 决定保留、修订或撤回，程序不自动拆开回滚。
5. 以各题实测成功率的平均值作为 pass@1。按[论文算法 1 和第 4.2 节](https://arxiv.org/html/2604.25850v5#S4.SS2) 计 10 轮。第 1 轮测 H0，第 2 至 10 轮依次测上一轮提出的版本。第 10 轮评测结束就冻结已测的最高分版本，省去没有下一轮可以验证的额外提案。原仓库可配置的 95% 通过率早停已关闭。

[原项目](https://github.com/china-qijizhifeng/agentic-harness-engineering) 只开放了部分 Agent Debugger。本仓库自行实现诊断提示词和轨迹提取，使用 DeepSeek。执行采用 Docker 和 Terminus-2。未启用原项目的可选多候选模式或子代理。基础设施异常会暂停运行，避免把未判分请求当成算法失败。

## 怎样核对

在已准备好实验目录且项目已加入 PYTHONPATH 的环境运行。CODE 指向本仓库根目录。

```bash
python -m unittest discover -s "$CODE/tests" -v
python "$CODE/tests/compare_upstream.py"
python "$CODE/tests/smoke.py"
python "$CODE/tests/integration.py"
```

- 单元测试只用合成轨迹。对照测试需要将上述两个版本的代码放在 references/meta-harness 和 references/agentic-harness-engineering。脚本先核对源码哈希，只运行相关计算函数。27 组历史成绩用于比较版本排名，729 对前后成绩用于比较改动报告。
- 后两项需要 Docker、已锁定的基础镜像、tmux 资源和 H0。小题位于 tests/fixtures。模拟模型根据新版提示词改变行为，用来检查代码更新、执行、判分、记账和冻结是否真的连通。模拟响应不能用来推断真实模型的效果或开销。
