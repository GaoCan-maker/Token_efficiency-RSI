# 实验运行说明

## 预览

进入已准备好任务的实验目录，通过 `python -m rsi` 调用。内置模拟环境使用 10 道合成任务与固定的模拟响应，只检验控制流程。模拟数字不能用作论文结果。

```bash
python -m rsi ours --run ours-r1
python -m rsi meta --run meta-r1
python -m rsi ahe --run ahe-r1
python -m rsi audit --run ours-r1
python -m rsi assess --run ours-r1 --split terminal100
python -m rsi assess --run ours-r1 --split deep113
```

服务器已准备好 `./he evolve` 入口时，用它替换上面的 `python -m rsi` 即可。所有预览均不访问模型和任务。旧的手工执行入口不参与自动搜索。

## 密钥加载

只有真实模型调用的客户端需要密钥。预览和模拟均跳过加载。主机端按以下顺序选择密钥来源。

1. 当前进程中的 `DEEPSEEK_API_KEY`。
2. 若设置 `RSI_DEEPSEEK_ENV_FILE`，从该变量指向的文件读取。
3. 若未指定文件，默认读取 `~/.config/token-efficiency-rsi/deepseek.env`，可将该路径软链接到已有的私有文件。

文件内使用单行 `DEEPSEEK_API_KEY=值`，允许引号和 export 前缀。执行器仅读取这一项，不执行文件中的命令，不展开变量。密钥仅供宿主机向官方接口发送请求，不写入配置、账本或候选代码。检查文件权限，并避免将密钥文件放入 Git 仓库。

## 正式实验参数

- 三种方法统一开启思考模式，强度为 `high`。搜索期间只统计实际 Token 用量，不设置总量上限。密钥配置好后，正式进化只需在预览命令中加 `--execute`。旧命令如果仍带 `--budget` 会直接报错，避免忽略使用者设定的花费限制。
- `--rounds` 默认 10，允许指定 1 至 10 做短流程测试。Meta-Harness 的 H0 单独计算，后续跑 10 轮。AHE 在第 1 轮测 H0，后续最多测试 9 个新版本。自研方法的 H0 单独计算，之后最多 10 轮，可因连续没有改进而提前停止。候选提案无效也占一次尝试。预览中的 `initial_counts_as_round` 表示 H0 是否计入轮次，`max_candidates` 给出实际的提案次数上限。
- 主实验和消融实验均为每道搜索题执行两次。抽测、补测和误拒检查都按题选择，每题保留两份独立记录，续跑时只执行缺少的次数。只有两条基线保留了 `--repeats 1` 供额外诊断。独立测试固定每题一次。
- 每次独立重复都用新 `--run`，默认抽样种子为 42，可用 `--seed` 指定。运行 ID 不可在不同配置间复用。
- 真实搜索和测试分开启动。只有独立测试 `assess` 和误拒检查 `audit` 仍需同时指定 `--execute --budget 正整数`，用于限制这两项独立开销。所有方法定版后再评估。测试只读取该次进化的冻结版本，对指定测试集全量跑一次。未跑完的测试不能报告完整成功率。
- 误拒检查只能在搜索完成后进行。`audit` 复用父版本和候选抽测的两次执行记录，只补跑未抽到的题，每题两次。按全测平均通过率是否超过原父版本判断误拒。在 `runs/audit/<run>/audit.json` 记录结果和额外用量，误拒比例的分母是所有被提前淘汰的候选。结果不回传给提案模型。审计和独立测试分别设置预算。

## 共享镜像和自动清理

在同一台服务器、同一实验根目录下启动三个方法，镜像复用会自动生效。两组终端任务使用本地 Dockerfile。执行器根据环境目录内容、文件权限和锁定的基础镜像 ID 选择 `rsi-terminal` 镜像。首次使用时进程间加锁构建，其他进程等待并复用。每次做题都有独立的新容器和可写层，上一份答案不会传给下一次。DeepSWE 继续使用原有的离线执行和独立判分方式。

每次结束后，执行器清理本次任务创建的容器、网络、临时卷和任务暂存目录。如果进程被强制终止，下次初始化执行器或启动任务时会重试清理。目录锁保护仍在运行的任务。只回收带有本项目执行记录和对应标签的资源，不做全局清理。基础镜像、共享镜像、构建缓存、轨迹和实验结果会保留，仍会占用磁盘。不要在任务运行期间手动移除 `.tmp/rsi-docker` 下的锁和标记。

## 目录与恢复

搜索在 `runs/evolution/<run>/`，模拟在 `runs/demo/<run>/`，测试在 `runs/evaluation/<run>/<split>/`。正式运行不要将这些目录共享给提案模型。

| 文件 | 内容 |
|---|---|
| config.json | 固定配置和源码、题集、初始版本的校验值 |
| versions/ | 提案、父版本、代码差异、代码快照 |
| plans/ | 每题两次的成本、成功次数分布、得分变化的二阶矩、抽样权重和入选结果 |
| frontier_val.json、evolution_summary.json | Meta-Harness 的逐题最优版本、整体最优版本和候选记录 |
| analysis/ | AHE 的证据、改动预测和逐项判定 |
| results/ | 每次尝试的 Harbor 结果、代码行、交互轨迹和逐题收据 |
| state.json | 已完成轮次、已验证的版本、当前版和上次换版时的累计用量 |
| ledger.sqlite、usage.json | 分阶段统计输入、输出、缓存命中和推理用量。推理用量已计入输出，未获得完整明细时 reasoning 为 null |
| frozen/、final.json | 最终版、停止原因、实际轮数 rounds 和候选尝试次数 candidate_rounds |

使用同一配置与代码重新启动，会复用已确认模型响应和有效任务收据。若容器启动、判题或任务执行异常，检查对应尝试目录，确认问题解决后用 `--retry-invalid` 重试。已发生的 API 成本保留。若请求发出后没有可确认的 usage，程序挂起，避免自动重复付费。保留该次记录并先核对服务商账单。

## 三个数据集

搜索使用 [Terminal-Bench 2.1](https://github.com/harbor-framework/terminal-bench-2-1) 的 89 题。终端测试使用 [ModularRSI](https://huggingface.co/datasets/IQuestLab/ModularRSI_2000_Instances) 自建子集。880 道 pool 中剔除 645 道依赖无法访问镜像仓库的题和 1 道自定义 Compose 题，按固定种子在余下 234 道中选取 100 道。跨任务测试使用 [DeepSWE v1.1](https://github.com/datacurve-ai/deep-swe) 的 113 题。终端环境按随题 Dockerfile 构建，DeepSWE 在断网容器执行并用新容器判分。数据和镜像由实验环境独立提供。

模拟测试不依赖这些外部数据。Docker 联调用 `tests/smoke.py` 检查两种判题模式，`tests/integration.py` 让三种策略分别改动同一份真实 Terminus-2 的模板并再次判分。两者都只在自建小题上运行，不需要真实 API 密钥。
