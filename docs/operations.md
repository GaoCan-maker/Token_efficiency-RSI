# 实验运行说明

## 预览

进入已准备好任务的实验目录，通过 `python -m rsi` 调用。内置模拟环境使用 10 道合成任务与固定的模拟响应，只检验控制流程。模拟数字不能用作论文结果。

```bash
python -m rsi ours --run ours-r1
python -m rsi assess --run ours-r1 --split terminal100
python -m rsi assess --run ours-r1 --split deep113
```

## 正式实验参数

- 搜索的最大候选轮数用 `--rounds` 指定，默认 10，H0 不占用候选轮数。
- `--budget` 指定本次运行可用的输入与输出 Token 总量，计入产生候选、预测、拆批调用、失败响应和实际执行。输入预留使用 UTF-8 字节数和消息开销，属于保守估算，不能替代平台账单硬上限。
- 每次独立重复都用新 `--run`，默认抽样种子为 42，可用 `--seed` 指定。运行 ID 不可在不同配置间复用。
- 真实搜索和测试分开启动。要实际运行，必须给各自的命令加 `--execute --budget 正整数`。所有方法定版后再评估。测试只读取该次进化的冻结版本，对指定测试集全量跑一次。未跑完的测试不能报告完整成功率。

## 目录与恢复

搜索在 `runs/evolution/<run>/`，模拟在 `runs/demo/<run>/`，测试在 `runs/evaluation/<run>/<split>/`。正式运行不要将这些目录共享给提案模型。

| 文件 | 内容 |
|---|---|
| config.json | 固定配置和源码、题集、初始版本的校验值 |
| versions/ | 提案、父版本、代码差异、代码快照 |
| plans/ | 每道题的预计开销、翻转概率、纳入概率、最终抽样 |
| results/ | 每次尝试的 Harbor 结果、代码行、交互轨迹和逐题收据 |
| state.json | 已完成轮次、已验证的版本、当前版和上次换版时的累计用量 |
| ledger.sqlite、usage.json | 按请求记录的原始用量与分阶段汇总 |
| frozen/、final.json | 固定的最终版本和搜索结果 |

使用同一配置与代码重新启动，会复用已确认模型响应和有效任务收据。若容器启动、判题或任务执行异常，检查对应尝试目录，确认问题解决后用 `--retry-invalid` 重试。已发生的 API 成本保留。若请求发出后没有可确认的 usage，程序挂起，避免自动重复付费。保留该次记录并先核对服务商账单。

## 三个数据集

搜索使用 [Terminal-Bench 2.1](https://github.com/harbor-framework/terminal-bench-2-1) 的 89 题。终端测试使用 [ModularRSI](https://huggingface.co/datasets/IQuestLab/ModularRSI_2000_Instances) 自建子集。880 道 pool 中剔除 645 道依赖无法访问镜像仓库的题和 1 道自定义 Compose 题，按固定种子在余下 234 道中选取 100 道。跨任务测试使用 [DeepSWE v1.1](https://github.com/datacurve-ai/deep-swe) 的 113 题。终端环境按随题 Dockerfile 构建，DeepSWE 在断网容器执行并用新容器判分。数据和镜像由实验环境独立提供。

模拟测试不依赖这些外部数据。Docker 联调使用 `tests/smoke.py` 和已准备好的合成夹具，不需要真实 API 密钥。
