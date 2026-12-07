# LoopLM C 最后一轮预训练

两套配比都从 `C200M-enriched` 的第 3052 步检查点续训，继承权重和 AdamW 状态。每套训练包包含 1 亿目标 token，跑满后累计达到 3 亿。两套配比共用各域语料和数据顺序，沿用 8,192 词表、512 上下文、R4 和 64 次梯度累积。

| 目标 token | 中文优先 `zh` | 原配比 `control` |
| --- | ---: | ---: |
| 清洗后的新中文网页正文 | 6,000 万 | 4,800 万 |
| 此前未使用的中文维基 | 1,500 万 | 1,200 万 |
| 中文问答 | 1,000 万 | 1,000 万 |
| 数学逻辑 | 800 万 | 1,500 万 |
| 代码 | 500 万 | 1,000 万 |
| 合成推理 | 200 万 | 500 万 |

学习率从 `1e-5` 开始，在前 2% 的目标 token 内升到 `5e-5`，随后按完整 1 亿 token 的余弦日程降到 `5e-6`。

## 依次执行两次试跑

```bash
cd '.'
bash round3.sh check
bash round3.sh pilot zh
bash round3.sh pilot control
```

每次试跑在第 300 步保存检查点，消耗 9,830,400 个目标 token。按第二轮的实测吞吐，每次约 2 小时 15 分。中断时按一次 `Ctrl+C` 并等待检查点写完，再执行同一条 `pilot` 命令从最近的检查点继续。

## 用开发集比较第 300 步

```bash
bash round3.sh score zh 300
bash round3.sh score control 300
```

优先比较站点留出的中文网页 PPL，同时查看原语言建模 dev 的中文、数学、代码分项。固定题含 32 道年份提取题、32 道摘要题和 32 道改写题。年份提取用四个候选答案评分，摘要和改写按题号查看两套匿名化输出，检查事实覆盖、表述准确性和通顺度。完整训练相对基线的中文网页 PPL 下降约 3% 可作为参考，试跑阶段结合各项变化选择配比。

## 从胜出配比的第 300 步续训

下面以 `zh` 胜出为例。`control` 胜出时将后续命令中的 `zh` 换成 `control`。

```bash
bash round3.sh resume zh 1000
bash round3.sh score zh 1000
bash round3.sh resume zh 2000
bash round3.sh score zh 2000
bash round3.sh resume zh
bash round3.sh score zh 3052
```

也可以在两次试跑评分后直接运行 `bash round3.sh resume zh`。两次试跑加上胜出配比的剩余步数，预计合计约 25 小时训练，评测另计。完整运行每 100 步保留一个检查点。

比较开发集后，先冻结要交付的检查点，再运行原留出测试。下面以 `zh` 的第 3052 步为例。

```bash
bash run.sh evaluate --run runs/C300M-zh/checkpoints/step-00003052 --split test --suite core
```

中文开发集的站点、筛选和文件校验记录见[数据清单](./round3-data/manifest.json)。配比和续训校验见[离线验证](./round3-verification.json)。第二轮权重在新开发集上的分数见[基线报告](./evaluations/round3-baseline-C200M/summary.json)。
