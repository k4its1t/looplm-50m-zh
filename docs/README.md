# LoopLM C 离线训练

本机 Apple M2、8 GiB 统一内存已经通过 Metal 和离线检查。训练包带有锁定的本地安装包和已分词的 **1 亿预训练目标 token**。续训配对数据与评测数据保存在同级目录。可以关闭 Wi-Fi 再执行，启动器会通过 macOS 沙盒禁用进程网络。[训练数据说明](./LoopLM-data/README.md) · [离线核验记录](./offline-verification.json)

## 1. 启动 C 基模

打开 macOS 终端并执行以下命令。

```bash
cd .
bash run.sh check && caffeinate -i bash run.sh train
```

`check` 应显示 `"network_denied": true`、`"metal": "Apple M2"` 和 `"pretrain_tokens": 100000000`。它会核验原始训练与评测输入、蒸馏文件、打包后的 token 流和 Metal 可用性。启动器默认使用本机现有的 Codex arm64 CPython 3.12，也支持将 `LOOPLM_PYTHON` 设成其他本机 arm64 CPython 3.12 的绝对路径。虚拟环境首次创建时从 `wheels/` 安装哈希锁定的依赖。

默认训练 52,307,712 参数的 C，使用 FP32、R=4、上下文 512、微批 1、梯度累积 64，从随机初始化开始。AdamW 峰值学习率为 `3e-4`，前 2% token 线性预热，之后余弦衰减。每次完整更新最多计入 32,768 个有效目标 token，末尾的填充值不计入损失。语料由中文通用、数学逻辑、代码、中文问答和合成推理组成，比例为 60%、15%、10%、10%、5%。[打包清单](./packed-C100M/manifest.json)

日志每步报告目标 token、损失、吞吐和 MLX 峰值。`runs/C100M/` 中保留第 0 步、每 100 步以及结束时的检查点，默认配方的最后一个是 `step-00003052`。正式训练与三个分支的检查点合计预计约占 24 GiB。短测的单步耗时为 24.1 秒，MLX 峰值 2,632 MiB。若长跑维持 1,000–1,200 token/s，再计入停顿与保存，基模可暂按约 29–35 小时安排，最终以本机长跑日志为准。

按一次 `Ctrl+C` 后等终端显示检查点和停止提示，再用原命令加 `--resume` 继续。续跑会恢复权重、AdamW 状态、学习率进度和分域 token 游标。想先实测约 40 步的持续吞吐，可把第一次的 `train` 改成 `train --stop-at-step 40`，之后同样用 `--resume`。

```bash
caffeinate -i bash run.sh train --resume
```

## 2. 从同一基模做续训对照

C 达到 `100,000,000/100,000,000 tok` 并保存后，顺序运行三个分支。每个分支都从同一份 C 权重开始，重建 AdamW，使用 `2e-4` 峰值学习率和 **100 万个目标 token**。现有 Gemma 结果已在本地，续训只读取已打包文件。

```bash
base=runs/C100M/checkpoints/step-00003052
for branch in D0 D1 D2; do
  caffeinate -i bash run.sh distill --base "$base" --branch "$branch" || break
done
```

| 分支 | 训练内容 |
| --- | --- |
| D0 | 100 万目标 token，全部来自预留语料 |
| D1 | 同一组 1,000 道题的程序答案，共 94,790 个对话目标 token，其余取自预留语料 |
| D2 | 这组题经验证的 Gemma 答案，共 120,295 个对话目标 token，其余取自预留语料 |

D1、D2 各读完整对话一遍，按全对话的下一 token 计算损失。对话长度不同，因此两个分支的预留语料用量也不同。这 1,000 道合成题的 ID 在预训练和预留语料打包时已排除。分支保存到 `runs/C100M-D0`、`runs/C100M-D1`、`runs/C100M-D2`。中断后先续跑当前分支，再启动剩余分支。以下以 D2 为例。[Gemma 蒸馏数据说明](./distillation/README.md)

```bash
caffeinate -i bash run.sh distill --branch D2 --resume
```

## 3. 先比较 dev，再评测选定模型

用同一套 dev 评测基模和三个分支，比较 LoopBench 的总分及长度和格式外推，同时查看语言建模与中文阅读分数。每次评测将 `summary.json` 和逐题 `predictions.jsonl` 写到相应运行目录的 `evaluations/` 下。

```bash
for candidate in C100M C100M-D0 C100M-D1 C100M-D2; do
  caffeinate -i bash run.sh evaluate --run "runs/$candidate" --split dev --suite core || break
done
```

下方以 D2 为例，将 `runs/C100M-D2` 换成你根据 dev 选定的运行目录，再跑最终 test。

```bash
caffeinate -i bash run.sh evaluate --run runs/C100M-D2 --split test --suite all
```

`core` 包含语言建模的 NLL、PPL、BPB、下一 token 准确率，LoopBench 核心四项，以及 ChID 和 C³。`all` 另外运行 LoopBench 扩展四项和本地公开评测。ChID 使用同组候选全局匹配，ChID 与 C³ 的测试使用有答案的 CLUE 1.0。PIQA、HellaSwag、WinoGrande XL 使用本地带标签的公开验证集。`--limit 1` 可快速核验评测入口，ChID 按组限量，LoopBench 按任务限量。`--run` 可指定运行目录或某个具体检查点，重新评测同一配置可用 `--output` 指定新的目录。

## 第二轮从 1 亿续到 2 亿 token

第二轮从 C 基模的 `step-00003052` 载入权重和 AdamW 状态，写入 `runs/C200M/`。第二轮日志和检查点独立从第 0 步计数，实际 AdamW 步数承接首轮第 3,052 步。继续使用 FP32、R=4、上下文 512 和梯度累积 64。学习率从首轮末尾的 `3e-5` 开始，前 2% token 线性过渡到本轮峰值 `1e-4`，再余弦衰减到 `1e-5`。按首轮实测吞吐可先按约 22 小时安排。

第二轮已经打包 **1 亿新增目标 token**，域配比仍为 60%、15%、10%、10%、5%。各域逐字节复核了首轮的 1 亿训练目标和 100 万分支预留目标的位置，然后从其后取新增数据。检查输出应显示 `network_denied: true` 和 `previous_targets_excluded: 101000000`。[第二轮数据清单](./packed-C200M-round2/manifest.json) · [续训验证](./round2-verification.json)

```bash
cd .
bash run.sh check --pack packed-C200M-round2 && caffeinate -i bash run.sh continue
```

需要暂停时按一次 `Ctrl+C`，等终端确认检查点已保存，再运行以下命令。默认每 100 步留一个检查点，本轮结束时预计再次保存 `step-00003052`，属于第二轮运行目录。

```bash
caffeinate -i bash run.sh continue --resume
```

如需重建第二轮数据包，`bash run.sh prepare-next` 会从现有首轮数据包和冻结语料重建并核对。完成后用 dev 比较 `C200M` 和 `C100M`，最终 `test` 用来验证定稿的权重。

### 使用补充语料启动第二轮

为补强数学和推理，推荐用 `packed-C200M-enriched`。它在原有数学和合成推理的配额内使用约 500 万补充目标 token，第二轮总训练量仍为 1 亿。这版写入 `runs/C200M-enriched/`。[补充语料说明](<WORKSPACE>/outputs/LoopLM-corpus-supplement/README.md)

```bash
cd .
bash run.sh check --pack packed-C200M-enriched && \
  caffeinate -i bash run.sh continue --pack packed-C200M-enriched --run runs/C200M-enriched
```

补充版中断后，用同一个数据包和运行目录继续。

```bash
caffeinate -i bash run.sh continue --pack packed-C200M-enriched --run runs/C200M-enriched --resume
```

需要用本地候选语料重建时，运行 `bash run.sh prepare-enriched`。该命令会复核训练样本和分词器的哈希。

## 回答监督式微调（SFT）

SFT 将题目作为上下文，只对助手回答及结束符计算损失。D1 和 D2 使用整段对话的下一 token 损失。这个 SFT 小试针对按题目要求作答、输出格式和数学推理，结果应和同一个起始权重在 dev 上比较。[回答监督方法](https://huggingface.co/docs/trl/sft_trainer)

本地试验包有 **6,000 条题答对、137,475 个受监督的回答目标 token**。其中包括 2,000 道复算过的数学应用题，以及加法、多跳、状态追踪、查表各 1,000 道程序验答题。样本从补充语料未被 `packed-C200M-enriched` 选中的部分抽取，复现其选样哈希后检查了零交集。默认使用 C 的 FP32 全参数、R=4，重新建立 AdamW，以峰值 `3e-5` 跑一遍，累计每 16 条更新一次，最长上下文 512。[样本清单](./packed-SFT-pilot/manifest.json) · [小试核验](./sft-verification.json)

现在可在 C100M 上做独立试验，默认写入 `runs/C100M-SFT`。

```bash
cd .
bash run.sh check --pack packed-SFT-pilot && caffeinate -i bash run.sh sft
```

如果第二轮完成后 C200M-enriched 在 dev 上适合做底座，可指定它继续做 SFT。

```bash
caffeinate -i bash run.sh sft --base runs/C200M-enriched --run runs/C200M-enriched-SFT
```

可按一次 `Ctrl+C` 等保存后续跑。使用自定义运行目录时，续跑命令带同一个 `--run`。

```bash
caffeinate -i bash run.sh sft --resume
```

下面是 C100M 小试的配对评测。`lm-loopbench` 运行完整语言建模和 LoopBench 核心 dev，可对比 PPL、答对题数、长度外推和格式外推。评测第二轮版本时，将目录换成对应的起始运行和 SFT 运行。最终 test 用于验证定稿权重。

```bash
bash run.sh evaluate --run runs/C100M --split dev --suite lm-loopbench
bash run.sh evaluate --run runs/C100M-SFT --split dev --suite lm-loopbench
```

如需从本地语料重建试验包，运行 `bash run.sh prepare-sft`。

## 离线验证与重建

已在禁用网络的沙盒中完成依赖冷安装、数据打包、断点续跑、三个小样续训分支和 dev/test 评测小样。正式 C 首轮完成了 1 亿 token，三个正式对照分支也均已完成。首轮打包筛查命中了 317 个候选文档中的留出集规范化文本片段，语义重述的覆盖情况未知。[首轮 dev 对比](./evaluations/dev-C100M-comparison/summary.json)

原始语料与分词器在同级 `LoopLM-data/`，已验证的 Gemma 答案在同级 `LoopLM-Gemma-distillation/`。如需重建数据包，使用 `bash run.sh prepare`，其读取这两个本地目录并把结果写进 `packed-C100M/`。已有数据包时，该命令会核验其哈希并安全退出。
