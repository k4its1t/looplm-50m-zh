# LoopLM C 的 Gemma 蒸馏语料

这套语料供 C 基模预训练完成后的续训使用。两组各有 1,000 条，按 `id` 逐条对应，其中加法、多跳、状态追踪、查表各 250 条。题目来自上一阶段冻结的 LoopBench 训练拆分。[原始数据包](../LoopLM-data/README.md)

| 文件 | 用途 |
| --- | --- |
| [D1 程序答案](D1-program-answers.jsonl) | 程序复算的最终答案 |
| [D2 Gemma 蒸馏](D2-gemma-verified.jsonl) | 经复算的教师步骤和最终答案，步骤用简短中文呈现 |
| [清单](manifest.json) | 冻结语料、模型、运行时、采样种子、各类试跑结果和输出 SHA-256 |
| [核验记录](verification.json) | 逐条回查教师日志、开发与测试拆分互斥、学生分词长度 |

两组共用 `prompt` 和 `answer` 字段。`completion` 是学生应学习的回复，`text` 已按 LoopLM 对话标记拼接，可用于继续预训练。只监督助手回复时可使用 `prompt` 和 `completion` 建掩码。D2 的回复更长，分支比较时按有效训练 token 匹配预算。保留 `original_question` 供答题格式复核。

## 教师步骤如何取得

多跳与查表由 Gemma 一次返回证据和答案。大部分算术与状态追踪由 Gemma 逐步请求计算，每次只给当前表达式，程序复算通过后才把该步结果用于下一步。D2 的 `teacher.step_responses` 保留这些表达式和实际模型回复。其 `teacher.content` 将通过核验的步骤组装为简短记录，便于机器读入。`completion` 将核验值转写成中文解释。

推理在本机使用官方 Gemma 4 E2B IT QAT Q4_0 文本权重。模型和 llama.cpp 的固定版本与摘要都在清单内。程序逐条核对最终答案和步骤，只保留通过的训练题。此配对支持观察添加正确步骤监督的收益。[Gemma 权重](https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf) · [llama.cpp 运行时](https://github.com/ggml-org/llama.cpp/releases/tag/b12870)

## 重跑与验证

生成脚本 `generate.py` 默认连接本机 `http://127.0.0.1:18238`，老师的模型别名为 `looplm-gemma-teacher`。工作区中的 `work/looplm_gemma/serve.py` 含已实测的启动设置。生成日志保存在 `work/looplm_gemma/run/attempts.jsonl`，续跑会跳过已经合格的题目。`verify.py` 使用原数据包的 SentencePiece 词表，核对所有发布记录及输入长度。
