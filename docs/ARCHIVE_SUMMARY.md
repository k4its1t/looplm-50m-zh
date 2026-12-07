# LoopLM-C (52.3M) 本地离线训练封存档案

> **架构**：LoopLM-C（`52,307,712` 参数，`8,192` 词表 BPE，`context=512`，`1 Prelude + 4×4 Core (R=4) + 1 Coda = 18` 有效层）
> **运行环境**：Apple M2 / 8 GiB 统一内存，MLX 纯离线沙盒

---

## 一、封存保留的 3 个最终检查点

| 模型版本 | 说明 | 检查点路径 | `model.safetensors` SHA-256 |
| --- | --- | --- | --- |
| **`C300M-zh-SFT` (`step-00000219`)** | 3 亿混训底座 + 简中助手 SFT（简繁均衡、`C³` 最高） | [runs/C300M-zh-SFT/checkpoints/step-00000219](runs/C300M-zh-SFT/checkpoints/step-00000219) | `2356e171e8cdf67eb0f8a9620ba38c795785a3a3d9d4ff5a50a7e40f5a911daf` |
| **`C500M-zh-pure` (`step-00006104`)** | 5 亿 token 底座（后 2 亿为纯简体中文 FP16 混合精度续训） | [runs/C500M-zh-pure/checkpoints/step-00006104](runs/C500M-zh-pure/checkpoints/step-00006104) | `3a958f7b29a9680a0d0095287894abafed1d2191f7c291676a5fafc4d9175ac9` |
| **`C500M-zh-pure-SFT` (`step-00000200`)** | 5 亿纯简体底座 + 简中助手 SFT（纯简体 PPL 最低，已设为默认） | [runs/C500M-zh-pure-SFT/checkpoints/step-00000200](runs/C500M-zh-pure-SFT/checkpoints/step-00000200) | `b0f054f08d06119b7ea207027435d574815dcdf2076ae94d8dd87e5c526bd467` |

---

## 二、全周期核心 Benchmark 汇总（Dev 统一口径）

| 阶段 / 模型 | 累计 Token | 纯简体网页 PPL ↓ | 纯简体维基 PPL ↓ | 原混繁 Dev 综合 PPL ↓ | 年份提取 (32题) ↑ | ChID (692空) ↑ | C³ (256题) ↑ | 写作 Sampled 停止率 / 复读率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `C100M` | 100M | — | — | 12.13 | — | 12.0% (83) | 32.8% (84) | — |
| `C200M-enriched` | 200M | 51.72 *(全网页)* | 18.20 *(含繁)* | 10.29 | 81.3% (26) | 11.7% (81) | 35.9% (92) | — |
| `C300M-zh` (底座) | 300M | 31.59 *(全网页)* | 17.99 *(含繁)* | **10.11** | 81.3% (26) | **15.8% (109)** | 35.9% (92) | 85.9% / 9.4% |
| `C300M-zh-SFT` (`s219`) | 300M + SFT | 28.91 *(纯简)* | 18.61 *(纯简)* | 10.47 | **87.5% (28)** | 13.3% (92) | **37.9% (97)** | **96.9% / 0.0%** |
| `C500M-zh-pure` (底座) | 500M *(纯简)* | **21.58** *(纯简)* | 14.47 *(纯简)* | 39.98 *(繁体遗忘)* | 75.0% (24) | — | — | 78.1% / 9.4% |
| `C500M-zh-pure-SFT` (`s200`) | 500M + SFT | **22.09** *(纯简)* | **14.40** *(纯简)* | 41.58 *(繁体遗忘)* | 84.4% (27) | 13.6% (94) | 35.9% (92) | 简体 **88.2% / 2.0%** |

> `C300M-zh` 全量 Held-out Test（[round3-final-report.json](evaluations/round3-final-report.json)）：语言建模 PPL `11.60`（Next-token 准确率 `53.15%`）、CLUE ChID `14.43%`（23,209 空）、CLUE C³ `35.79%`（3,892 题）、LoopBench 核心 `4.50%`（4,000 题）。

---

## 三、本地纯离线推理 / 对话命令

### 1. 启动 500M 纯简体中文助手版（`C500M-zh-pure-SFT`）
```bash
"python3" \
  "./tools/chat.py" \
  --run "./runs/C500M-zh-pure-SFT"
```

### 2. 启动 300M 简繁均衡助手版（`C300M-zh-SFT`）
```bash
"python3" \
  "./tools/chat.py" \
  --run "./runs/C300M-zh-SFT"
```

*(支持单条测试 `--prompt "..."`、调整 `--temp` / `--top-p` / `--rep-penalty` 或 `--greedy`。)*
