# Qwen-AgentWorld — 本地研究 & 实测

> **Qwen-AgentWorld** 是阿里 Qwen 团队在 2026-06-24 开源的**原生语言世界模型 (Native Language World Model)**。
> 详细研究见 [`RESEARCH.md`](RESEARCH.md)。

## 目录结构

```
.
├── RESEARCH.md                          # 详细研究调查报告
├── Qwen-AgentWorld/                     # 克隆的官方仓库
│   ├── README.md                        # 上游 README
│   ├── eval/                            # 官方评估脚本 (eval.py)
│   ├── prompts/                         # 7 个域的世界模型系统提示词
│   ├── assets/                          # 论文配图
│   ├── AgentWorldBench/                 # 完整评估数据集 (~246 MB, 2170 样本)
│   ├── AgentWorldBench_small/           # 抽样小数据集 (21 样本)
│   └── results/                         # 评估结果
│       ├── predictions.jsonl            # 8 个样本的世界模型预测
│       └── judged.jsonl                 # 加了启发式 Judge 评分的结果
├── run_demo.py                          # 本地 LWM 推理演示脚本
├── run_heuristic_judge.py               # 启发式 Judge 脚本
└── multi_turn_demo.py                   # 多轮世界模型演示脚本
```

## 本地实测结果（4 域 × 2 样本 = 8 样本）

由于本机是 **Spacemit RISC-V** 平台（无 GPU、Python 3.14、无 PyTorch），
35B-A3B 模型无法本地运行。改用本地已有的 `Qwen2.5-1.5B-Instruct-Q4_K_M` (1.1 GB GGUF) 通过 `llama-server` 作为演示世界模型。

| 域 | Format | Factuality | Consistency | Realism | Quality | **total_score** |
|----|-------:|-----------:|------------:|--------:|--------:|----------------:|
| Android (2) | 0.00 | 0.00 | 0.00 | 37.50 | 62.50 | 20.00 |
| OS (2) | 25.00 | 37.50 | 37.50 | 50.00 | 50.00 | 40.00 |
| Terminal (2) | **50.00** | 25.00 | **50.00** | **87.50** | 50.00 | **52.50** |
| Web (2) | 37.50 | 25.00 | 25.00 | 75.00 | **75.00** | 47.50 |
| **Overall** | | | | | | **40.00** |

- 评分采用 `eval.py` 官方的 `(raw-1)/4*100` 归一化。
- 1.5B 通用模型**没经过 LWM 训练**，结果明显低于论文里的 35B-A3B (56.39) 和 397B-A17B (58.71)。
- Terminal 域表现最好 — LWM 指令格式与 1.5B 的 SFT 数据较匹配。
- Web 域 realism 高（输出 yaml 格式与 web accessibility tree 接近）。

> **不要把这个分数当成 baseline**。这是用通用 1.5B 模型 + 启发式 judge 的"端到端 pipeline 通畅性"测试。论文里 35B-A3B 的分数需要真正部署 Qwen-AgentWorld 模型 + 真实 LLM Judge。

## 如何重跑

### 1. 准备：启动 llama-server（已预装）

```bash
# 假设你已有 Qwen2.5 GGUF 模型
/home/bianbu/llama.cpp/build/bin/llama-server \
    -m /home/bianbu/models/qwen2.5-1.5b-instruct-q4_k_m.gguf \
    --host 127.0.0.1 --port 8000 \
    -c 8192 -t 4 -b 512 -ub 256 --parallel 1
```

### 2. 下载 AgentWorldBench（如未下载）

```bash
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/AgentWorldBench', repo_type='dataset', local_dir='./Qwen-AgentWorld/AgentWorldBench')
"
```

### 3. 跑推理

```bash
cd /home/bianbu/aiws/news/Qwen-AgentWorld
python3 run_demo.py --per-task 2 --max-tokens 512
```

### 4. 跑启发式 judge

```bash
python3 run_heuristic_judge.py \
    --predictions Qwen-AgentWorld/results/predictions.jsonl \
    --output Qwen-AgentWorld/results/judged.jsonl
```

### 5. 多轮世界模型演示

```bash
python3 multi_turn_demo.py
```

## 用真实 Qwen-AgentWorld-35B-A3B 的方式（需 GPU）

```bash
# 下载模型 (需要 HF token，模型 ~70 GB)
huggingface-cli download Qwen/Qwen-AgentWorld-35B-A3B

# 启动 vLLM 服务（必须加 --language-model-only）
vllm serve Qwen/Qwen-AgentWorld-35B-A3B \
    --port 8000 --tensor-parallel-size 4 \
    --max-model-len 262144 --reasoning-parser qwen3 \
    --language-model-only --trust-remote-code

# 跑完整评估（需要 OpenAI API key 做 LLM judge）
cd Qwen-AgentWorld/eval
python3 eval.py infer --data-dir ../AgentWorldBench \
    --model-base-url http://localhost:8000/v1 \
    --model-name Qwen/Qwen-AgentWorld-35B-A3B \
    --output-dir ./results

python3 eval.py judge --predictions ./results/predictions.jsonl \
    --judge-base-url https://api.openai.com/v1 \
    --judge-model gpt-5.2-2025-12-11 \
    --output-dir ./results

python3 eval.py score --predictions ./results/judged.jsonl
```

## 关键发现

1. **`system_str` 长度差异巨大**：android/os/web/terminal < 1K tokens；
   search 8K、swe 38K、mcp **42K** tokens。这是各域 few-shot 示例的差异。
2. **`current_prompt` 与 `system_str` 互补**：当 system_str 短时，current_prompt 会带大量屏幕状态（如 android 的整个 accessibility tree）；反之亦然。
3. **解析器非常健壮**：能处理嵌套/未闭合的 `<think>` 标签、多种 JSON 格式、损坏的 JSON。
4. **1.5B 通用模型已经能"像"世界模型** — 至少在 Terminal 域能保持格式与基本状态，
   说明世界建模能力部分可由通用指令遵循 + 上下文学习得到，**专用训练**才能拿到
   56+ 的高分。
