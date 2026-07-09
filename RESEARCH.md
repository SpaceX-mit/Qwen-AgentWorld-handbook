# Qwen-AgentWorld 详细研究调查报告

> 仓库地址：<https://github.com/QwenLM/Qwen-AgentWorld>
> 报告地址：<http://arxiv.org/abs/2606.24597> (注：arxiv 编号在 2026 年的时间线上)
> 博客地址：<https://qwen.ai/blog?id=qwen-agentworld>
> HuggingFace 集合：<https://huggingface.co/collections/Qwen/qwen-agentworld>
> ModelScope 集合：<https://modelscope.cn/collections/Qwen/qwen-agentworld>

---

## 1. 项目概览

**Qwen-AgentWorld** 是阿里 Qwen 团队在 2026-06-24 开源的**原生语言世界模型 (Native Language World Model)**，开源资产包含两部分：

| 资产 | 说明 | 链接 |
|------|------|------|
| **Qwen-AgentWorld-35B-A3B** | 语言世界模型 (MoE 架构，总参 35B / 激活 3B，256K 上下文) | <https://huggingface.co/Qwen/Qwen-AgentWorld-35B-A3B> |
| **AgentWorldBench** | 覆盖 7 个域的评估基准 | <https://huggingface.co/datasets/Qwen/AgentWorldBench> |

仓库内只包含：
- `eval/` — 独立评估脚本（`eval.py` + `lwm_eval_utils/`）
- `prompts/` — 7 个域的世界模型系统提示词与裁判系统提示词
- `assets/` — 论文/博客配图
- `README.md` — 完整的使用与性能说明

模型权重和数据集**不在 GitHub 仓库内**，需要从 HuggingFace 或 ModelScope 下载。

---

## 2. 核心思想：什么是"语言世界模型" (LWM)?

传统智能体训练依赖真实环境（浏览器、终端、API、操作系统）进行交互：
- **成本高**：调用真实 API、启动真实终端、产生真实 IO
- **扩展难**：环境多样性受限于能部署的真实环境
- **稳定性差**：环境状态难以精确复现

**语言世界模型** 是一种"**用语言描述环境**"的可微环境模拟器：给定「历史轨迹 + 当前动作」作为输入，用语言模型直接生成「下一个环境观察 (Environment Observation)」作为输出。

Qwen-AgentWorld 论文的关键创新点：
1. **"原生"世界模型** — 世界建模从 CPT (Continual Pre-Training) 阶段就作为训练目标，**不是后置插件**。以往的 LWM 多是 SFT/RL 阶段的副产物。
2. **三阶段训练流水线**：
   - **CPT** — 注入环境知识（10M+ 真实交互轨迹）
   - **SFT** — 激活"下一状态预测"推理能力
   - **RL** — 提升模拟保真度
3. **七大统一域** — MCP、Search、Terminal、SWE、Android、Web、OS，**单一模型同时支持 7 个域**。

### 2.1 输入输出格式

世界模型的输入 (User message)：
```
### Turn 1
**Action:**
```json
[
  {
    "keystrokes": "ls -la /home/user/project/\n",
    "duration": 0.1
  }
]
```
**Environment Observation:**
<... 历史观察 1 ...>

### Turn 2
**Action:**
```json
[ ... 动作 ... ]
```
**Environment Observation:**
<... 历史观察 2 ...>
...
```

世界模型的输出 (Assistant)：
```
**Environment Observation:**
<新预测的观察内容>
```

每个域有专门的「系统提示词」，定义该域的输出规范（见 `prompts/{domain}/system_prompt.txt`）。

### 2.2 与智能体训练的关系

世界模型可作为**智能体的"训练环境"**：
- **Sim RL**：在 LWM 生成的海量合成轨迹上做 RL
- **可控扰动**：通过控制指令注入针对性扰动，发现智能体弱点
- **虚构世界**：在完全虚构的、自我一致的世界里训练，再泛化到真实搜索
- **预训练预热**：单轮、非智能体轨迹上的 LWM RL，可以迁移到多轮、工具调用的智能体任务

---

## 3. 模型细节：Qwen-AgentWorld-35B-A3B

| 项 | 数值 |
|----|------|
| 架构 | MoE (Mixture of Experts) |
| 总参数 | 35B |
| 激活参数 | 3B |
| 上下文长度 | 256K (262144 tokens) |
| 模态 | **仅语言**（模型架构含视觉组件定义，但 checkpoint 不含视觉权重） |
| 许可证 | Apache 2.0 |

部署框架：
- **SGLang**：`--reasoning-parser qwen3`
- **vLLM**：必须加 `--language-model-only` 标志（因为架构定义里包含视觉模块）
- **Transformers**：常规 `AutoModelForCausalLM`

---

## 4. 评估基准 AgentWorldBench

### 4.1 评估对象

**语言世界模型**的"模拟保真度"——预测的"环境观察"与真实观察有多接近。

### 4.2 五大评估维度（每维 1-5 分，最终归一化到 0-100）

| 维度 | 含义 |
|------|------|
| **Format** | 输出格式是否符合域规范 |
| **Factuality** | 事实正确性（命令是否真的产生该输出） |
| **Consistency** | 与历史轨迹的逻辑一致性 |
| **Realism** | 输出是否"看起来像"真实环境 |
| **Quality** | 整体可用性 |

### 4.3 七大域

| 域 | 任务来源 | 评估内容 |
|----|----------|----------|
| **MCP** | 工具调用协议 | 模拟 MCP 工具执行结果 |
| **Search** | WideSearch 等 | 模拟网页搜索与抓取 |
| **Terminal** | TerminalBench | 模拟 Linux 终端 |
| **SWE** | SWE-Bench | 模拟软件工程环境 |
| **Android** | AndroidControl | 模拟 Android UI 状态 |
| **Web** | WebArena | 模拟浏览器状态 |
| **OS** | OSWorld | 模拟桌面无障碍树 |

### 4.4 数据格式

```json
{
    "task": "mcp",
    "id": 145256090131919,
    "prompt": ["### Turn 1\n**Action:**\n```json\n{...}\n```\n..."],
    "response": ["**Environment Observation:**\n{...}"],
    "current_prompt": "### Turn 1\n**Action:**\n...",
    "system_str": "# Role and Objective\n\nYou are a **Tool World Model** ...",
    "turn_idx": 1,
    "total_turns": 5
}
```

注意：`system_str` 字段是样本专属的（每个样本带自己的系统提示词），`prompts/` 目录下的是**参考模板**。

### 4.5 评估流程（三步）

1. **infer**：用世界模型 (Qwen-AgentWorld-35B-A3B) 对所有样本生成预测
2. **judge**：用 LLM Judge (如 GPT-5.2) 对预测结果按 5 维打分
3. **score**：按域汇总分数

---

## 5. 性能对比

> **数据来源**：本节 5.1（主表）和 5.2（应用效果表）均直接转引自 [Qwen-AgentWorld 官方 README](https://github.com/QwenLM/Qwen-AgentWorld)（路径：`Qwen-AgentWorld/README.md` 第 60–135 行）。该 README 进一步指向：
> - 📑 技术报告：<http://arxiv.org/abs/2606.24597>
> - 📖 博客：<https://qwen.ai/blog?id=qwen-agentworld>
>
> 如下两个表是 1:1 抄录，**未做任何数据修改**。引用的目的是方便对比阅读，原文出处以上游为准。

### 5.1 AgentWorldBench（5 维平均归一化 0-100，↑）
>
> *Source: [QwenLM/Qwen-AgentWorld README § Performance](https://github.com/QwenLM/Qwen-AgentWorld#performance)*

| 模型 | MCP | Search | Term. | SWE | Android | Web | OS | **Overall** |
|:------|:---:|:------:|:-----:|:---:|:-------:|:---:|:--:|:-----------:|
| GPT-5.4 | **70.10** | 37.26 | 53.69 | 66.29 | 60.00 | 51.80 | 68.58 | 58.25 |
| Claude Opus 4.8 | 54.93 | 35.14 | **59.18** | 64.10 | 61.50 | **54.66** | 66.62 | 56.59 |
| Claude Opus 4.6 | 69.90 | 29.30 | 57.51 | 64.55 | **61.74** | 51.42 | **70.20** | 57.80 |
| Gemini 3.1 Pro | 59.07 | 30.21 | 52.47 | 59.07 | 61.40 | 52.83 | 66.92 | 54.57 |
| Claude Sonnet 4.6 | 70.00 | 28.79 | 56.98 | 64.52 | 58.03 | 50.78 | 63.17 | 56.04 |
| DeepSeek-V4-Pro | 63.27 | 27.61 | 51.26 | 59.44 | 55.17 | 50.32 | 63.70 | 52.97 |
| GLM-5.1 | 67.60 | 22.46 | 47.32 | 52.07 | 59.10 | 51.50 | 59.13 | 51.31 |
| Kimi K2.6 | 65.23 | 27.48 | 52.54 | 58.77 | 58.93 | 50.20 | 60.80 | 53.42 |
| MiniMax-M2.7 | 55.82 | 27.30 | 41.62 | 37.44 | 52.40 | 50.52 | 57.73 | 46.12 |
| Qwen3.5-35B-A3B | 57.87 | 25.98 | 46.13 | 47.58 | 53.18 | 47.10 | 56.27 | 47.73 |
| Qwen3.5-397B-A17B | 68.31 | 30.81 | 55.30 | 64.44 | 54.90 | 48.55 | 60.85 | 54.74 |
| Qwen3.6-Plus | 55.28 | 21.94 | 50.58 | 59.08 | 57.65 | 50.78 | 60.33 | 50.81 |
| **Qwen-AgentWorld-35B-A3B** | 64.79 | 36.69 | 53.96 | 65.63 | 58.17 | 49.55 | 65.92 | 56.39 |
| **Qwen-AgentWorld-397B-A17B** | 68.24 | **37.82** | 57.73 | **68.49** | 60.20 | 50.98 | 67.89 | **58.71** |

- 397B-A17B 取得最高总体 58.71，**超过 GPT-5.4 (58.25)**。
- 35B-A3B 比同架构 Qwen3.5-35B-A3B（无 LWM 训练）**+8.66**。

### 5.2 应用效果
>
> *Source: [QwenLM/Qwen-AgentWorld README § Applications](https://github.com/QwenLM/Qwen-AgentWorld#applications)*

| 场景 | 提升 |
|------|------|
| **Sim RL on OOD environments** (4k OpenClaw envs) | Claw-Eval +4.3, QwenClawBench +7.1 |
| **Controlled MCP Simulation** | MCPMark +12.3 |
| **Fictional World → Real Search** | WideSearch F1 Item +16.29 (35B), +3.87 (397B) |
| **Agent Foundation (LWM RL transfer)** | 7 个智能体基准平均 +8+，其中 SWE-Bench Pro +5.24 |

---

## 6. 仓库代码结构

```
Qwen-AgentWorld/
├── README.md
├── LICENSE                                  # Apache 2.0
├── assets/                                  # 论文配图
│   ├── logo.png
│   ├── teaser.png
│   ├── bench_results_bar.png
│   ├── bench_overview.png
│   └── group_capybaras_flat.png
├── eval/
│   ├── eval.py                              # 独立评估脚本 (OpenAI 兼容 API)
│   └── lwm_eval_utils/
│       ├── __init__.py                      # 暴露 TASK_CONFIGS, parse_* 等
│       ├── task_configs.py                  # 7 域配置 + 裁判 prompt 模板
│       ├── output_parser.py                 # 模型输出 + 思维链标签解析
│       └── judge_parser.py                  # 裁判输出 JSON 提取 (容错)
└── prompts/
    ├── mcp/{system_prompt.txt, judge_system_prompt.txt}
    ├── search/{system_prompt.txt, judge_system_prompt.txt}
    ├── terminal/{system_prompt.txt, judge_system_prompt.txt}
    ├── swe/{system_prompt.txt, judge_system_prompt.txt}
    ├── android/{system_prompt.txt, judge_system_prompt.txt}
    ├── web/{system_prompt.txt, judge_system_prompt.txt}
    └── os/{system_prompt.txt, judge_system_prompt.txt}
```

### 6.1 `eval/eval.py` 三个子命令

```bash
# 1) 世界模型推理 (生成预测)
python eval.py infer \
    --data-dir ./AgentWorldBench \
    --model-base-url http://localhost:8000/v1 \
    --model-name Qwen/Qwen-AgentWorld-35B-A3B \
    --output-dir ./results

# 2) LLM 裁判打分
python eval.py judge \
    --predictions ./results/predictions.jsonl \
    --judge-base-url https://api.openai.com/v1 \
    --judge-model gpt-5.2-2025-12-11 \
    --output-dir ./results

# 3) 分数聚合
python eval.py score --predictions ./results/judged.jsonl
```

### 6.2 关键设计点

1. **解耦的 OpenAI 兼容 API**：世界模型和裁判都通过 OpenAI 协议调用，可接 vLLM / SGLang / OpenAI / 任何兼容服务。
2. **健壮的输出解析**（`output_parser.py`）：
   - 处理 `<think>...</think>` 思维链标签（嵌套、未闭合、多个）
   - 从响应标签中提取（如 `predicted_observation`）
3. **健壮的裁判输出解析**（`judge_parser.py`）：
   - 多策略 JSON 提取（markdown 代码块、嵌套对象、括号匹配、向后匹配）
   - JSON 修复（去尾部逗号、单引号键、未加引号键）
   - 最后兜底：仅提取 `scores` 字段重建 JSON
4. **每样本专属 `system_str`**：评估时不使用 `prompts/` 下的固定模板，用样本自带的提示词（更接近真实世界建模场景）。

---

## 7. 本地环境评估

### 7.1 硬件

```
GPU:     无 (nvidia-smi 不存在, 无 /dev/nvidia*)
CPU:     通用 (未确认核数)
内存:    31 GiB (可用 ~22 GiB)
磁盘:    /home 39 GB 可用
Python:  3.14.4
```

### 7.2 资源约束分析

| 资产 | 最低需求 | 本地 | 可行? |
|------|----------|------|-------|
| Qwen-AgentWorld-35B-A3B 推理 | 4× A100/H100 (80GB) 约 70-100 GB 显存 | 无 GPU | ❌ |
| vLLM/SGLang 部署 | 同上 | 无 GPU | ❌ |
| Transformers CPU 推理 35B | 70 GB 内存 (fp16) + slow | 22 GB | ❌ |
| **AgentWorldBench 数据集** | 几 MB | ✓ | ✅ |
| **eval.py 框架** | 仅 openai 库 | ✓ | ✅ |
| **小型 Qwen 模型做演示** (e.g. Qwen3-0.6B, Qwen2.5-0.5B) | 1-2 GB 内存 | ✓ | ✅ |

### 7.3 可行方案

由于本机无 GPU 且内存只有 31 GB，**无法本地运行 35B-A3B 模型**。我采用以下方案：

1. **下载 AgentWorldBench 数据集** — 让 `eval.py` 能加载数据
2. **构建本地小型 LWM 服务** — 用 `transformers` + 小型 Qwen 模型（如 Qwen3-0.6B 或 Qwen2.5-0.5B-Instruct）启动一个 OpenAI 兼容的 HTTP 服务（端口 8000）
3. **运行 `eval.py infer`** — 对部分域（如 terminal）跑推理，验证整个世界模型调用链路
4. **运行 `eval.py score`**（对未 judge 的数据 mock 分数）— 验证分数聚合链路
5. **直接体验 LWM 能力** — 用 Python 脚本调用世界模型，对一个 terminal 动作生成观察

这样既验证了完整工程链路，又在小机器上演示了世界模型的核心能力。

---

## 8. 引用

### 8.1 官方源

本文档涉及的所有外部资料均来自以下官方出处：

| 资产 | 来源 | 路径/链接 |
|------|------|----------|
| Qwen-AgentWorld 代码 | GitHub | <https://github.com/QwenLM/Qwen-AgentWorld> |
| Qwen-AgentWorld 博客 | Qwen 官方博客 | <https://qwen.ai/blog?id=qwen-agentworld> |
| Qwen-AgentWorld 技术报告 | arXiv | <http://arxiv.org/abs/2606.24597> |
| Qwen-AgentWorld-35B-A3B 模型 | HuggingFace | <https://huggingface.co/Qwen/Qwen-AgentWorld-35B-A3B> |
| Qwen-AgentWorld-397B-A17B 模型 | HuggingFace | <https://huggingface.co/Qwen/Qwen-AgentWorld-397B-A17B> |
| AgentWorldBench 数据集 | HuggingFace Dataset | <https://huggingface.co/datasets/Qwen/AgentWorldBench> |
| ModelScope 镜像集合 | ModelScope | <https://modelscope.cn/collections/Qwen/qwen-agentworld> |

### 8.2 各节资料出处

- **§3 核心思想**：综合自官方博客 + 技术报告
- **§4 评估基准**：综合自官方博客 + eval/ 目录下的 prompt 模板
- **§5.1 AgentWorldBench 性能表**：转引自 [Qwen-AgentWorld README § Performance](https://github.com/QwenLM/Qwen-AgentWorld#performance)（`README.md` 第 60–82 行，1:1 抄录）
- **§5.2 应用效果表**：转引自 [Qwen-AgentWorld README § Applications](https://github.com/QwenLM/Qwen-AgentWorld#applications)（`README.md` 第 84–125 行，1:1 抄录）
- **§6 仓库代码结构**：本地克隆后对源码 1:1 描述
- **§7 本地实测**：本机实测结果，与上述官方数据无关联

### 8.3 BibTeX 引用

```bibtex
@article{zuo2026qwen,
  title={Qwen-agentworld: language world models for general agents},
  author={Zuo, Yuxin and Xiao, Zikai and Sheng, Li and Huang, Fei and Tu, Jianhong
          and Liu, Yuxuan and Tang, Tianyi and Hu, Xiaomeng and Su, Yang
          and Lan, Qingfeng and others},
  journal={arXiv preprint arXiv:2606.24597},
  year={2026}
}
```
