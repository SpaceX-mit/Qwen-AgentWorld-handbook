# Qwen-AgentWorld 世界模型：到底讲的是什么？

> 这是一份**纯概念性**文档，不涉及具体代码或评测数据。
> 如果你想看技术细节，请看 `RESEARCH.md`；想看重跑指南，请看 `README.md`。

---

## 一句话定义

**世界模型 = 用语言描述的"环境模拟器"。** 给定"智能体刚才做了什么"，世界模型直接用文本生成"环境现在变成了什么样"。

Qwen-AgentWorld 是阿里 Qwen 团队开源的**语言版世界模型**：35B 总参 / 3B 激活的 MoE 模型，专门训练用于模拟 7 类智能体交互环境（终端、浏览器、桌面、Android、MCP 工具、SWE 代码、搜索引擎）。

---

## 一、为什么需要世界模型？

智能体（Agent）训练有一个老大难问题：**练武得先有擂台**。

### 传统做法：接真实环境

- 训练终端 Agent → 真开 Docker 跑 shell
- 训练浏览器 Agent → 真开 Chrome 跑 WebArena
- 训练代码 Agent → 真去 GitHub 拉代码

### 三大痛点

| 痛点 | 后果 |
|------|------|
| 💸 **贵** | 每次训练都要消耗真实 API / 计算资源 |
| 🐢 **慢** | 环境响应延迟，并行受限 |
| 🎲 **不稳** | 环境状态难精确复现，难做 RL |
| 📉 **难扩展** | 能搞到的真实环境就那么几种 |

### 世界模型的核心想法

> **把"环境"也用一个 LLM 来模拟。LLM 当环境，Agent 在 LWM 里练。**

就像 AlphaGo 用自我对弈训练，最后下人类棋谱 — **合成数据的分布不需要完全等于真实分布**，只要足够逼真，Agent 就能学到有用的策略。

---

## 二、它到底是怎么"模拟"环境的？

世界模型做的就一件事：**动作 → 观察**。

### 例子 1：Terminal 域

**输入**（给世界模型）：

```
### Turn 3
**Current State:** user@host:~/demo_project$

**Action:**
```json
[
  {
    "keystrokes": "python3 hello.py\n",
    "duration": 0.1
  }
]
```
```

**输出**（世界模型生成）：

```
**Environment Observation:**
user@host:~/demo_project# python3 hello.py
Hello World

user@host:~/demo_project#
```

世界模型预测 `python3 hello.py` 应该输出 `Hello World`，并且 prompt 保持一致。

### 例子 2：Android 域

**输入**：当前屏幕状态 + 一个 tap 动作
**输出**：整个屏幕 UI 树，其中被点击的元素变成新状态，其他不变

```
**Environment Observation:**
[  0] | android.widget.ImageView | res="...search_icon" | bounds=[42,149]...
[  1] | android.widget.EditText | text="Hello" | bounds=[147,149]...  ← 变了
[  2] | android.widget.Button | desc="Go to today" | bounds=[668,149]...
...
```

### 例子 3：Web 域

**输出**是 yaml 格式的 a11y tree，OS 域是桌面无障碍树，Search 域是网页 markdown 摘要，等等。

### 共性

每个域都遵循同一套契约：
- **System Prompt**：定义该域的格式与状态规则
- **Action**：用户/Agent 的动作（命令、点击、工具调用）
- **Environment Observation**：世界模型生成的环境响应

---

## 三、为什么 Qwen-AgentWorld 不一样？

市面上之前也有 LWM 概念，但 Qwen 团队说自己是**"原生"世界模型**，区别在哪？

| 维度 | 以前的 LWM | Qwen-AgentWorld |
|------|-----------|-----------------|
| **训练目标** | 智能体训练完后**后置插件** | **从 CPT 阶段**就以世界建模为目标 |
| **覆盖域** | 单一域（只终端或只 web） | **7 域统一**（MCP/Search/Terminal/SWE/Android/Web/OS） |
| **训练数据** | 几万~几十万轨迹 | **1000 万+ 真实交互轨迹** |
| **训练流程** | SFT/RL 阶段补充 | **CPT → SFT → RL 三阶段完整流水线** |

关键论点：**世界建模应该作为训练目标，而不是产品补丁。**

这就像"图像生成"对扩散模型的关系 — 不是 Hinton 时代 DBN 的后处理，而是核心训练目标。

---

## 四、杀手级应用：拿 LWM 当训练环境

论文最有意思的不是模型本身，而是 **4 个具体应用场景**。

### 应用 1️⃣ Sim RL：用合成环境训练 Agent

传统：Agent 在真实 OpenClaw 环境里跑 4000 个 → 慢、贵
新做法：Agent 在 **LWM 模拟的 4000 个环境**里跑 → 快、便宜

| | Claw-Eval | QwenClawBench |
|---|---:|---:|
| Qwen3.5-35B-A3B (baseline) | 65.4 | 47.9 |
| + Sim RL (用 Qwen3.6-Plus 做环境) | 66.7 | 47.8 |
| + Sim RL (用 **Qwen-AgentWorld** 做环境) | **69.7** | **55.0** |
| Δ | **+4.3** | **+7.1** |

> 用更大的 LWM 做环境 = 更好的 Agent。

### 应用 2️⃣ 可控扰动：故意刁难 Agent

通过控制指令让 LWM 生成"带坑"的场景，主动暴露 Agent 弱点：

| | Tool Decathlon | MCPMark |
|---|---:|---:|
| Qwen3.5-35B-A3B-SFT | 32.4 | 21.5 |
| + Sim RL (uncontrolled) | 31.5 | 24.6 |
| + Sim RL (**controlled**) | **36.1** | **33.8** |
| Δ | +3.7 | **+12.3** |

> 你可以让 LWM "故意给 Agent 设置陷阱"，专门训练它处理 edge case。

### 应用 3️⃣ 虚构世界训练：纯发明的一致世界也能泛化到真实

Agent 在**完全虚构**的搜索世界里训练，然后放到真实搜索任务上：

| | WideSearch F1 Item | WideSearch F1 Row |
|---|---:|---:|
| Qwen3.5-35B-A3B-SFT | 34.02 | 13.72 |
| + Sim RL (controlled) | **50.31** | **24.21** |
| Δ | **+16.29** | **+10.49** |

> Agent 不一定要在"真实环境"里训练。**只要环境是"自洽"的，就能学到有用的模式**。

### 应用 4️⃣ LWM RL Warm-up：预训练的迁移魔法

最反直觉的是这个：在**单轮、非智能体轨迹**上做 LWM RL，结果能迁移到**多轮、工具调用**的 Agent 任务：

| | Terminal-Bench | SWE-Bench Verified | SWE-Bench Pro | WideSearch | Claw-Eval | QwenClawBench | BFCL v4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 33.25 | 64.47 | 42.18 | 33.38 | 53.60 | 39.76 | 62.29 |
| + LWM RL | **39.55** | **67.86** | **47.42** | **46.17** | **64.88** | **49.43** | **71.25** |
| Δ | +6.30 | +3.39 | +5.24 | **+12.79** | +11.28 | +9.67 | +8.96 |

> **7 个 Agent 基准全部提升，3 个完全 Out-of-Domain**。
>
> 世界建模能力是一种"通用智能体基础能力"，练好了能迁移到各种 Agent 场景。

---

## 五、跟传统"世界模型"概念的区别

学术界讲"世界模型"一般指 RL 里的那个 — 比如 Ha & Schmidhuber 2018 的 World Models、Wayve 的 GAIA-1、DeepMind 的 Genie 2：

| 传统世界模型 | Qwen-AgentWorld |
|-------------|-----------------|
| 用潜向量 / 像素预测 | **用语言 token 预测** |
| 连续状态空间 | **离散文本空间** |
| 主要服务 RL 训练 | **服务 Agent 全生命周期** |
| 通常单一环境 | **7 域统一** |
| 通常生成视觉/潜状态 | **生成"环境观察"文本** |

Qwen-AgentWorld 是**"语言版的世界模型"** — 不是图像/视频预测，而是文本状态预测。这跟"语言是智能的通用接口"是一脉相承的。

---

## 六、为什么 AgentWorldBench 不评估"回答质量"而是评估"环境保真度"？

因为世界模型的**产品不是回答用户问题，而是给智能体当陪练**。所以评测维度都是围绕"模拟得像不像真实环境"：

| 维度 | 含义 |
|------|------|
| **Format** | 输出格式是否符合该域规范 |
| **Factuality** | 事实正确性（命令是否真的产生该输出） |
| **Consistency** | 与历史轨迹的逻辑一致性 |
| **Realism** | 输出是否"看起来像"真实环境 |
| **Quality** | 整体可用性 |

这跟传统 LLM 评测（MMLU、HumanEval）完全不同 — 那些评测"答得对不对"，这个评测"**模拟得像不像**"。

---

## 七、跟普通 1.5B Qwen 的对比

我们实测时用 Qwen2.5-1.5B-Instruct（一个通用模型）跑了 Terminal 演示。1.5B 模型也能做世界模型的部分工作，但跟 Qwen-AgentWorld-35B 比起来有明显差距：

| 能力 | 1.5B 通用模型 | Qwen-AgentWorld-35B-A3B |
|------|---------------|--------------------------|
| 格式遵循 | ✅ 能输出 `**Environment Observation:**` | ✅ |
| 命令结果预测 | ⚠️ 简单命令能猜对，复杂命令经常胡编 | ✅ 经过专门训练 |
| 多轮状态维持 | ❌ 容易把 `~$` 写错成 `#`，上下文超过 3 轮就开始乱 | ✅ |
| 真实世界保真度 | ❌ 会幻觉生成后续回合 | ✅ |
| 域一致性 | ⚠️ 各域格式有点飘 | ✅ 7 域统一高质量 |

**论文的核心论点就是**：1.5B 通用模型这种"碰巧像世界模型"的能力不够，必须**专门训练**才能真正可用 — 这就是 Qwen-AgentWorld 35B/397B 的存在意义。

---

## 八、一句话总结

> **Qwen-AgentWorld 不是一个"更强的 LLM"，而是一个"更强的环境模拟器"。它的产品不是回答用户问题，而是给智能体当陪练。陪练越真，Agent 越强。**

---

## 九、思考延伸

### 这是什么样的范式转变？

过去十年 AI 训练走了两条路：
- **LLM 路线**：用更大模型、更多数据 → 涌现智能（GPT 路线）
- **RL 路线**：用真实环境交互 → 决策智能（AlphaGo/AlphaStar 路线）

世界模型开辟了第三条路：
- **Synthetic Environment 路线**：用 LLM 模拟环境 → 把 RL 路线"工业化"

### 它和"游戏引擎"是什么关系？

游戏引擎是**手工构建**的可交互世界（Unity/Unreal）。
世界模型是**自动学习**的可交互世界。

| | 游戏引擎 | 世界模型 |
|---|---|---|
| 构建方式 | 人工写代码 | 从数据中学习 |
| 适用域 | 单一游戏 | 7+ 种真实环境 |
| 状态空间 | 精确可枚举 | 连续模糊 |
| 生成方式 | 确定性 | 概率性 |

### 这对 Agent 训练意味着什么？

短期：用 LWM 替代真实环境做 RL → **Agent 训练成本暴跌**。
中期：LWM 本身成为 Agent 的一部分（self-correction、planning、counterfactual reasoning）。
长期：智能体**在 LWM 里"思考"在真实环境里怎么做** → 内化世界模型。

---

## 附录：相关资源

- 📑 **论文**：<http://arxiv.org/abs/2606.24597>
- 📖 **博客**：<https://qwen.ai/blog?id=qwen-agentworld>
- 🤗 **HuggingFace 集合**：<https://huggingface.co/collections/Qwen/qwen-agentworld>
- 🤖 **ModelScope 集合**：<https://modelscope.cn/collections/Qwen/qwen-agentworld>
- 🖥️ **交互演示**：<https://qwen.ai/blog?id=qwen-agentworld#interactive-demo-interactive-demo>
- 💻 **GitHub**：<https://github.com/QwenLM/Qwen-AgentWorld>