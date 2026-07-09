# Qwen-30B-A3B 面向 bianbu Agent OS 的微调指南（不依赖世界模型）

> 这份文档回答一个具体问题：**如果没有世界模型，怎么把 Qwen-30B-A3B 微调成能支持 bianbu Agent OS 的 agent？**
>
> 如果你想看 LWM 路线的对比，看 [`CONCEPT.md`](CONCEPT.md) 第四/五节；如果想看技术调研，看 [`RESEARCH.md`](RESEARCH.md)。

---

## 核心结论

> **不用世界模型也能完成**，90% 的工程团队第一步就不该用 LWM。
> 路线：**定义工具 → 录真实轨迹 → LoRA SFT → 评估迭代**。
> **数据质量**和**先 1.5B 后 30B**的节奏是关键。

---

## 一、为什么"不用 LWM"是合理选择

| 维度 | 不用 LWM | 用 LWM |
|------|---------|--------|
| **上手时间** | 1~2 周 | 1~2 月 |
| **数据来源** | 真实录的轨迹 | LWM 生成的（可能有噪声） |
| **数据质量** | 高（都是真事） | 中（有胡编成分） |
| **数据量** | 1k~10k 够用 | 100k+ |
| **算力需求** | 训练 30B（云上） | 训练 30B + 部署 35B LWM（双重） |
| **覆盖广度** | 你录到啥就是啥 | 想覆盖啥都行 |
| **适合谁** | 工程团队第一次尝试 | 研究团队或成熟团队 |

**业内真实情况**：90% 的 agent 团队第一步是纯 SFT，等数据/工程都跑顺了再加 LWM。

---

## 二、完整路线（5 步）

### Step 1：定义 agent 的"工作手册"

在动手前先写清楚这些 — **这一份写清楚，后面所有工作都基于它**。

```yaml
# agent 的角色
role: "bianbu agent OS 助手"
goal: "帮用户完成 bianbu OS 上的各种任务"

# 它能调的工具（bianbu OS 的 API）
tools:
  - name: "bianbu.task.list"
    description: "列出所有任务"
    params: { filter: "string?" }
  - name: "bianbu.task.create"
    description: "创建新任务"
    params: { name: "string", priority: "int" }
  - name: "bianbu.task.execute"
    description: "执行任务"
    params: { task_id: "int" }
  - name: "bianbu.system.status"
    description: "查看系统状态"
    params: {}
  - name: "bianbu.os.shutdown"
    description: "关闭系统"
    params: { delay_seconds: "int" }

# 它该有的行为
behaviors:
  - "执行危险操作前必须确认（shutdown/delete）"
  - "返回结果用中文"
  - "失败要给原因和建议"
```

### Step 2：收集真实轨迹（最关键）

**这是整个流程的命根子。** 数据质量决定一切。

#### 数据收集的 4 种方法

| 方法 | 适用 | 成本 | 质量 |
|------|------|------|------|
| A. 自己用 bianbu OS 录 | 起步 | 零 | 高 |
| B. 让大模型扮用户跑 | 扩大规模 | 低 | 中 |
| C. 找用户众包 | 真实场景 | 中 | 高 |
| D. 用公开数据集迁移 | 冷启动 | 低 | 中 |

#### 方法 A：自己用 bianbu OS 录（推荐起点）

```python
# recorder.py - 录真实交互轨迹
import json, time
from datetime import datetime
from pathlib import Path

def record_session(task_name, user_id, runner):
    """
    runner: 一个 callable, 接收 (user_msg) -> bianbu_response
    """
    trajectory = {
        "task": task_name,
        "user_id": user_id,
        "start_time": str(datetime.now()),
        "messages": [],
    }
    
    print(f"任务: {task_name}")
    print("-" * 50)
    
    while True:
        user_input = input("\n用户> ")
        if user_input == "###END###":
            break
        
        trajectory["messages"].append({
            "role": "user",
            "content": user_input,
        })
        
        # 真实执行命令
        env_response = runner(user_input)
        
        trajectory["messages"].append({
            "role": "tool",
            "content": json.dumps(env_response, ensure_ascii=False),
        })
    
    # 保存
    Path("trajectories").mkdir(exist_ok=True)
    fname = f"trajectories/{task_name}_{int(time.time())}.json"
    with open(fname, "w") as f:
        json.dump(trajectory, f, ensure_ascii=False, indent=2)
    print(f"已保存: {fname}")

# 用法：跑一个真实任务
def my_bianbu_runner(msg):
    """在真实 bianbu OS 上执行，返回响应"""
    # 实际接入 bianbu OS 的代码
    return bianbu.execute(msg)

# record_session("创建训练任务", "user_001", my_bianbu_runner)
```

#### 方法 B：让 GPT-4/Claude/Qwen 帮你"演"用户

```python
# synthetic_user.py
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY")
AGENT_MODEL = "qwen-bianbu-agent-v0"  # 你当前最好的 agent

USER_PROMPT = """你扮演一个真实用户，要完成下面的任务：

# 任务
{task}

# 规则
1. 每次只发一条消息
2. 用自然的口吻
3. 如果 agent 错了，纠正它
4. 如果任务完成，说"好的谢谢"
"""

def generate_trajectory(task, max_turns=15):
    history = [{"role": "system", "content": USER_PROMPT.format(task=task)}]
    
    for _ in range(max_turns):
        # 用户说
        user_msg = client.chat.completions.create(
            model="qwen2.5-7b-instruct",  # 跑用户角色
            messages=history,
        ).choices[0].message.content
        
        history.append({"role": "user", "content": user_msg})
        
        # agent 响应
        agent_msg = client.chat.completions.create(
            model=AGENT_MODEL,
            messages=history_with_system_prompt(history),
        ).choices[0].message.content
        history.append({"role": "assistant", "content": agent_msg})
        
        if "好的谢谢" in user_msg:
            break
    
    return history

# 跑 1000 个任务
for task in load_tasks():
    trajectory = generate_trajectory(task)
    save_trajectory(trajectory)
```

#### 方法 D：用公开数据集当起点

- **SWE-Bench** 轨迹 → 改写适配 bianbu task
- **WebArena** 轨迹 → 改写适配 bianbu system
- **ToolBench** → 改写适配 bianbu tool 格式

**冷启动时**这一招能省 2 周数据收集时间。

#### 数据量建议

| 任务复杂度 | 最少 | 推荐 |
|----------|------|------|
| 简单（5 个工具以内） | 500 条 | 2,000 条 |
| 中等（10~20 个工具） | 2,000 条 | 10,000 条 |
| 复杂（20+ 工具，多步骤） | 10,000 条 | 50,000 条 |

### Step 3：整理成训练数据

```python
# convert_to_training.py
import json, random
from pathlib import Path

SYSTEM_PROMPT = """你是 bianbu agent OS 助手，名字叫"小白"。

# 你的能力
- 调用 bianbu.* 工具完成任务
- 多轮对话，跟踪任务状态
- 失败时给原因和建议

# 你的规则
1. 执行危险操作前必须确认
2. 工具调用严格按 schema
3. 不要自己造不存在的工具
4. 返回结果用中文
"""

def convert_trajectory(raw_traj):
    """把轨迹转成 SFT 格式"""
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            *raw_traj["messages"],
        ]
    }

# 加载并转换
trajectories = []
for f in Path("raw_trajectories").glob("*.json"):
    raw = json.load(open(f))
    trajectories.append(convert_trajectory(raw))

# 划分 train/val/test
random.seed(42)
random.shuffle(trajectories)
n = len(trajectories)
train = trajectories[:int(n*0.8)]
val = trajectories[int(n*0.8):int(n*0.9)]
test = trajectories[int(n*0.9):]

# 关键: test 永远不参与训练
for split, data in [("train", train), ("val", val), ("test", test)]:
    Path("data").mkdir(exist_ok=True)
    with open(f"data/{split}.jsonl", "w") as f:
        for d in data:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"{split}: {len(data)} 样本")
```

### Step 4：LoRA SFT 训练

```python
# train.py
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig
import torch

MODEL = "Qwen/Qwen3-30B-A3B"

# 加载
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(
    MODEL,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    attn_implementation="flash_attention_2",
)

# LoRA 配置 — 30B MoE 建议 r=64
lora_config = LoraConfig(
    r=64,
    lora_alpha=128,
    target_modules=[          # Qwen3 MoE 关键层
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
        "router_gate",        # MoE 路由层也加
    ],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# 预期: trainable params ~200M / all 30B / 0.67%

# 训练
trainer = SFTTrainer(
    model=model,
    train_dataset=load_dataset("data/train.jsonl"),
    args=SFTConfig(
        output_dir="./qwen-bianbu-agent",
        num_train_epochs=3,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,
        learning_rate=2e-5,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        bf16=True,
        logging_steps=10,
        save_strategy="steps",
        save_steps=200,
        eval_strategy="steps",
        eval_steps=200,
        max_length=4096,
    ),
    peft_config=lora_config,
)
trainer.train()
trainer.save_model("./qwen-bianbu-agent-final")
```

#### 硬件需求

| 方法 | GPU | 时长 | 成本 (云) |
|------|-----|------|----------|
| LoRA SFT (5k 条) | 1× A100 80G | ~12 小时 | ~$150 |
| LoRA SFT (50k 条) | 1× A100 80G | ~5 天 | ~$1,500 |
| Full SFT (50k 条) | 8× A100 80G | ~2 天 | ~$5,000 |
| + DPO | + 1× A100 80G | + 1 天 | +$300 |
| + Sim RL | + 4× A100 80G | + 1 周 | +$3,000 |

### Step 5：评估（关键中的关键）

```python
# eval.py
test_data = load_test_data()  # 100~500 条 held-out 任务

results = []
for sample in test_data:
    task = sample["task"]
    
    # 让 fine-tune 后的 agent 跑这个任务
    trajectory = run_agent(
        model="./qwen-bianbu-agent-final",
        task=task,
        max_turns=20,
    )
    
    # 在真实 bianbu OS 上重放，验证结果
    success = replay_and_verify(trajectory, task)
    
    results.append({
        "task": task,
        "success": success,
        "turns": len(trajectory["messages"]),
        "tools_used": count_tools(trajectory),
    })

# 多维度统计
success_rate = sum(r["success"] for r in results) / len(results)
avg_turns = sum(r["turns"] for r in results) / len(results)
tool_efficiency = sum(r["tools_used"] for r in results) / len(results)

print(f"任务完成率: {success_rate*100:.1f}%")
print(f"平均轮次: {avg_turns:.1f}")
print(f"平均工具调用: {tool_efficiency:.1f}")
```

#### 评估的关键维度

| 维度 | 怎么测 | 目标 |
|------|-------|------|
| **任务完成率** | 重放+真实环境验证 | > 80% |
| **工具调用准确率** | 工具名+参数是否合规 | > 95% |
| **安全合规率** | 危险操作是否被拦截 | 100% |
| **平均轮次** | 完成任务用多少轮 | 越少越好 |
| **通用能力保留** | 跑 MMLU/C-Eval 等通用基准 | 退化 < 5% |

---

## 三、不依赖 LWM 的额外技巧

### 技巧 1：检索增强（RAG）当辅助

不要让 agent 死记 bianbu OS 的所有 API — 装个检索：

```python
# bianbu_doc_retriever.py
import chromadb
from sentence_transformers import SentenceTransformer

# bianbu OS 文档库
embedder = SentenceTransformer("BAAI/bge-m3")
chroma = chromadb.PersistentClient("./chroma_db")
collection = chroma.get_or_create_collection("bianbu_docs")

def get_relevant_docs(query, top_k=3):
    """根据用户问题检索相关文档"""
    return collection.query(
        query_texts=[query],
        n_results=top_k,
    )["documents"][0]

# 拼到 system prompt
def build_system_prompt(current_task):
    docs = get_relevant_docs(current_task)
    return f"""你是 bianbu agent OS 助手。

# 相关文档（按需参考）
{chr(10).join(docs)}

# 你的工具
{tool_schemas}
"""
```

**好处**：bianbu OS 更新了不用重训，只要更新文档库。

### 技巧 2：多阶段 prompt 工程

不要指望一个 prompt 解决所有问题，按阶段拆：

```python
PROMPTS = {
    "planner": """根据用户需求，拆解成子任务。输出 JSON 列表。""",
    "executor": """根据当前子任务，调用合适的工具。""",
    "verifier": """检查工具调用结果，决定下一步：继续/重试/完成。""",
    "responder": """用自然语言向用户汇报结果。""",
}
```

**好处**：每个阶段单独训练/调优，可控性高。

### 技巧 3：失败恢复数据增强

**这是 LWM 之外最实用的增强**：

```python
# fault_injection.py - 在好轨迹里人为注入失败
def inject_failure(traj, failure_type="tool_error"):
    """在轨迹中间插入一个失败，让 agent 学怎么恢复"""
    if failure_type == "tool_error":
        # 把工具响应改成 error
        idx = random.randint(2, len(traj["messages"]) - 2)
        if traj["messages"][idx]["role"] == "tool":
            traj["messages"][idx]["content"] = '{"error": "服务暂时不可用"}'
        # 在后面追加一段 agent 处理错误
        traj["messages"].insert(idx + 1, {
            "role": "assistant",
            "content": "工具调用失败了，我换个方式试试...",
        })
    return traj

# 比例: 70% 正常轨迹 + 20% 失败恢复轨迹 + 10% 边界 case
```

### 技巧 4：Self-instruct 自我生成

让训好的 30B-A3B **自己生成更多训练数据**：

```python
# self_instruct.py
seeds = load_seed_tasks()  # 你写的 100 个种子任务

for seed in seeds:
    # 让模型基于种子生成变体
    new_task = model.generate(f"基于这个任务生成 10 个变体: {seed}")
    for variant in new_task:
        # 让模型模拟用户跑这个任务
        trajectory = simulate_user_and_agent(variant)
        # 筛选好的
        if is_good(trajectory):
            training_data.append(trajectory)
```

**风险**：质量不如真人录的，但量大。**SFT 第二阶段可以用**。

### 技巧 5：传统 RL（不用 LWM 当环境）

如果数据实在不够，可以直接用**真实 bianbu OS**当 RL 环境：

```python
# 真实环境 RL
for task in tasks:
    trajectory = agent.run(task, env=bianbu_os)  # 真实环境
    
    # 真实环境给 reward（任务完成 = 1，否则 0）
    reward = bianbu_os.verify(trajectory)
    
    # PPO 更新
    ppo_update(agent, trajectory, reward)
```

**优点**：最高保真度。
**缺点**：慢、贵、bianbu OS 状态难精确复现。
**适用**：SFT + DPO 之后，做最后冲刺。

---

## 四、跟 LWM 路线对比，什么时候用哪个

```
不用 LWM 的适用场景
├── 你刚开始，任务规模小 (< 1万 条真实数据够)
├── 预算紧，云上花不起
├── bianbu OS 比较简单（< 20 个工具）
├── 你想快速验证可行性
└── 团队没有 LWM 经验

用 LWM 的适用场景
├── 你已经有 SFT 模型，想要更多提升
├── bianbu OS 复杂（20+ 工具，多步骤）
├── 真实数据收集成本高（需要付费用户配合）
├── 你想 cover 大量 edge case
└── 团队有 LWM 部署经验
```

---

## 五、推荐执行路线图

### Phase 0：1.5B 可行性验证（1~2 周，本地 RISC-V 完成，零成本）

```
录 100 条真实轨迹
        ↓
1.5B Qwen + LoRA SFT（你的 RISC-V 能跑）
        ↓
测试能不能搞定简单任务
        ↓
如果能 → 路线通
如果不能 → 检查数据/任务定义
```

**这一步零成本，能让你这周就验证可行性。**

### Phase 1：30B SFT（1~2 周，云上 ~$1,500）

```
录 1万 条真实轨迹
        ↓
租 1× A100 80G
        ↓
30B-A3B LoRA SFT 3 epoch
        ↓
量化回 GGUF（Q4_K_M）
        ↓
部署到 RISC-V 测试
```

### Phase 2：迭代优化（持续）

```
分析失败 case
        ↓
补充数据（更多真实 + 失败恢复）
        ↓
retrain
        ↓
（可选）加 DPO
        ↓
（可选）加 LWM 做 Sim RL（这时候再加 LWM 比一开始加更好）
```

---

## 六、几个常见坑

| 坑 | 后果 | 解决 |
|---|------|-----|
| 上来就训 30B | 1.5B 都没验证就梭哈 | 必须先小模型验证 |
| 数据全是"完美任务" | Agent 见过的好场景都是顺风顺水 | 必须有失败恢复数据 |
| 训练数据里有 API key/密码 | 训进去就泄露 | 数据脱敏是必须的 |
| 不留 test set | 拿训练数据评估，结果漂亮但生产炸 | 留 10% 当 test，永不参与训练 |
| 训完就上生产 | 30B-A3B 通用能力可能退化 | 必须有专门 eval 集 |

---

## 七、给非 LWM 路线的总结

> **不用世界模型也能搞定 bianbu agent OS**，路线是：
>
> 1. 定义工具 schema + 行为规范
> 2. 录真实轨迹（1k~10k 条）
> 3. LoRA SFT 训练 30B-A3B
> 4. 多维度评估
> 5. 迭代补充数据
>
> LWM 是后期优化选项，不是必需品。先用 SFT 把流程跑通，**后期再加 LWM 性价比最高**。

---

## 附录 A：完整代码骨架

把上面的所有片段组合起来，就是一个可执行的微调 pipeline：

```
bianbu-agent-finetune/
├── config/
│   ├── agent_role.yaml          # Step 1
│   └── training_config.yaml     # Step 4
├── raw_trajectories/            # Step 2 录的原始数据
├── data/
│   ├── train.jsonl
│   ├── val.jsonl
│   └── test.jsonl
├── scripts/
│   ├── recorder.py              # 录轨迹
│   ├── synthetic_user.py        # 合成用户
│   ├── convert_to_training.py   # 转换格式
│   ├── train.py                 # SFT
│   ├── eval.py                  # 评估
│   └── fault_injection.py       # 失败注入
├── outputs/
│   ├── qwen-bianbu-agent/       # 训练中间产物
│   └── qwen-bianbu-agent-final/ # 最终 LoRA
└── deployed/
    ├── qwen-bianbu-agent-q4_k_m.gguf  # 量化后
    └── run_llama_server.sh            # 部署脚本
```

## 附录 B：相关资源

- **Qwen3-30B-A3B 模型**：<https://huggingface.co/Qwen/Qwen3-30B-A3B>
- **Qwen-AgentWorld 调研**：[`RESEARCH.md`](RESEARCH.md)
- **世界模型概念解读**：[`CONCEPT.md`](CONCEPT.md)
- **训练框架**：
  - [TRL](https://github.com/huggingface/trl) — HuggingFace SFT/DPO/PPO
  - [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) — 一站式微调
  - [Swift](https://github.com/modelscope/swift) — ModelScope 微调
  - [UnSloth](https://github.com/unslothai/unsloth) — 加速微调
- **量化工具**：[llama.cpp](https://github.com/ggerganov/llama.cpp)
- **MoE 训练注意事项**：参考 Qwen3 技术报告