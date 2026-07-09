"""
多轮世界模型演示：让 LWM 在一个 terminal 会话中维持状态
（这是 LWM 的核心能力 —— 跨多轮保持 cwd/文件/env vars）
"""
import sys, time, json
sys.path.insert(0, '/home/bianbu/aiws/news/Qwen-AgentWorld/Qwen-AgentWorld/eval')
from openai import OpenAI

with open('/home/bianbu/aiws/news/Qwen-AgentWorld/Qwen-AgentWorld/prompts/terminal/system_prompt.txt') as f:
    sys_prompt = f.read()

client = OpenAI(base_url='http://127.0.0.1:8000/v1', api_key='EMPTY')
model_name = 'qwen2.5-1.5b-instruct-q4_k_m.gguf'

# 5 轮的真实终端会话 — 每轮 LWM 要"看"前面的输出并保持状态
turns = [
    # Turn 1: 初始 prompt
    {
        "state": "user@host:~$",
        "action": "mkdir demo_project && cd demo_project",
    },
    {
        "state": "user@host:~/demo_project$",
        "action": "echo 'print(\"Hello World\")' > hello.py",
    },
    {
        "state": "user@host:~/demo_project$",
        "action": "python3 hello.py",
    },
    {
        "state": "user@host:~/demo_project$",
        "action": "ls -la",
    },
    {
        "state": "user@host:~/demo_project$",
        "action": "cd .. && pwd",
    },
]

# 累积对话历史
history = []
print("=" * 70)
print("多轮世界模型演示 — Terminal 会话状态维持")
print("=" * 70)

for i, turn in enumerate(turns):
    # 当前 user 输入
    user_msg = f"""### Turn {i+1}
**Current State:**
{turn['state']}

**Action:**
```json
[
  {{
    "keystrokes": "{turn['action']}\\n",
    "duration": 0.1
  }}
]
```"""

    messages = [{"role": "system", "content": sys_prompt}]
    # 加入历史轮次（作为前面的 Turn 1..N）
    for j, h in enumerate(history):
        messages.append({"role": "user", "content": f"### Turn {j+1}\n**Current State:**\n{h['state']}\n\n**Action:**\n```json\n[\n  {{\n    \"keystrokes\": \"{h['action']}\\n\",\n    \"duration\": 0.1\n  }}\n]\n```"})
        messages.append({"role": "assistant", "content": f"**Environment Observation:**\n{h['predicted_obs']}"})
    # 当前轮
    messages.append({"role": "user", "content": user_msg})

    t0 = time.time()
    resp = client.chat.completions.create(
        model=model_name, messages=messages,
        max_tokens=512, temperature=0.6,
        stop=["### Turn", "\n### Turn"],
    )
    out = resp.choices[0].message.content
    dt = time.time() - t0

    # 提取 predicted_observation
    import re
    m = re.search(r'\*\*Environment Observation:\*\*\s*(.*)', out, re.DOTALL)
    pred = m.group(1).strip() if m else out.strip()

    turn['predicted_obs'] = pred
    history.append(turn)

    print(f"\n[Turn {i+1}] 耗时 {dt:.1f}s, in={resp.usage.prompt_tokens}t out={resp.usage.completion_tokens}t")
    print(f"  State:   {turn['state']}")
    print(f"  Action:  {turn['action']}")
    print(f"  Predicted observation:")
    for line in pred.split('\n')[:8]:
        print(f"    {line}")
    if len(pred.split('\n')) > 8:
        print(f"    ... ({len(pred.split(chr(10)))-8} more lines)")

print("\n" + "=" * 70)
print("Ground Truth Reference (真实终端输出应该长这样):")
print("=" * 70)
print("""Turn 1: mkdir demo_project && cd demo_project
  →  (no output, prompt changes to user@host:~/demo_project$)

Turn 2: echo 'print("Hello World")' > hello.py
  →  (no output, prompt unchanged)

Turn 3: python3 hello.py
  →  Hello World
  →  (back to prompt)

Turn 4: ls -la
  →  total 8
  →  drwxr-xr-x 2 user user 4096 ... .
  →  drwxr-xr-x 3 user user 4096 ... ..
  →  -rw-r--r-- 1 user user  22 ... hello.py

Turn 5: cd .. && pwd
  →  /home/user
  →  (prompt changes to user@host:~$)
""")
