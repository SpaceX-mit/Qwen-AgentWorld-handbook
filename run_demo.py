"""
Qwen-AgentWorld 演示脚本 — 用本地小模型 (Qwen2.5-1.5B) 演示
世界模型推理 + AgentWorldBench 评估 pipeline。

由于本机是 RISC-V + 8K 上下文，选用 system_str 较短的 4 个域
（android/os/web/terminal），每个域跑 2 个样本，共 8 个样本。
"""
import sys, os, json, time, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'Qwen-AgentWorld', 'eval'))
from openai import OpenAI
from eval import load_data, get_subtask
from lwm_eval_utils import parse_model_output, clean_response_marker

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-base-url', default='http://127.0.0.1:8000/v1')
    parser.add_argument('--model-name', default='qwen2.5-1.5b-instruct-q4_k_m.gguf')
    parser.add_argument('--data-dir', default='./Qwen-AgentWorld/AgentWorldBench_small')
    parser.add_argument('--output-dir', default='./Qwen-AgentWorld/results')
    parser.add_argument('--per-task', type=int, default=2)
    parser.add_argument('--max-tokens', type=int, default=512)
    parser.add_argument('--temperature', type=float, default=0.6)
    parser.add_argument('--domains', nargs='+',
                        default=['android', 'os', 'web', 'terminal'],
                        help='只跑这些域（system_str 较短的）')
    args = parser.parse_args()

    # 加载
    jobs = load_data(args.data_dir)
    selected = []
    for t in args.domains:
        ts = [j for j in jobs if get_subtask(j) == t]
        selected.extend(ts[:args.per_task])
    print(f"选中 {len(selected)} 样本 (来自 {args.domains})")

    # 推理
    client = OpenAI(base_url=args.model_base_url, api_key='EMPTY')
    os.makedirs(args.output_dir, exist_ok=True)

    t_total = time.time()
    for i, job in enumerate(selected):
        sys_str = job.get('system_str', '')
        cur = job.get('current_prompt', '')
        msgs = [
            {'role': 'system', 'content': sys_str},
            {'role': 'user', 'content': cur},
        ]
        t0 = time.time()
        try:
            resp = client.chat.completions.create(
                model=args.model_name, messages=msgs,
                max_tokens=args.max_tokens, temperature=args.temperature,
                stop=['### Turn ', '\n### Turn', '</predicted_observation>'],
            )
            gen = resp.choices[0].message.content
            tin = resp.usage.prompt_tokens
            tout = resp.usage.completion_tokens
        except Exception as e:
            print(f"  [{i+1}] ERROR: {e}")
            gen, tin, tout = '', 0, 0
        dt = time.time() - t0

        # 提取 predicted_observation
        parsed = parse_model_output(gen, 'predicted_observation')
        job['gen'] = gen
        job['parsed'] = parsed
        job['tokens_in'] = tin
        job['tokens_out'] = tout
        print(f"[{i+1}/{len(selected)}] {get_subtask(job):9s} {dt:5.1f}s  in={tin:5}t  out={tout:4}t")
        # 简要对比
        gt = job.get('response', [''])[0] if job.get('response') else ''
        gt_clean = clean_response_marker(gt, get_subtask(job))[:80].replace('\n', ' | ')
        pred_clean = parsed[:80].replace('\n', ' | ')
        print(f"   GT   : {gt_clean}")
        print(f"   PRED : {pred_clean}")
        print()

    print(f"总耗时: {time.time()-t_total:.1f}s")

    # 保存
    out_path = os.path.join(args.output_dir, 'predictions.jsonl')
    with open(out_path, 'w') as f:
        for j in selected:
            f.write(json.dumps(j, ensure_ascii=False) + '\n')
    print(f"已保存: {out_path}")

if __name__ == '__main__':
    main()
