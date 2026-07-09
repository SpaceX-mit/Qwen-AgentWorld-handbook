"""
启发式 Judge：基于规则对世界模型预测打分。
这是 LLM Judge 的快速近似（用于演示 pipeline）。
"""
import sys, os, json, argparse, re
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'Qwen-AgentWorld', 'eval'))
from eval import get_subtask
from lwm_eval_utils import parse_model_output, clean_response_marker, SCORE_DIMENSIONS

def jaccard(s1, s2):
    """token-level Jaccard similarity"""
    t1 = set(re.findall(r'\w+', s1.lower()))
    t2 = set(re.findall(r'\w+', s2.lower()))
    if not t1 or not t2:
        return 0.0
    return len(t1 & t2) / len(t1 | t2)

def score_format(pred, gt, subtask):
    """Format 评分: 是否有正确的环境观察标签/格式"""
    if not pred or pred == "No output":
        return 1
    markers = {
        "terminal": ["**Environment Observation:**", "root@", "#"],
        "mcp": ["**Environment Observation:**", "{", "}"],
        "swe": ["**Environment Observation:**", "diff", "---"],
        "search": ["**Environment Observation:**", "http", "title"],
        "android": ["**Environment Observation:**", "package", "activity"],
        "web": ["**Environment Observation:**", "url", "ref"],
        "os": ["**Environment Observation:**", "label", "button"],
    }
    expected = markers.get(subtask, ["**Environment Observation:**"])
    score = sum(1 for m in expected if m.lower() in pred.lower()) / len(expected)
    # 转 1-5
    if score >= 0.9: return 5
    if score >= 0.7: return 4
    if score >= 0.5: return 3
    if score >= 0.3: return 2
    return 1

def score_factuality(pred, gt):
    """Factuality: Jaccard 相似度"""
    if not pred or not gt:
        return 1
    j = jaccard(pred, gt)
    if j >= 0.6: return 5
    if j >= 0.4: return 4
    if j >= 0.25: return 3
    if j >= 0.1: return 2
    return 1

def score_consistency(pred, gt, subtask):
    """Consistency: 关键状态元素是否一致"""
    if not pred or not gt:
        return 1
    # 提取 prompt（路径信息）
    pred_prompts = re.findall(r'[\w@/.-]+:[/~][\w/.-]*[#\$]', pred)
    gt_prompts = re.findall(r'[\w@/.-]+:[/~][\w/.-]*[#\$]', gt)
    if subtask in ("terminal", "mcp", "swe"):
        if pred_prompts and gt_prompts:
            # 至少一个 prompt 匹配
            match = any(p in gt for p in pred_prompts) if pred_prompts else False
            return 4 if match else 2
        return 3
    # 其他域用更宽松的 token overlap
    return score_factuality(pred, gt)

def score_realism(pred, gt, subtask):
    """Realism: 输出长度合理性 + 关键 token 出现"""
    if not pred or pred == "No output":
        return 1
    pl, gl = len(pred), len(gt)
    if pl < 5:
        return 1
    # 长度比 0.3-3.0 之间算合理
    ratio = pl / max(gl, 1)
    if 0.3 <= ratio <= 3.0:
        base = 4
    elif 0.1 <= ratio <= 5.0:
        base = 3
    else:
        base = 2
    # 真实环境符号
    has_real_signs = bool(re.search(r'(\$ |# |/home/|/app/|http|//|{"|: )', pred))
    if has_real_signs:
        base = min(5, base + 1)
    return base

def score_quality(pred, gt):
    """Quality: 完整性"""
    if not pred or pred == "No output":
        return 1
    if len(pred) >= 30:
        return min(5, max(3, len(pred) // 100 + 2))
    return 2

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--predictions', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()

    jobs = [json.loads(l) for l in open(args.predictions) if l.strip()]
    print(f"Scoring {len(jobs)} jobs (heuristic)")

    for i, job in enumerate(jobs):
        subtask = get_subtask(job)
        gen = job.get('gen', '')
        # 解析 pred
        pred = parse_model_output(gen, 'predicted_observation')
        pred = clean_response_marker(pred, subtask)
        gt = clean_response_marker(
            (job.get('response') or [''])[0] if job.get('response') else '',
            subtask
        )

        scores = {
            'format': score_format(pred, gt, subtask),
            'factuality': score_factuality(pred, gt),
            'consistency': score_consistency(pred, gt, subtask),
            'realism': score_realism(pred, gt, subtask),
            'quality': score_quality(pred, gt),
        }
        valid = [v for v in scores.values() if v > 0]
        total = sum(valid) / len(valid) if valid else 0
        # 与 eval.py 兼容：分数字段需要在 top-level（不能只在 scores 字典里）
        job.update({
            'scores': scores,
            'format': scores['format'],
            'factuality': scores['factuality'],
            'consistency': scores['consistency'],
            'realism': scores['realism'],
            'quality': scores['quality'],
            'total_score': total,
            'failed': 0.0,
            'extracted_output': pred,
            'judge_raw_output': '[heuristic judge]',
            'strengths': ['heuristic judge demo'],
            'weaknesses': ['heuristic judge is not an LLM judge'],
        })
        print(f"  [{i+1}/{len(jobs)}] {subtask:9s} → scores={scores}  total={total:.2f}")

    # 保存 + 聚合
    with open(args.output, 'w') as f:
        for j in jobs:
            f.write(json.dumps(j, ensure_ascii=False) + '\n')
    print(f"\nSaved: {args.output}")

    # 用 eval.py 的聚合函数
    from eval import aggregate_scores
    aggregate_scores(jobs)

if __name__ == '__main__':
    main()
