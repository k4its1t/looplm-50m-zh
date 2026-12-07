#!/usr/bin/env python3
"""Paired before/after evaluation for C300M-zh vs C300M-zh-SFT checkpoints."""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from benchmarks import chid_groups, choices, json_rows, parquet_rows
from corpus import DATA, TOKENIZER_FILE, read_json, tokenize, write_json
from evaluator import Inference, best_assignment, eval_language_model, record_result, summarize_accuracy, summarize_loss
from model import configure_metal
from tools.chat import generate_reply
from trainer import checkpoint_state, resolve_checkpoint


ROUND3_DATA = HERE / 'round3-data'
BASE_CKPT = HERE / 'runs' / 'C300M-zh' / 'checkpoints' / 'step-00003052'
SFT_RUN = HERE / 'runs' / 'C300M-zh-SFT'
PUBLIC_SAMPLE = (
    HERE / 'runs' / 'C300M-zh' / 'evaluations'
    / 'dev-matched-public-sample-step-00003052-r4' / 'public-dev-sample.json'
)

ASSISTANT_PROMPTS = [
    ('commonsense_qa', '中国的首都是哪座城市？请用一句话回答。'),
    ('concept_explain', '请用通俗的话解释什么是光合作用。'),
    ('tech_explain', '请用一两句话解释什么是人工智能。'),
    ('short_summary', '用一到两句中文概括这段材料的主要信息：\n\n2024年某市新能源公交车比例达到95%，全年减少碳排放约12万吨，市民出行满意度提升至92%。'),
    ('short_rewrite', '把下面一段话改写成更清楚、自然的中文：\n\n因为今天下很大的雨的缘故，所以原定在公园举行的运动会不得不推迟到下个周末再举办。'),
    ('translation_en2zh', '请把下面这句话翻译成自然的中文：\nArtificial intelligence helps researchers analyze complex data faster.'),
    ('simple_math', '小明有12个苹果，给了小红5个，又买了8个，现在有几个苹果？'),
    ('daily_advice', '夏天天气炎热，出门运动需要注意什么？请给出两点建议。'),
    ('idiom_explain', '请简要解释成语“画蛇添足”的意思。'),
    ('casual_chat', '你好，我今天有点累，你能简单安慰我一句吗？'),
]


def has_repeat_loop(text, ngram_len=6, min_count=3):
    compact = re.sub(r'\s+', '', text)
    if len(compact) < ngram_len * min_count:
        return False
    counts = Counter(compact[i:i + ngram_len] for i in range(len(compact) - ngram_len + 1))
    return any(c >= min_count for c in counts.values())


def eval_web_dev(runner):
    accum = Counter()
    for row in parquet_rows(ROUND3_DATA / 'zh_web_dev.parquet', ['id', 'site', 'text', 'target_tokens']):
        count, loss, hits, size = runner.text_loss(row['text'])
        accum.update({'tokens': count, 'loss': loss, 'correct': hits, 'utf8_bytes': size, 'documents': 1})
    return summarize_loss(accum)


def eval_round3_tasks(runner, label, write_sample):
    reading = Counter()
    writing_stats = {}
    for mode in ('greedy', 'sampled'):
        writing_stats[mode] = {
            'summary': {'items': 0, 'stop_token': 0, 'repeat_loop': 0, 'avg_chars': 0.0},
            'rewrite': {'items': 0, 'stop_token': 0, 'repeat_loop': 0, 'avg_chars': 0.0},
        }
    char_sums = {('greedy', 'summary'): 0, ('greedy', 'rewrite'): 0, ('sampled', 'summary'): 0, ('sampled', 'rewrite'): 0}

    for item in json_rows(ROUND3_DATA / 'zh_tasks_dev.jsonl'):
        kind = item['kind']
        if kind == 'reading':
            scores, truncated = runner.score_options(item['prompt'], item['options'])
            if scores is None or truncated:
                raise ValueError(f'Cannot score reading prompt {item["id"]}')
            picked = max(range(len(scores)), key=lambda idx: scores[idx][0])
            record_result(reading, picked, item['gold'])
        else:
            for mode, greedy in (('greedy', True), ('sampled', False)):
                resp, reason = generate_reply(
                    runner, item['prompt'], max_new=96, temp=0.7, top_p=0.9,
                    rep_penalty=1.15, greedy=greedy, seed=42,
                )
                loop = has_repeat_loop(resp)
                bucket = writing_stats[mode][kind]
                bucket['items'] += 1
                bucket['stop_token'] += int(reason == 'stop_token')
                bucket['repeat_loop'] += int(loop)
                char_sums[(mode, kind)] += len(resp)
                write_sample({
                    'model': label,
                    'suite': 'round3_writing',
                    'mode': mode,
                    'kind': kind,
                    'id': item['id'],
                    'finish_reason': reason,
                    'repeat_loop': loop,
                    'response': resp,
                })

    for mode in ('greedy', 'sampled'):
        for kind in ('summary', 'rewrite'):
            n = max(1, writing_stats[mode][kind]['items'])
            writing_stats[mode][kind]['avg_chars'] = round(char_sums[(mode, kind)] / n, 1)
            writing_stats[mode][kind]['stop_rate'] = round(writing_stats[mode][kind]['stop_token'] / n, 4)
            writing_stats[mode][kind]['repeat_loop_rate'] = round(writing_stats[mode][kind]['repeat_loop'] / n, 4)

    return {'reading': summarize_accuracy(reading), 'writing': writing_stats}


def eval_qualitative_suite(runner, label, write_sample):
    stats = {}
    rows = []
    for mode, greedy in (('greedy', True), ('sampled', False)):
        stops = loops = math_template = 0
        for name, prompt in ASSISTANT_PROMPTS:
            resp, reason = generate_reply(
                runner, prompt, max_new=160, temp=0.7, top_p=0.9,
                rep_penalty=1.15, greedy=greedy, seed=42,
            )
            loop = has_repeat_loop(resp)
            collapsed = ('按题意列式' in resp) and (name != 'simple_math')
            stops += int(reason == 'stop_token')
            loops += int(loop)
            math_template += int(collapsed)
            rec = {
                'model': label,
                'suite': 'assistant_10prompt',
                'mode': mode,
                'id': name,
                'prompt': prompt,
                'finish_reason': reason,
                'repeat_loop': loop,
                'math_template_collapse': collapsed,
                'response': resp,
            }
            write_sample(rec)
            rows.append(rec)
        stats[mode] = {
            'items': len(ASSISTANT_PROMPTS),
            'stop_token': stops,
            'repeat_loop': loops,
            'math_template_collapse': math_template,
        }
    return stats, rows


def eval_matched_public(runner):
    sample_spec = read_json(PUBLIC_SAMPLE)
    chid_target_groups = {tuple(g) for g in sample_spec['chid']['blank_ids_by_group']}
    chid_counts = Counter()
    groups_correct = groups_seen = 0
    for group in chid_groups(DATA, 'dev'):
        keys = tuple(row.key for row in group)
        if keys not in chid_target_groups:
            continue
        scored = [runner.score_options(row.prompt, row.options) for row in group]
        scores = [None if vals is None else [v for v, _ in vals] for vals, _ in scored]
        preds = (None,) * len(group) if any(r is None for r in scores) else best_assignment(scores)
        for row, pred, (_, trunc) in zip(group, preds, scored, strict=True):
            record_result(chid_counts, pred, row.gold, truncated=trunc)
        groups_seen += 1
        groups_correct += all(pred == row.gold for row, pred in zip(group, preds, strict=True))

    c3_targets = set(sample_spec['c3']['question_ids'])
    c3_counts = Counter()
    for row in choices(DATA, 'c3', 'dev'):
        if row.key not in c3_targets:
            continue
        vals, trunc = runner.score_options(row.prompt, row.options)
        scores = None if vals is None else [v for v, _ in vals]
        pred = None if scores is None else max(range(len(scores)), key=scores.__getitem__)
        record_result(c3_counts, pred, row.gold, truncated=trunc)

    return {
        'chid': dict(summarize_accuracy(chid_counts), groups=groups_seen,
                     group_accuracy=groups_correct / groups_seen if groups_seen else None),
        'c3': summarize_accuracy(c3_counts),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', type=Path, default=BASE_CKPT)
    parser.add_argument('--sft-run', type=Path, default=SFT_RUN)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()

    configure_metal()
    sp = tokenize(DATA / TOKENIZER_FILE)

    sft_ckpts = sorted(
        p for p in (args.sft_run / 'checkpoints').iterdir()
        if p.is_dir() and (p / 'state.json').is_file() and p.name != 'step-00000000'
    )
    candidates = [('base', resolve_checkpoint(args.base))] + [(p.name, p.resolve()) for p in sft_ckpts]
    out_dir = (args.output_dir or (args.sft_run / 'evaluations')).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    samples_path = out_dir / 'samples.jsonl'

    summary = {'candidates': {}}
    with samples_path.open('w', encoding='utf-8') as sf:
        def write_sample(rec):
            sf.write(json.dumps(rec, ensure_ascii=False) + '\n')

        for label, ckpt in candidates:
            print(f'=== Evaluating {label} ({ckpt.name}) ===', flush=True)
            state = checkpoint_state(ckpt)
            runner = Inference(ckpt, state['config'], sp, state['config']['repeats'])
            web = eval_web_dev(runner)
            orig = eval_language_model(runner, DATA, 'dev', None, lambda _: None)
            r3 = eval_round3_tasks(runner, label, write_sample)
            qual_stats, _ = eval_qualitative_suite(runner, label, write_sample)
            entry = {
                'checkpoint': str(ckpt),
                'model_sha256': state['files']['model.safetensors'],
                'step': state['step'],
                'tokens': state['tokens'],
                'web_dev': web,
                'original_lm_dev': orig,
                'round3_tasks': r3,
                'assistant_10prompt': qual_stats,
            }
            summary['candidates'][label] = entry
            print(
                f'  web_ppl={web["perplexity"]:.3f} orig_ppl={orig["overall"]["perplexity"]:.3f} '
                f'reading={r3["reading"]["correct"]}/{r3["reading"]["items"]} '
                f'sampled_stop(sum/rew)={r3["writing"]["sampled"]["summary"]["stop_rate"]:.2f}/'
                f'{r3["writing"]["sampled"]["rewrite"]["stop_rate"]:.2f} '
                f'10p_collapse(g/s)={qual_stats["greedy"]["math_template_collapse"]}/'
                f'{qual_stats["sampled"]["math_template_collapse"]}',
                flush=True,
            )

        # Pick best SFT candidate (lowest web_ppl among checkpoints with highest sampled stop & 0 collapse; tie-break by web+orig ppl)
        base_web = summary['candidates']['base']['web_dev']['perplexity']
        base_orig = summary['candidates']['base']['original_lm_dev']['overall']['perplexity']
        best_label = None
        best_score = -1e9
        for label, _ in candidates[1:]:
            c = summary['candidates'][label]
            web_rel = (c['web_dev']['perplexity'] - base_web) / base_web
            orig_rel = (c['original_lm_dev']['overall']['perplexity'] - base_orig) / base_orig
            c['relative_to_base'] = {'web_ppl_rel': web_rel, 'original_ppl_rel': orig_rel}
            stop_avg = 0.5 * (
                c['round3_tasks']['writing']['sampled']['summary']['stop_rate']
                + c['round3_tasks']['writing']['sampled']['rewrite']['stop_rate']
            )
            loop_avg = 0.5 * (
                c['round3_tasks']['writing']['sampled']['summary']['repeat_loop_rate']
                + c['round3_tasks']['writing']['sampled']['rewrite']['repeat_loop_rate']
            )
            collapse = c['assistant_10prompt']['sampled']['math_template_collapse']
            score = stop_avg - loop_avg - 0.5 * collapse - max(0.0, web_rel) - max(0.0, orig_rel)
            if score > best_score:
                best_score = score
                best_label = label

        summary['selected_sft'] = best_label
        if best_label is not None:
            best_ckpt = Path(summary['candidates'][best_label]['checkpoint'])
            print(f'=== Running matched ChID + C3 public dev sample on {best_label} ===', flush=True)
            state = checkpoint_state(best_ckpt)
            runner = Inference(best_ckpt, state['config'], sp, state['config']['repeats'])
            summary['selected_sft_public_dev'] = eval_matched_public(runner)
            print('  Matched public dev:', summary['selected_sft_public_dev'], flush=True)

    write_json(out_dir / 'assistant-eval-summary.json', summary)
    print(f'Saved summary to {out_dir / "assistant-eval-summary.json"}', flush=True)


if __name__ == '__main__':
    main()
