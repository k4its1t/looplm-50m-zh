#!/usr/bin/env python3
"""Reproducible paper diagnostics for LoopLM-C (script variants, R-scaling, fertility, M2 microbench, assistant suite)."""
import gc
import json
import math
import operator
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_map

HERE = Path(__file__).resolve().parents[1]
REPO_ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from benchmarks import json_rows, lm_path
from corpus import DATA, TOKENIZER_FILE, read_json, tokenize, write_json
from evaluator import Inference, summarize_loss
from model import LoopLM, configure_metal
from tools.build_round4_zh_pure import t2s
from trainer import checkpoint_state, new_optimizer

MODELS = [
    ('C300M-zh-SFT', 'step-00000219', HERE / 'runs' / 'C300M-zh-SFT' / 'checkpoints' / 'step-00000219'),
    ('C500M-zh-pure', 'step-00006104', HERE / 'runs' / 'C500M-zh-pure' / 'checkpoints' / 'step-00006104'),
    ('C500M-zh-pure-SFT', 'step-00000200', HERE / 'runs' / 'C500M-zh-pure-SFT' / 'checkpoints' / 'step-00000200'),
]

OUT_PATH = HERE / 'evaluations' / 'paper-diagnostics-2026-12-07.json'


def load_lm_docs(split):
    docs = []
    for row in json_rows(lm_path(DATA, split)):
        orig = row['text']
        conv = t2s(orig)
        diff = sum(a != b for a, b in zip(orig, conv)) + abs(len(orig) - len(conv))
        docs.append({
            'id': row['id'],
            'domain': row['domain'],
            'text': orig,
            't2s_text': conv,
            'has_trad': conv != orig,
            'char_diffs': diff,
        })
    return docs


def compute_tokenizer_fertility(tokenizer, docs_by_split):
    result = {}
    for split, docs in docs_by_split.items():
        buckets = defaultdict(lambda: {'documents': 0, 'chars': 0, 'utf8_bytes': 0, 'tokens': 0})
        for doc in docs:
            domain = doc['domain']
            for variant, content in (
                (domain, doc['text']),
                *([] if domain != 'zh_general' else [('zh_general_t2s', doc['t2s_text'])]),
            ):
                b = buckets[variant]
                ids = tokenizer.encode(content)
                b['documents'] += 1
                b['chars'] += len(content)
                b['utf8_bytes'] += len(content.encode('utf-8'))
                b['tokens'] += len(ids)
        summary = {}
        for k, v in buckets.items():
            toks = v['tokens']
            summary[k] = {
                **v,
                'chars_per_token': v['chars'] / toks if toks else None,
                'bytes_per_token': v['utf8_bytes'] / toks if toks else None,
            }
        result[split] = summary
    return result


def score_docs(runner, docs, field='text'):
    cache = {}
    for doc in docs:
        count, loss, hits, nbytes = runner.text_loss(doc[field])
        cache[doc['id']] = (count, loss, hits, nbytes)
    return cache


def aggregate_bucket(docs, cache_map):
    c = Counter()
    for doc in docs:
        count, loss, hits, nbytes = cache_map[doc['id']]
        c.update({'documents': 1, 'tokens': count, 'loss': loss, 'correct': hits, 'utf8_bytes': nbytes})
    return summarize_loss(c)


def eval_script_variants(tokenizer, docs_by_split):
    results = {}
    doc_manifests = {}

    for split, docs in docs_by_split.items():
        manifest_rows = []
        for d in docs:
            manifest_rows.append({
                'id': d['id'],
                'domain': d['domain'],
                'has_trad': d['has_trad'],
                'char_diffs': d['char_diffs'],
                'orig_tokens': len(tokenizer.encode(d['text'])),
                't2s_tokens': len(tokenizer.encode(d['t2s_text'])),
            })
        doc_manifests[split] = manifest_rows

    for name, step_name, ckpt in MODELS:
        print(f'[script_variant] Loading {name} ({step_name})...', flush=True)
        state = checkpoint_state(ckpt, optimizer=False)
        runner = Inference(ckpt, state['config'], tokenizer, repeats=4)
        model_res = {'step': step_name, 'model_sha256': state['files']['model.safetensors'], 'splits': {}}
        try:
            for split, docs in docs_by_split.items():
                t0 = time.monotonic()
                orig_scores = score_docs(runner, docs, 'text')
                t2s_scores = dict(orig_scores)
                trad_docs = [d for d in docs if d['has_trad']]
                for d in trad_docs:
                    t2s_scores[d['id']] = runner.text_loss(d['t2s_text'])

                zh_docs = [d for d in docs if d['domain'] == 'zh_general']
                zh_sc = [d for d in zh_docs if not d['has_trad']]
                zh_trad = [d for d in zh_docs if d['has_trad']]
                math_docs = [d for d in docs if d['domain'] == 'math_logic']
                code_docs = [d for d in docs if d['domain'] == 'code']

                split_summary = {
                    'overall_orig': aggregate_bucket(docs, orig_scores),
                    'overall_t2s': aggregate_bucket(docs, t2s_scores),
                    'zh_general_orig': aggregate_bucket(zh_docs, orig_scores),
                    'zh_general_t2s': aggregate_bucket(zh_docs, t2s_scores),
                    'zh_general_sc_unchanged': aggregate_bucket(zh_sc, orig_scores),
                    'zh_general_trad_orig': aggregate_bucket(zh_trad, orig_scores),
                    'zh_general_trad_after_t2s': aggregate_bucket(zh_trad, t2s_scores),
                    'math_logic': aggregate_bucket(math_docs, orig_scores),
                    'code': aggregate_bucket(code_docs, orig_scores),
                    'elapsed_seconds': round(time.monotonic() - t0, 2),
                }
                model_res['splits'][split] = split_summary
                print(
                    f'  [{name} | {split}] orig={split_summary["overall_orig"]["perplexity"]:.3f} '
                    f't2s={split_summary["overall_t2s"]["perplexity"]:.3f} '
                    f'zh_sc={split_summary["zh_general_sc_unchanged"]["perplexity"]:.3f} '
                    f'zh_trad_orig={split_summary["zh_general_trad_orig"]["perplexity"]:.3f} '
                    f'zh_trad_t2s={split_summary["zh_general_trad_after_t2s"]["perplexity"]:.3f} '
                    f'({split_summary["elapsed_seconds"]}s)',
                    flush=True,
                )
        finally:
            del runner
            gc.collect()
            mx.clear_cache()
        results[name] = model_res
    return results, doc_manifests


def eval_recurrence_scaling(tokenizer, dev_docs):
    depths = [1, 2, 3, 4, 5, 6, 8]
    targets = [MODELS[0], MODELS[1]]  # C300M-zh-SFT and C500M-zh-pure
    t2s_docs = [{**d, 'text': d['t2s_text']} for d in dev_docs]
    zh_docs = [d for d in dev_docs if d['domain'] == 'zh_general']
    math_docs = [d for d in dev_docs if d['domain'] == 'math_logic']
    code_docs = [d for d in dev_docs if d['domain'] == 'code']

    scaling = {}
    for name, step_name, ckpt in targets:
        print(f'[R-scaling] Loading {name} ({step_name})...', flush=True)
        state = checkpoint_state(ckpt, optimizer=False)
        runner = Inference(ckpt, state['config'], tokenizer, repeats=4)
        rows = []
        try:
            for r in depths:
                runner.repeats = r
                t0 = time.monotonic()
                orig_scores = score_docs(runner, dev_docs, 'text')
                t2s_scores = dict(orig_scores)
                for d in dev_docs:
                    if d['has_trad']:
                        t2s_scores[d['id']] = runner.text_loss(d['t2s_text'])
                row = {
                    'repeats': r,
                    'effective_blocks': 2 + 4 * r,
                    'elapsed_seconds': round(time.monotonic() - t0, 2),
                    'orig_overall': aggregate_bucket(dev_docs, orig_scores),
                    't2s_overall': aggregate_bucket(t2s_docs, t2s_scores),
                    'orig_zh_general': aggregate_bucket(zh_docs, orig_scores),
                    't2s_zh_general': aggregate_bucket(zh_docs, t2s_scores),
                    'math_logic': aggregate_bucket(math_docs, orig_scores),
                    'code': aggregate_bucket(code_docs, orig_scores),
                }
                rows.append(row)
                print(
                    f'  [{name} | R={r}] orig_all={row["orig_overall"]["perplexity"]:.3f} '
                    f't2s_all={row["t2s_overall"]["perplexity"]:.3f} '
                    f't2s_zh={row["t2s_zh_general"]["perplexity"]:.3f} '
                    f'orig_acc={row["orig_overall"]["next_token_accuracy"]*100:.2f}% '
                    f'({row["elapsed_seconds"]}s)',
                    flush=True,
                )
        finally:
            del runner
            gc.collect()
            mx.clear_cache()
        scaling[name] = {'step': step_name, 'model_sha256': state['files']['model.safetensors'], 'rows': rows}
    return scaling


def run_m2_microbench(warmup=1, timed_steps=3):
    configs = [
        ('fp32_eager_mb1', 'fp32', False, 1, 64),
        ('fp32_compiled_mb1', 'fp32', True, 1, 64),
        ('bf16_mixed_compiled_mb2', 'bf16_mixed', True, 2, 32),
        ('fp16_mixed_compiled_mb2', 'fp16_mixed', True, 2, 32),
    ]
    context = 512
    repeats = 4
    rng = np.random.default_rng(20261207)
    out = {}

    for label, precision, compiled, mb, accum in configs:
        print(f'[m2_microbench] Running {label}...', flush=True)
        gc.collect()
        mx.clear_cache()
        mx.reset_peak_memory()
        mx.random.seed(1234)
        master = LoopLM('C')
        compute = LoopLM('C')
        optimizer = new_optimizer(6e-5)
        optimizer.init(master.trainable_parameters())
        mx.eval(master.state, optimizer.state)

        if precision in ('fp16_mixed', 'bf16_mixed'):
            target_dtype = mx.float16 if precision == 'fp16_mixed' else mx.bfloat16
            def loss_fn(model, ids, valid_vec, scale_arr):
                logits = model(ids[:, :-1], repeats)
                losses = nn.losses.cross_entropy(logits.astype(mx.float32), ids[:, 1:], reduction='none')
                active = mx.arange(losses.shape[1])[None, :] < valid_vec[:, None]
                return mx.sum(mx.where(active, losses, 0.0)) * scale_arr
            vg = nn.value_and_grad(compute, loss_fn)
            def step_core(c_params, ids, valid_vec, scale_arr):
                compute.update(c_params)
                loss, grad = vg(compute, ids, valid_vec, scale_arr)
                return loss, tree_map(lambda a: a.astype(mx.float32), grad)
        else:
            def loss_fn(model, ids, valid_vec, _scale_arr):
                logits = model(ids[:, :-1], repeats)
                losses = nn.losses.cross_entropy(logits, ids[:, 1:], reduction='none')
                active = mx.arange(losses.shape[1])[None, :] < valid_vec[:, None]
                return mx.sum(mx.where(active, losses, 0.0))
            vg = nn.value_and_grad(compute, loss_fn)
            def step_core(c_params, ids, valid_vec, scale_arr):
                compute.update(c_params)
                return vg(compute, ids, valid_vec, scale_arr)

        fwd_bwd = mx.compile(step_core) if compiled else step_core

        batches = []
        for _ in range(accum):
            ids_np = rng.integers(4, 8192, size=(mb, context + 1), dtype=np.int32)
            valids_np = np.full((mb,), context, dtype=np.int32)
            batches.append((mx.array(ids_np), mx.array(valids_np)))

        step_times = []
        loss_scale = 16.0 if precision == 'fp16_mixed' else 1.0
        for step_idx in range(warmup + timed_steps):
            t0 = time.monotonic()
            if precision == 'fp16_mixed':
                c_params = tree_map(lambda a: a.astype(mx.float16), master.parameters())
                scale_factor = loss_scale / (mb * context)
            elif precision == 'bf16_mixed':
                c_params = tree_map(lambda a: a.astype(mx.bfloat16), master.parameters())
                scale_factor = 1.0
            else:
                c_params = master.parameters()
                scale_factor = 1.0
            scale_arr = mx.array(scale_factor, dtype=mx.float32)

            acc_grad = None
            tot_loss = 0.0
            for ids_mx, valids_mx in batches:
                scaled_loss, grad_fp32 = fwd_bwd(c_params, ids_mx, valids_mx, scale_arr)
                acc_grad = grad_fp32 if acc_grad is None else tree_map(operator.add, acc_grad, grad_fp32)
                mx.eval(scaled_loss, acc_grad)
                tot_loss += float(scaled_loss.item()) / scale_factor

            count = mb * accum * context
            effective_scale = count * scale_factor
            gradients = tree_map(lambda g: g / effective_scale, acc_grad)
            gradients, norm = optim.clip_grad_norm(gradients, 1.0)
            mx.eval(norm, gradients)
            optimizer.update(master, gradients)
            mx.eval(master.state, optimizer.state)
            mx.synchronize()
            elapsed = time.monotonic() - t0
            if step_idx >= warmup:
                step_times.append(elapsed)

        peak_mib = mx.get_peak_memory() / 1024**2
        mean_sec = sum(step_times) / len(step_times)
        tok_s = (mb * accum * context) / mean_sec
        out[label] = {
            'precision': precision,
            'compiled': compiled,
            'micro_batch': mb,
            'accumulation': accum,
            'targets_per_step': mb * accum * context,
            'warmup_steps': warmup,
            'timed_steps': timed_steps,
            'step_seconds_list': [round(x, 3) for x in step_times],
            'mean_step_seconds': round(mean_sec, 3),
            'tokens_per_second': round(tok_s, 1),
            'peak_memory_mib': round(peak_mib, 1),
        }
        print(f'  [{label}] {tok_s:.1f} tok/s ({mean_sec:.2f} s/step), peak {peak_mib:.1f} MiB', flush=True)
        del master, compute, optimizer, batches
        gc.collect()
        mx.clear_cache()

    return out


def summarize_assistant_suites():
    sources = {
        'C300M-zh': (HERE / 'runs' / 'C300M-zh-SFT' / 'evaluations' / 'assistant-eval-summary.json', 'base'),
        'C300M-zh-SFT': (HERE / 'runs' / 'C300M-zh-SFT' / 'evaluations' / 'assistant-eval-summary.json', 'step-00000219'),
        'C500M-zh-pure': (HERE / 'runs' / 'C500M-zh-pure-SFT' / 'evaluations' / 'assistant-eval-summary.json', 'base'),
        'C500M-zh-pure-SFT': (HERE / 'runs' / 'C500M-zh-pure-SFT' / 'evaluations' / 'assistant-eval-summary.json', 'step-00000200'),
    }
    summary = {}
    for label, (path, key) in sources.items():
        data = read_json(path)['candidates'][key]
        w = data['round3_tasks']['writing']
        p10 = data['assistant_10prompt']
        summary[label] = {
            'source_json': path.relative_to(REPO_ROOT).as_posix(),
            'candidate_key': key,
            'reading_correct': data['round3_tasks']['reading']['correct'],
            'reading_items': data['round3_tasks']['reading']['items'],
            'writing_greedy_stop': w['greedy']['summary']['stop_token'] + w['greedy']['rewrite']['stop_token'],
            'writing_greedy_repeat': w['greedy']['summary']['repeat_loop'] + w['greedy']['rewrite']['repeat_loop'],
            'writing_sampled_stop': w['sampled']['summary']['stop_token'] + w['sampled']['rewrite']['stop_token'],
            'writing_sampled_repeat': w['sampled']['summary']['repeat_loop'] + w['sampled']['rewrite']['repeat_loop'],
            'assistant_10prompt': p10,
        }
    return summary


def main():
    configure_metal()
    tokenizer_path = DATA / TOKENIZER_FILE
    tokenizer = tokenize(tokenizer_path)
    docs_by_split = {
        'dev': load_lm_docs('dev'),
        'test': load_lm_docs('test'),
    }
    print(
        f'Loaded LM dev ({len(docs_by_split["dev"])} docs) and test ({len(docs_by_split["test"])} docs)',
        flush=True,
    )

    fertility = compute_tokenizer_fertility(tokenizer, docs_by_split)
    script_variants, doc_manifests = eval_script_variants(tokenizer, docs_by_split)
    r_scaling = eval_recurrence_scaling(tokenizer, docs_by_split['dev'])
    microbench = run_m2_microbench(warmup=1, timed_steps=3)
    assistant_suite = summarize_assistant_suites()

    report = {
        'generated_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'tokenizer_path': tokenizer_path.relative_to(REPO_ROOT).as_posix(),
        't2s_converter': 'macOS CoreFoundation CFStringTransform("Traditional-Simplified")',
        'tokenizer_fertility': fertility,
        'script_variant_lm': script_variants,
        'document_manifests': doc_manifests,
        'recurrence_scaling_dev': r_scaling,
        'm2_precision_microbench': microbench,
        'assistant_suite_summary': assistant_suite,
    }
    write_json(OUT_PATH, report)
    print(f'Wrote {OUT_PATH.relative_to(REPO_ROOT)}', flush=True)


if __name__ == '__main__':
    main()
