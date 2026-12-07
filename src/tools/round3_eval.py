import json
import shutil
import tempfile
from argparse import Namespace
from collections import Counter
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_unflatten

from benchmarks import json_rows, lm_path, parquet_rows
from corpus import DATA, TOKENIZER_FILE, PackedMix, digest, read_json, read_pack, streams_for, tokenize, write_json
from evaluator import Inference, eval_language_model, record_result, summarize_accuracy, summarize_loss
from model import configure_metal
from tools.curate_round3 import DEV, SELECTED, TASKS
from tools.round3_sources import BASE, FROZEN, MIXES, PACKS, TRAINING, verify_files
from trainer import checkpoint_state, new_config, resolve_checkpoint, schedule


PILOT_STEPS = 300
BASELINE = TRAINING / 'evaluations' / 'round3-baseline-C200M'


def frozen_data():
    path = FROZEN / 'manifest.json'
    info = read_json(path)
    verify_files(FROZEN, info['files'])
    return info, digest(path)


def preflight(output):
    configure_metal()
    product = mx.ones((2, 2), stream=mx.gpu) @ mx.ones((2, 2), stream=mx.gpu)
    if product.tolist() != [[2.0, 2.0], [2.0, 2.0]]:
        raise ValueError('Metal arithmetic did not return the expected result')
    base = checkpoint_state(BASE, optimizer=True)
    optimizer = tree_unflatten(list(mx.load(str(BASE / 'optimizer.safetensors')).items()))
    actual_steps = [int(item['step'].item()) for item in optimizer['states']]
    if actual_steps != [6104, 6104]:
        raise ValueError(f'Unexpected parent AdamW steps {actual_steps}')
    del optimizer
    frozen, dataset_sha = frozen_data()
    dev_sites = set(frozen['split']['heldout_site_names'])
    observed_sites = {row['site'] for row in parquet_rows(FROZEN / DEV, ['site'])}
    if dev_sites != observed_sites or any(row['site'] in dev_sites for row in parquet_rows(FROZEN / SELECTED, ['site'])):
        raise ValueError('Training websites and held-out websites overlap')

    configurations = {}
    for label, pack in PACKS.items():
        info = read_pack(pack)
        pack_sha = digest(pack / 'manifest.json')
        if info['round3_dataset_sha256'] != dataset_sha or info['round3_mix'] != MIXES[label]:
            raise ValueError('Continuation pack does not match the frozen selection')
        streams = streams_for(pack, info, None)
        counts = {name: row[2] for name, row in streams.items()}
        if counts != MIXES[label] or info['branch_tokens'] != 0:
            raise ValueError(f'Unexpected mixture in {label}')
        args = Namespace(command='continue', branch=None, variant=None, context=None, repeats=None,
                         accumulation=None, learning_rate=5e-5, warmup_fraction=0.02, seed=42,
                         checkpoint_every=100)
        config = new_config(args, info, pack_sha, base)
        if (config['prior_pretraining_tokens'], config['optimizer_step_offset'], config['total_tokens'],
                config['context'], config['repeats'], config['accumulation']) != (200_000_000, 6104, 100_000_000, 512, 4, 64):
            raise ValueError('Unexpected continuation configuration')
        batches = PackedMix(streams)
        for _ in range(PILOT_STEPS * config['accumulation']):
            ids, valid = batches.batch(config['context'], pad=3)
            if valid != config['context'] or ids.max() >= 8192:
                raise ValueError('Invalid token batch at the pilot boundary')
        pilot_targets = config['total_tokens'] - batches.remaining
        if pilot_targets != 9_830_400:
            raise ValueError('Pilot would see an unexpected target count')
        configurations[label] = {'pack': str(pack), 'pack_sha256': pack_sha, 'mix': counts,
                                 'pilot_targets': pilot_targets, 'pilot_cursors': dict(batches.cursors),
                                 'config': config, 'learning_rate_at_pilot_end': schedule(config, pilot_targets),
                                 'learning_rate_at_full_end': schedule(config, config['total_tokens'])}
    for domain in MIXES['zh']:
        smaller, larger = sorted(PACKS, key=lambda label: MIXES[label][domain])
        first = PACKS[smaller] / f'{domain}.u16'
        second = PACKS[larger] / f'{domain}.u16'
        with first.open('rb') as left, second.open('rb') as right:
            while chunk := left.read(1024 * 1024):
                if chunk != right.read(len(chunk)):
                    raise ValueError(f'The two mixes do not share the same {domain} prefix')
    report = {'network_denied': True, 'metal': mx.device_info(mx.gpu)['device_name'],
              'base': str(BASE), 'base_files': base['files'], 'base_adamw_tensor_steps': actual_steps,
              'round3_dataset_sha256': dataset_sha, 'available_disk_bytes': shutil.disk_usage(TRAINING).free,
              'heldout_web_sites': len(dev_sites), 'configurations': configurations}
    if output is not None:
        write_json(output, report)
    print(f'Offline {report["metal"]}: both packs passed, base AdamW step {actual_steps[0]}, '
          f'{configurations["zh"]["pilot_targets"]:,} targets per pilot, {len(dev_sites)} held-out web sites', flush=True)
    if output is not None:
        print(output.resolve(), flush=True)


def web_ppl(runner, write):
    accum = Counter()
    for row in parquet_rows(FROZEN / DEV, ['id', 'site', 'text', 'target_tokens']):
        count, loss, hits, size = runner.text_loss(row['text'])
        if count + 1 != row['target_tokens']:
            raise ValueError(f'Development token count changed for {row["id"]}')
        stats = {'tokens': count, 'loss': loss, 'correct': hits, 'utf8_bytes': size, 'documents': 1}
        accum.update(stats)
        write({'benchmark': 'zh_web_lm', 'id': row['id'], 'site': row['site'], **stats})
    return summarize_loss(accum)


def chinese_tasks(runner, write):
    reading = Counter()
    writing = Counter()
    for item in json_rows(FROZEN / TASKS):
        if item['kind'] == 'reading':
            scores, truncated = runner.score_options(item['prompt'], item['options'])
            if scores is None or truncated:
                raise ValueError(f'Cannot score the held-out reading prompt {item["id"]}')
            picked = max(range(len(scores)), key=lambda index: scores[index][0])
            record_result(reading, picked, item['gold'])
            write({'benchmark': 'zh_reading', 'id': item['id'], 'correct': picked == item['gold'],
                   'prediction': picked, 'gold': item['gold'], 'scores': [score for score, _ in scores]})
        else:
            response, reason = runner.generate(item['prompt'], 96)
            if reason == 'prompt_too_long':
                raise ValueError(f'Held-out writing prompt exceeds context: {item["id"]}')
            writing.update([(item['kind'], reason)])
            write({'benchmark': f'zh_{item["kind"]}', 'id': item['id'], 'response': response, 'finish_reason': reason})
    return {'reading': summarize_accuracy(reading), 'writing_finish_reasons': {
        kind: {reason: count for (task, reason), count in writing.items() if task == kind}
        for kind in ('summary', 'rewrite')}}


def evaluate(path, output):
    frozen, dataset_sha = frozen_data()
    checkpoint = resolve_checkpoint(path)
    state = checkpoint_state(checkpoint)
    config = state['config']
    parent = checkpoint_state(BASE)
    token_file = DATA / TOKENIZER_FILE
    if ((config['variant'], config['context'], config['repeats']) != ('C', 512, 4)
            or config['tokenizer_sha256'] != frozen['tokenizer_sha256'] or digest(token_file) != frozen['tokenizer_sha256']
            or digest(DATA / 'manifest.json') != config['data_manifest_sha256']):
        raise ValueError('Round three comparisons require the same C checkpoint settings and frozen tokenizer')
    if checkpoint != BASE:
        official_packs = {digest(pack / 'manifest.json') for pack in PACKS.values()}
        if (config.get('base_model_sha256') != parent['files']['model.safetensors']
                or config['pack_sha256'] not in official_packs):
            raise ValueError('Checkpoint does not descend from the prepared round three configuration')

    old_dev = lm_path(DATA, 'dev')
    hashes = {row['file']: row['sha256'] for row in read_json(DATA / 'manifest.json')['files']}
    if digest(old_dev) != hashes[old_dev.relative_to(DATA).as_posix()]:
        raise ValueError('Original development data differ from the frozen dataset')
    output = output.resolve()
    if output.is_dir():
        info = read_json(output / 'summary.json')
        if (info['model_sha256'] != state['files']['model.safetensors'] or info['round3_dataset_sha256'] != dataset_sha
                or info['results_sha256'] != digest(output / 'items.jsonl')):
            raise ValueError('Output exists with mismatched evaluation inputs')
        print(f'Verified existing evaluation {output}', flush=True)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    configure_metal()
    runner = Inference(checkpoint, config, tokenize(token_file), repeats=4)
    with tempfile.TemporaryDirectory(prefix='.round3-evaluation-', dir=output.parent) as scratch:
        folder = Path(scratch)
        predictions = folder / 'items.jsonl'
        with predictions.open('w', encoding='utf-8') as handle:
            def write(row):
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')

            web = web_ppl(runner, write)
            print(f'Web dev PPL {web["perplexity"]:.4f}, {web["tokens"]:,} targets', flush=True)
            old = eval_language_model(runner, DATA, 'dev', None, write)
            tasks = chinese_tasks(runner, write)
        report = {'checkpoint': str(checkpoint), 'model_sha256': state['files']['model.safetensors'],
                  'network_denied': True, 'context': 512, 'repeats': 4, 'writing_max_new_tokens': 96,
                  'round3_dataset_sha256': dataset_sha, 'legacy_dev_sha256': digest(old_dev),
                  'stage_steps': state['step'], 'stage_tokens': state['tokens'],
                  'cumulative_pretraining_tokens': config.get('prior_pretraining_tokens', 0) + state['tokens'],
                  'web_dev': web, 'original_lm_dev': old, 'chinese_tasks': tasks, 'results_sha256': digest(predictions)}
        if checkpoint != BASE and (BASELINE / 'summary.json').is_file():
            baseline = read_json(BASELINE / 'summary.json')
            if baseline['model_sha256'] != parent['files']['model.safetensors'] or baseline['round3_dataset_sha256'] != dataset_sha:
                raise ValueError('Baseline evaluation is from different inputs')
            original_ppl = old['overall']['perplexity'] / baseline['original_lm_dev']['overall']['perplexity']
            web_ppl_ratio = web['perplexity'] / baseline['web_dev']['perplexity']
            report['relative_to_base'] = {'web_ppl_change': web_ppl_ratio - 1, 'original_ppl_change': original_ppl - 1,
                                          'web_improvement_reaches_reference': web_ppl_ratio <= 0.97}
        write_json(folder / 'summary.json', report)
        folder.rename(output)
    print(f'Original LM dev PPL {old["overall"]["perplexity"]:.4f}; '
          f'reading {tasks["reading"]["correct"]}/{tasks["reading"]["items"]}', flush=True)
    print(output / 'summary.json', flush=True)
