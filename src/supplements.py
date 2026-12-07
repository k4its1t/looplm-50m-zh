import hashlib
import itertools
import random
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

from benchmarks import CORE, parquet_rows
from corpus import (apportion, digest, file_entry, read_json, read_pack,
                    shuffled_parquet, tokenize, write_json, write_tokens)


SEED = 20261202


def group_examples(rows, budget, tokenizer, stats):
    for identifier, text in rows:
        tokens = tokenizer.encode(text) + [tokenizer.eos_id()]
        if len(tokens) > budget - stats['target_tokens']:
            break
        stats['target_tokens'] += len(tokens)
        stats['records'] += 1
        stats['identifiers'].update((identifier + '\n').encode())
        yield identifier, tokens
        if stats['target_tokens'] == budget:
            break


def pack_groups(path, domain, groups, tokenizer):
    stats = {name: {'records': 0, 'target_tokens': 0, 'identifiers': hashlib.sha256()} for name in groups}
    streams = [group_examples(rows, budget, tokenizer, stats[name])
               for name, (rows, budget) in groups.items()]
    with path.open('wb') as stream:
        write_tokens(stream, [tokenizer.bos_id()])
        for batch in itertools.zip_longest(*streams):
            for entry in batch:
                if entry is not None:
                    write_tokens(stream, entry[1])
    for group in stats.values():
        group['selected_id_sequence_sha256'] = group.pop('identifiers').hexdigest()
    targets = sum(group['target_tokens'] for group in stats.values())
    return {**file_entry(path, targets), 'domain': domain, 'groups': stats}


def shorten_stream(source, destination, targets):
    remaining = 2 * (targets + 1)
    with source.open('rb') as old, destination.open('wb') as new:
        while remaining:
            part = old.read(min(remaining, 1024 * 1024))
            if not part:
                raise ValueError(f'Unexpected end of primary stream: {source}')
            new.write(part)
            remaining -= len(part)


def reasoning_groups(path, budget):
    rows = defaultdict(list)
    for record in parquet_rows(path, ['id', 'task', 'text']):
        rows[record['task']].append((record['id'], record['text']))
    quotas = apportion(budget, {task: 1 for task in CORE})
    rng = random.Random(SEED)
    for task in CORE:
        rng.shuffle(rows[task])
    return {task: (rows[task], quotas[task]) for task in CORE}


def math_groups(files, metadata, budget):
    translations = min(budget // 2, metadata['gsm8k_zh']['target_tokens'])
    return {'gsm8k_zh': (shuffled_parquet(files['gsm8k_zh'], SEED), translations),
            'calc_ape210k': (shuffled_parquet(files['calc_ape210k'], SEED + 1), budget - translations)}


def read_supplement(supplement, primary):
    sources = supplement / 'manifest.json'
    corpus = read_json(sources)
    if (corpus['schema'] != 1 or any(corpus[key] != primary[key]
                                   for key in ('tokenizer_sha256', 'data_manifest_sha256'))):
        raise ValueError('Supplement corpus uses a different frozen tokenizer or dataset')
    declared = corpus['tables']
    files = {name: supplement / entry['file'] for name, entry in declared.items()}
    if any(digest(path) != declared[name]['sha256'] for name, path in files.items()):
        raise ValueError('Supplement corpus file checksum mismatch')
    return corpus, files, digest(sources)


def prepare_enriched_pack(base, supplement, output, math_tokens, reasoning_tokens):
    primary = read_pack(base)
    if not primary.get('previous_pack_sha256') or primary.get('supplements'):
        raise ValueError('Use the primary continuation pack as the source')
    corpus, files, source_digest = read_supplement(supplement, primary)
    settings = {'base_pack_sha256': digest(base / 'manifest.json'), 'corpus_sha256': source_digest,
                'math_budget': math_tokens, 'reasoning_budget': reasoning_tokens, 'seed': SEED}
    if output.exists():
        if read_pack(output).get('supplement_selection') != settings:
            raise ValueError('That output already exists with different choices')
        print(f'Verified existing supplemented pack {output}', flush=True)
        return
    if (math_tokens > primary['domains']['math_logic']['base_targets']
            or reasoning_tokens > primary['domains']['synthetic']['base_targets']):
        raise ValueError('Supplement budgets must fit the original domain targets')

    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = tokenize(base / 'tokenizer.model')
    with tempfile.TemporaryDirectory(prefix='.enriched-', dir=output.parent) as temp:
        folder = Path(temp)
        supplements = {
            'math_supplement': pack_groups(folder / 'math_supplement.u16', 'math_logic',
                                            math_groups(files, corpus['tables'], math_tokens), tokenizer),
            'reasoning_supplement': pack_groups(folder / 'reasoning_supplement.u16', 'synthetic',
                                                reasoning_groups(files['reasoning'], reasoning_tokens), tokenizer),
        }
        domains = {name: dict(row) for name, row in primary['domains'].items()}
        replacements = {entry['domain']: entry['targets'] for entry in supplements.values()}
        for name, row in domains.items():
            source = base / row['file']
            destination = folder / row['file']
            if name in replacements:
                count = replacements[name]
                row['base_targets'] -= count
                shorten_stream(source, destination, row['base_targets'] + row['reserved_targets'])
                row.update(file_entry(destination, row['base_targets'] + row['reserved_targets']))
            else:
                shutil.copyfile(source, destination)
        for entry in primary['teacher'].values():
            shutil.copyfile(base / entry['file'], folder / entry['file'])
        shutil.copyfile(base / 'tokenizer.model', folder / 'tokenizer.model')
        manifest = {**primary, 'domains': domains, 'supplements': supplements, 'supplement_selection': settings}
        write_json(folder / 'manifest.json', manifest)
        read_pack(folder)
        folder.rename(output)
    for name, row in supplements.items():
        print(f'{name}: {row["targets"]:,} new targets, {sum(x["records"] for x in row["groups"].values()):,} records', flush=True)
    print(f'Prepared {primary["pretrain_tokens"]:,} continuation targets in {output}', flush=True)
