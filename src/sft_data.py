import hashlib
import json
import random
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks import CORE
from corpus import HERE, digest, read_json, read_pack, shuffled_parquet, tokenize, write_json, write_tokens
from supplements import group_examples, math_groups, read_supplement, reasoning_groups


SFT_PACK = HERE / 'packed-SFT-pilot'
SFT_FORMAT = 'assistant_sft'
SEED = 20261203
MATH_EXAMPLES = 2000
REASONING_PER_TASK = 1000
FILE_NAMES = ('tokens.u16', 'index.u32', 'selection.jsonl', 'tokenizer.model')
ASSISTANT_SEPARATOR = '\n<|assistant|>\n'


def used_by_enriched(enriched, metadata, files, tokenizer):
    settings = enriched['supplement_selection']
    groups = {
        'math_supplement': math_groups(files, metadata['tables'], settings['math_budget']),
        'reasoning_supplement': reasoning_groups(files['reasoning'], settings['reasoning_budget']),
    }
    used = set()
    for name, components in groups.items():
        for task, (rows, budget) in components.items():
            stats = {'records': 0, 'target_tokens': 0, 'identifiers': hashlib.sha256()}
            selected = {identifier for identifier, _ in group_examples(rows, budget, tokenizer, stats)}
            stats['selected_id_sequence_sha256'] = stats.pop('identifiers').hexdigest()
            expected = enriched['supplements'][name]['groups'][task]
            if stats != expected or len(selected) != stats['records'] or used.intersection(selected):
                raise ValueError(f'Could not reproduce enriched pretraining selection for {task}')
            used.update(selected)
    return used


def select_examples(rows, task, quota, excluded, tokenizer):
    selected = []
    for identifier, text in rows:
        if identifier in excluded:
            continue
        prompt, delimiter, answer = text.partition(ASSISTANT_SEPARATOR)
        if not delimiter or not answer or not prompt.startswith('<|user|>\n'):
            raise ValueError(f'Invalid question-answer record {identifier}')
        prefix = tokenizer.encode(prompt + delimiter)
        full = tokenizer.encode(text)
        if not 0 < len(prefix) < len(full) <= 511 or full[:len(prefix)] != prefix:
            continue
        ids = [tokenizer.bos_id(), *full, tokenizer.eos_id()]
        first_answer = len(prefix) + 1
        selected.append((identifier, task, ids, first_answer))
        if len(selected) == quota:
            return selected
    raise ValueError(f'Could not select {quota:,} unused examples for {task}')


def prepare_sft(enriched_path, supplement, output):
    enriched = read_pack(enriched_path)
    corpus, files, corpus_hash = read_supplement(supplement, enriched)
    settings = {'enriched_pack_sha256': digest(enriched_path / 'manifest.json'),
                'supplement_corpus_sha256': corpus_hash, 'seed': SEED,
                'math_examples': MATH_EXAMPLES, 'reasoning_examples_per_task': REASONING_PER_TASK}
    if enriched.get('supplement_selection', {}).get('corpus_sha256') != corpus_hash:
        raise ValueError('The enriched pack was built using a different corpus')
    if output.exists():
        existing = read_sft_pack(output)
        if existing['selection'] != settings:
            raise ValueError('That SFT pack already exists with different inputs')
        print(f'Verified existing SFT pack {output}', flush=True)
        return

    tokenizer_file = enriched_path / 'tokenizer.model'
    tokenizer = tokenize(tokenizer_file)
    excluded = used_by_enriched(enriched, corpus, files, tokenizer)
    rng = random.Random(SEED)
    examples = select_examples(shuffled_parquet(files['calc_ape210k'], SEED), 'math_word_problem',
                               MATH_EXAMPLES, excluded, tokenizer)
    for task, (rows, _) in reasoning_groups(files['reasoning'], settings['reasoning_examples_per_task'] * len(CORE)).items():
        rng.shuffle(rows)
        examples.extend(select_examples(rows, task, REASONING_PER_TASK, excluded, tokenizer))
    identifiers = {example[0] for example in examples}
    if len(identifiers) != len(examples) or identifiers.intersection(excluded):
        raise ValueError('Duplicate or previously selected SFT example')
    rng.shuffle(examples)

    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.sft-', dir=output.parent) as name:
        folder = Path(name)
        offset = answer_targets = 0
        tasks = Counter()
        index = []
        with (folder / 'tokens.u16').open('wb') as data, (folder / 'selection.jsonl').open('w', encoding='utf-8') as log:
            for identifier, task, ids, first_answer in examples:
                length = len(ids)
                target_count = length - first_answer
                write_tokens(data, ids)
                index.append((offset, length, first_answer))
                entry = {'id': identifier, 'task': task, 'prompt_tokens': first_answer - 1,
                         'answer_targets_including_eos': target_count}
                log.write(json.dumps(entry, ensure_ascii=False) + '\n')
                offset += length
                answer_targets += target_count
                tasks[task] += 1
        np.asarray(index, dtype='<u4').tofile(folder / 'index.u32')
        shutil.copyfile(tokenizer_file, folder / 'tokenizer.model')
        info = {
            'schema': 1, 'format': SFT_FORMAT, 'selection': settings,
            'tokenizer_sha256': enriched['tokenizer_sha256'],
            'data_manifest_sha256': enriched['data_manifest_sha256'],
            'examples': len(examples), 'examples_by_task': dict(tasks), 'encoded_tokens_including_bos': offset,
            'max_input_tokens': max(len(ids) - 1 for _, _, ids, _ in examples),
            'supervised_targets': answer_targets,
            'excluded_enriched_examples': len(excluded), 'selected_enriched_overlap': 0,
            'files': {file: digest(folder / file) for file in FILE_NAMES},
        }
        write_json(folder / 'manifest.json', info)
        SFTBatches(folder, read_sft_pack(folder), context=512)
        folder.rename(output)
    print(f'Packed {len(examples):,} examples with {answer_targets:,} answer targets in {output}', flush=True)


def read_sft_pack(path):
    info = read_json(path / 'manifest.json')
    if info['schema'] != 1 or info.get('format') != SFT_FORMAT or set(info['files']) != set(FILE_NAMES):
        raise ValueError('Invalid supervised fine-tuning pack')
    for name, expected in info['files'].items():
        if digest(path / name) != expected:
            raise ValueError(f'SFT pack checksum mismatch: {name}')
    if (info['tokenizer_sha256'] != info['files']['tokenizer.model']
            or (path / 'tokens.u16').stat().st_size != 2 * info['encoded_tokens_including_bos']
            or (path / 'index.u32').stat().st_size != 12 * info['examples']):
        raise ValueError('SFT pack token or record counts disagree')
    return info


class SFTBatches:
    def __init__(self, pack, info, context, cursors=None):
        self.tokens = np.memmap(pack / 'tokens.u16', mode='r', dtype='<u2')
        self.index = np.memmap(pack / 'index.u32', mode='r', dtype='<u4', shape=(info['examples'], 3))
        offsets, lengths, first = np.asarray(self.index, dtype=np.int64).T
        ends = offsets + lengths
        counts = lengths - first
        cursor = 0 if cursors is None else cursors.get('examples')
        if (info['examples'] <= 0 or type(cursor) is not int or not 0 <= cursor <= len(offsets)
                or offsets[0] != 0 or not np.array_equal(offsets[1:], ends[:-1]) or ends[-1] != len(self.tokens)
                or np.any(first < 2) or np.any(counts < 2)
                or lengths.max() - 1 != info['max_input_tokens'] or info['max_input_tokens'] > context
                or counts.sum() != info['supervised_targets']
                or np.any(self.tokens[offsets] != 1) or np.any(self.tokens[ends - 1] != 2)
                or self.tokens.max() >= 8192):
            raise ValueError('Invalid answer boundary, context limit or checkpoint cursor')
        self.cursors = {'examples': cursor}
        self.remaining = int(counts[cursor:].sum())

    def batch(self, context, pad):
        offset, length, first_answer = map(int, self.index[self.cursors['examples']])
        self.cursors['examples'] += 1
        self.remaining -= length - first_answer
        return np.array(self.tokens[offset:offset + length][None], dtype=np.int32), first_answer
