import hashlib
import itertools
import json
import os
import random
import re
import shutil
import tempfile
import unicodedata
from pathlib import Path

import ahocorasick
import numpy as np
import pyarrow.parquet as pq
import sentencepiece as spm

from benchmarks import CORE, EXTENDED, PUBLIC, json_rows, lm_path, protected_texts, public_paths, read_json


HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'LoopLM-data'
TEACHER = HERE.parent / 'LoopLM-Gemma-distillation'
DEFAULT_PACK = HERE / 'packed-C100M'
CONTINUATION_PACK = HERE / 'packed-C200M-round2'
ENRICHED_PACK = HERE / 'packed-C200M-enriched'
MIX = {'zh_general': 60, 'math_logic': 15, 'code': 10, 'instruction_qa': 10, 'synthetic': 5}
TOKENIZER_FILE = 'tokenizer/looplm-8192.model'
BRANCH_FILES = {'D1': 'D1-program-answers.jsonl', 'D2': 'D2-gemma-verified.jsonl'}
NON_ALNUM = re.compile(r'[\W_]+', re.UNICODE)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False, encoding='utf-8') as stream:
        temporary = Path(stream.name)
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def apportion(total, weights=MIX):
    # Cumulative boundaries keep the total exact and honor integer stream capacities.
    weight_total = sum(weights.values())
    cumulative = previous = 0
    parts = {}
    for domain, weight in weights.items():
        cumulative += weight
        boundary = total * cumulative // weight_total
        parts[domain] = boundary - previous
        previous = boundary
    return parts


def input_paths(bundle):
    yield bundle / TOKENIZER_FILE
    for domain in MIX:
        if domain == 'synthetic':
            for task in CORE:
                yield bundle / 'training' / 'synthetic' / 'core' / f'{task}.jsonl.gz'
        else:
            yield bundle / 'training' / 'pretrain' / f'{domain}.parquet'
    for split in ('dev', 'test'):
        yield lm_path(bundle, split)
        for track, tasks in (('core', CORE), ('extended', EXTENDED)):
            for task in tasks:
                yield bundle / 'benchmarks' / 'loopbench' / track / split / f'{task}.jsonl'
        for name in PUBLIC:
            yield from public_paths(bundle, name, split)
    public = bundle / 'benchmarks' / 'public'
    for name in ('chid', 'c3'):
        yield public / name / 'clue' / 'test1.1.json'
    for name in ('hellaswag', 'winogrande'):
        yield public / name / 'test.parquet'
    yield public / 'piqa' / 'tests.jsonl'


def verify_inputs(bundle, teacher):
    frozen = read_json(bundle / 'manifest.json')
    expected = {row['file']: row['sha256'] for row in frozen['files']}
    for path in dict.fromkeys(input_paths(bundle)):
        if digest(path) != expected[path.relative_to(bundle).as_posix()]:
            raise ValueError(f'Data file differs from the frozen manifest: {path}')
    branches = read_json(teacher / 'manifest.json')
    for name in BRANCH_FILES.values():
        if digest(teacher / name) != branches['output'][name]['sha256']:
            raise ValueError(f'Distillation file differs from its manifest: {name}')
    return {'data_manifest_sha256': digest(bundle / 'manifest.json'),
            'teacher_manifest_sha256': digest(teacher / 'manifest.json')}


def tokenize(path):
    sp = spm.SentencePieceProcessor(model_file=str(path))
    if sp.get_piece_size() != 8192 or (sp.bos_id(), sp.eos_id(), sp.pad_id()) != (1, 2, 3):
        raise ValueError('Expected the frozen 8,192-token LoopLM vocabulary')
    return sp


def normalized(text):
    return NON_ALNUM.sub('', unicodedata.normalize('NFKC', text).casefold())


def build_filter(bundle):
    index = ahocorasick.Automaton(ahocorasick.STORE_INTS)
    for text in protected_texts(bundle):
        text = normalized(text)
        if 24 <= len(text) < 64:
            index.add_word(text, 1)
        elif len(text) >= 64:
            last = len(text) - 64
            for offset in (0, last // 2, last):
                index.add_word(text[offset:offset + 64], 1)
    index.make_automaton()
    if len(index) == 0:
        raise ValueError('No holdout text was indexed')
    return index


def after_filter(text, index):
    return next(index.iter(normalized(text)), None) is None


def shuffled_parquet(path, seed):
    file = pq.ParquetFile(path)
    rng = random.Random(seed)
    groups = list(range(file.num_row_groups))
    rng.shuffle(groups)
    for group in groups:
        rows = file.read_row_group(group, columns=['id', 'text']).to_pylist()
        rng.shuffle(rows)
        for row in rows:
            yield row['id'], row['text']


def synthetic_documents(bundle):
    streams = (json_rows(bundle / 'training' / 'synthetic' / 'core' / f'{task}.jsonl.gz') for task in CORE)
    for group in itertools.zip_longest(*streams):
        for row in group:
            if row is not None:
                if row['split'] != 'train':
                    raise ValueError('A synthetic training shard contains a non-training row')
                yield row['id'], f'<|user|>\n{row["question"]}\n<|assistant|>\n{row["answer"]}'


def write_tokens(stream, tokens):
    stream.write(np.asarray(tokens, dtype='<u2').tobytes())


def file_entry(path, count):
    return {'file': path.name, 'targets': count, 'sha256': digest(path)}


def pack_domain(path, rows, count, sp, protected, reserved):
    records = {'matched_holdout_anchor': 0, 'reserved_teacher_question': 0, 'documents_used': 0}

    def filtered():
        for identifier, text in rows:
            if identifier in reserved:
                records['reserved_teacher_question'] += 1
            elif after_filter(text, protected):
                yield text
            else:
                records['matched_holdout_anchor'] += 1

    filled = 0
    with path.open('wb') as stream:
        write_tokens(stream, [sp.bos_id()])
        eligible = filtered()
        while filled < count:
            batch = list(itertools.islice(eligible, 160))
            if not batch:
                raise ValueError(f'{path.stem} exhausted at {filled:,} of {count:,} tokens')
            encoded = sp.encode(batch, out_type=int, num_threads=4)
            for text in encoded:
                if filled >= count:
                    break
                if text:
                    tokens = (text + [sp.eos_id()])[:count - filled]
                    write_tokens(stream, tokens)
                    filled += len(tokens)
                    records['documents_used'] += 1
    return {**file_entry(path, filled), 'screening': records}


def load_paired(teacher):
    d1, d2 = (list(json_rows(teacher / path)) for path in BRANCH_FILES.values())
    ids = {left['id'] for left in d1}
    if not d1 or len(ids) != len(d1) or len(d1) != len(d2):
        raise ValueError('The matched teacher files have invalid row counts')
    for left, right in zip(d1, d2, strict=True):
        if (left['split'] != 'train' or right['split'] != 'train'
                or any(left[field] != right[field] for field in ('id', 'prompt', 'answer'))):
            raise ValueError('The teacher and program examples are not paired')
    return {'D1': d1, 'D2': d2}, ids


def pack_teacher(path, rows, sp):
    length = 0
    with path.open('wb') as stream:
        write_tokens(stream, [sp.bos_id()])
        for row in rows:
            tokens = [sp.bos_id(), *sp.encode(row['text']), sp.eos_id()]
            write_tokens(stream, tokens)
            length += len(tokens)
    return {**file_entry(path, length), 'documents': len(rows)}


def make_pack(bundle, teacher, output, tokens, branch_tokens, seed, teacher_limit, *, base_targets=None):
    base = apportion(tokens) if base_targets is None else base_targets
    if output.exists():
        existing = read_pack(output)
        settings = (existing['pretrain_tokens'], existing['branch_tokens'], existing['seed'], existing['teacher_limit'])
        if (settings != (tokens, branch_tokens, seed, teacher_limit)
                or {name: row['base_targets'] for name, row in existing['domains'].items()} != base):
            raise ValueError('That pack already exists with different parameters. Use another --pack path.')
        print(f'Verified existing pack {output}', flush=True)
        return
    inputs = verify_inputs(bundle, teacher)
    sp = tokenize(bundle / TOKENIZER_FILE)
    reserve = apportion(branch_tokens)
    paired, reserved = load_paired(teacher)
    if teacher_limit > len(paired['D1']):
        raise ValueError('Requested more teacher records than the paired files contain')
    numeric = os.path.abspath(output)
    output = Path(numeric)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.packing-', dir=output.parent) as temp:
        directory = Path(temp)
        branches = {name: pack_teacher(directory / f'{name}.u16', rows[:teacher_limit], sp)
                    for name, rows in paired.items()}
        if max(item['targets'] for item in branches.values()) > branch_tokens:
            raise ValueError('Branch token budget must cover one pass over the selected teacher records')
        protected = build_filter(bundle)
        print(f'Indexed {len(protected):,} protected benchmark spans', flush=True)
        domains = {}
        for index, domain in enumerate(MIX):
            rows = (synthetic_documents(bundle) if domain == 'synthetic' else shuffled_parquet(
                bundle / 'training' / 'pretrain' / f'{domain}.parquet', seed + index))
            item = pack_domain(directory / f'{domain}.u16', rows, base[domain] + reserve[domain], sp, protected, reserved)
            item.update(base_targets=base[domain], reserved_targets=reserve[domain])
            domains[domain] = item
            print(f'{domain}: {item["targets"]:,} token targets, {item["screening"]}', flush=True)
        shutil.copyfile(bundle / TOKENIZER_FILE, directory / 'tokenizer.model')
        manifest = {'schema': 1, 'pretrain_tokens': tokens, 'branch_tokens': branch_tokens,
                    'seed': seed, 'teacher_limit': teacher_limit, **inputs,
                    'tokenizer_sha256': digest(directory / 'tokenizer.model'),
                    'screened_anchor_count': len(protected), 'domains': domains, 'teacher': branches}
        write_json(directory / 'manifest.json', manifest)
        directory.rename(output)
    print(f'Packed {tokens:,} base targets and {branch_tokens:,} reserved continuation targets in {output}', flush=True)


def copy_continuation_stream(previous, source, destination, offset):
    with previous.open('rb') as old, source.open('rb') as full:
        full.seek(2 * offset)
        while block := old.read(1024 * 1024):
            if full.read(len(block)) != block:
                raise ValueError(f'Rebuilt token stream differs from the prior pack: {previous}')
        # The last excluded target is the initial input token of the new stream.
        full.seek(-2, os.SEEK_CUR)
        with destination.open('wb') as new:
            shutil.copyfileobj(full, new, 1024 * 1024)


def make_continuation_pack(bundle, teacher, previous, output, tokens, branch_tokens, source=None):
    old = read_pack(previous)
    prior_hash = digest(previous / 'manifest.json')
    if output.exists():
        existing = read_pack(output)
        if (existing.get('supplements') or (existing.get('previous_pack_sha256'), existing['pretrain_tokens'],
                                           existing['branch_tokens']) != (prior_hash, tokens, branch_tokens)):
            raise ValueError('That pack already exists with different continuation parameters')
        print(f'Verified existing continuation pack {output}', flush=True)
        return

    offsets = {name: row.get('source_target_offset', 0) + row['targets'] for name, row in old['domains'].items()}
    base, reserve = apportion(tokens), apportion(branch_tokens)
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.continuation-', dir=output.parent) as name:
        directory = Path(name)
        if source is None:
            source = directory / 'source'
            combined = {domain: offset + base[domain] for domain, offset in offsets.items()}
            make_pack(bundle, teacher, source, sum(offsets.values()) + tokens, branch_tokens,
                      old['seed'], old['teacher_limit'], base_targets=combined)
        full = read_pack(source)
        if full.get('supplements'):
            raise ValueError('The rebuilt source pack must contain only the original corpus streams')
        for key in ('seed', 'teacher_limit', 'data_manifest_sha256', 'teacher_manifest_sha256', 'tokenizer_sha256'):
            if full[key] != old[key]:
                raise ValueError(f'The prior and rebuilt packs differ on {key}')

        result = directory / 'result'
        result.mkdir()
        domains = {}
        for domain, prior in old['domains'].items():
            offset = offsets[domain]
            targets = base[domain] + reserve[domain]
            row = full['domains'][domain]
            if row['targets'] != offset + targets or row.get('source_target_offset', 0):
                raise ValueError(f'Expected {offset + targets:,} targets in the rebuilt {domain} stream')
            destination = result / row['file']
            copy_continuation_stream(previous / prior['file'], source / row['file'],
                                     destination, prior.get('source_target_offset', 0))
            domains[domain] = {**file_entry(destination, targets), 'base_targets': base[domain],
                               'reserved_targets': reserve[domain], 'source_target_offset': offset,
                               'previous_stream_sha256': prior['sha256']}
            print(f'{domain}: verified and excluded {offset:,} earlier targets, packed {base[domain]:,} new targets',
                  flush=True)
        for entry in full['teacher'].values():
            shutil.copyfile(source / entry['file'], result / entry['file'])
        shutil.copyfile(source / 'tokenizer.model', result / 'tokenizer.model')
        manifest = {**full, 'pretrain_tokens': tokens, 'branch_tokens': branch_tokens, 'domains': domains,
                    'previous_pack_sha256': prior_hash, 'rebuilt_source_pack_sha256': digest(source / 'manifest.json')}
        write_json(result / 'manifest.json', manifest)
        read_pack(result)
        result.rename(output)
    print(f'Packed {tokens:,} new pretraining targets in {output}', flush=True)


def read_pack(path):
    info = read_json(path / 'manifest.json')
    if (info['schema'] != 1 or set(info['domains']) != set(MIX) or set(info['teacher']) != set(BRANCH_FILES)
            or digest(path / 'tokenizer.model') != info['tokenizer_sha256']):
        raise ValueError('Invalid packed-data manifest')
    supplements = info.get('supplements', {})
    if (set(supplements).intersection((*MIX, 'teacher'))
            or any(row['domain'] not in MIX or row['targets'] <= 0 for row in supplements.values())):
        raise ValueError('Invalid supplementary packed-data streams')
    for group in (info['domains'], info['teacher'], supplements):
        for row in group.values():
            file = path / row['file']
            if file.stat().st_size != 2 * (row['targets'] + 1) or digest(file) != row['sha256']:
                raise ValueError(f'Corrupt packed token stream: {file}')
    if (sum(row['base_targets'] for row in info['domains'].values())
            + sum(row['targets'] for row in supplements.values()) != info['pretrain_tokens']
            or sum(row['reserved_targets'] for row in info['domains'].values()) != info['branch_tokens']
            or any(row['targets'] != row['base_targets'] + row['reserved_targets'] for row in info['domains'].values())
            or any(row['documents'] != info['teacher_limit'] or row['targets'] > info['branch_tokens']
                   for row in info['teacher'].values())):
        raise ValueError('Packed token totals do not match the manifest')
    return info


def streams_for(pack, info, branch):
    if branch is None:
        streams = {name: (pack / row['file'], 0, row['base_targets']) for name, row in info['domains'].items()}
        streams.update({name: (pack / row['file'], 0, row['targets'])
                        for name, row in info.get('supplements', {}).items()})
        return streams
    teacher = info['teacher'].get(branch)
    background = info['branch_tokens'] - (0 if teacher is None else teacher['targets'])
    reserve = {name: row['reserved_targets'] for name, row in info['domains'].items()}
    mix = apportion(background, reserve)
    result = {name: (pack / row['file'], row['base_targets'], mix[name]) for name, row in info['domains'].items()}
    if teacher is not None:
        result['teacher'] = (pack / teacher['file'], 0, teacher['targets'])
    return result


class PackedMix:
    def __init__(self, streams, cursors=None):
        active = {name: value for name, value in streams.items() if value[2]}
        self.limits = {name: value[2] for name, value in active.items()}
        self.cursors = {name: 0 for name in active} if cursors is None else dict(cursors)
        if self.cursors.keys() != self.limits.keys() or any(not 0 <= used <= self.limits[key] for key, used in self.cursors.items()):
            raise ValueError('Checkpoint data cursors are incompatible with the current token pack')
        self.arrays = {name: np.memmap(path, dtype='<u2', mode='r', offset=2 * start, shape=(count + 1,))
                       for name, (path, start, count) in active.items()}
        self.remaining = sum(self.limits.values()) - sum(self.cursors.values())

    def batch(self, context, pad):
        available = (name for name, used in self.cursors.items() if used < self.limits[name])
        domain = min(available, key=lambda name: self.cursors[name] / self.limits[name])
        used = self.cursors[domain]
        length = min(context, self.limits[domain] - used)
        ids = np.full((1, context + 1), pad, dtype=np.int32)
        ids[0, :length + 1] = self.arrays[domain][used:used + length + 1]
        self.cursors[domain] += length
        self.remaining -= length
        return ids, length
