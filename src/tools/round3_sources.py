import argparse
import itertools
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


TRAINING = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TRAINING))
from benchmarks import parquet_rows
from corpus import (DATA, DEFAULT_PACK, ENRICHED_PACK, MIX, TEACHER, TOKENIZER_FILE, after_filter,
                    build_filter, digest, file_entry, load_paired, read_json, read_pack,
                    shuffled_parquet, synthetic_documents, tokenize, verify_inputs, write_json, write_tokens)
from sft_data import used_by_enriched
from supplements import read_supplement, shorten_stream


WORK = TRAINING.parents[1] / 'work' / 'looplm_offline' / 'round3'
RAW = TRAINING.parent / 'LoopLM-corpus-round3'
LEGACY = WORK / 'legacy'
FROZEN = TRAINING / 'round3-data'
BASE = TRAINING / 'runs' / 'C200M-enriched' / 'checkpoints' / 'step-00003052'
PACKS = {label: TRAINING / f'packed-C300M-{label}' for label in ('zh', 'control')}
MIXES = {
    'zh': dict(zh_general=15_000_000, math_logic=8_000_000, code=5_000_000,
               instruction_qa=10_000_000, synthetic=2_000_000, zh_web=60_000_000),
    'control': dict(zh_general=12_000_000, math_logic=15_000_000, code=10_000_000,
                    instruction_qa=10_000_000, synthetic=5_000_000, zh_web=48_000_000),
}
CORPUS_SEED = 20261203
COMPARISON = 'comparison.parquet'
COMPARISON_SCHEMA = pa.schema([('id', pa.string()), ('domain', pa.string()),
                               ('partition', pa.string()), ('text', pa.string())])


def verify_files(folder, files):
    for relative, item in files.items():
        path = folder / relative
        if path.stat().st_size != item['bytes'] or digest(path) != item['sha256']:
            raise ValueError(f'File differs from its manifest: {path}')


def checksums(paths):
    return {path.name: {'bytes': path.stat().st_size, 'sha256': digest(path)} for path in paths}


def check_prefix(path, pack, entry):
    with path.open('rb') as full, (pack / entry['file']).open('rb') as earlier:
        full.seek(2 * entry.get('source_target_offset', 0))
        while chunk := earlier.read(1024 * 1024):
            if full.read(len(chunk)) != chunk:
                raise ValueError(f'Old token prefix differs for {pack.name}/{entry["file"]}')


def encode_old_and_new(domain, rows, previous, older, output, writer, sp, protected, reserved):
    old_path = output / f'{domain}.old'
    new_path = output / f'{domain}.u16'
    used_until = previous.get('source_target_offset', 0) + previous['targets']
    requested = max(mix[domain] for mix in MIXES.values())
    old_count = new_count = discarded_tail = 0
    details = Counter()
    eligible = ((identifier, text) for identifier, text in rows
                if identifier not in reserved and after_filter(text, protected))
    with old_path.open('wb') as old, new_path.open('wb') as new:
        write_tokens(old, [sp.bos_id()])
        write_tokens(new, [sp.bos_id()])
        while new_count < requested and (batch := list(itertools.islice(eligible, 192))):
            texts = [text for _, text in batch]
            pieces = sp.encode(texts, out_type=int, num_threads=4)
            scored = []
            for (identifier, text), ids in zip(batch, pieces, strict=True):
                if not ids:
                    continue
                ids.append(sp.eos_id())
                if old_count < used_until:
                    retained = min(used_until - old_count, len(ids))
                    write_tokens(old, ids[:retained])
                    old_count += retained
                    discarded_tail += len(ids) - retained
                    partition = 'old'
                else:
                    retained = min(requested - new_count, len(ids))
                    write_tokens(new, ids[:retained])
                    new_count += retained
                    partition = 'round3_legacy'
                details[partition] += 1
                scored.append({'id': identifier, 'domain': domain, 'partition': partition, 'text': text})
                if new_count == requested:
                    break
            if scored:
                writer.write_table(pa.Table.from_pylist(scored, schema=COMPARISON_SCHEMA))
    if (old_count, new_count) != (used_until, requested):
        raise ValueError(f'Cannot fill {domain}: {old_count:,} old and {new_count:,} new targets')
    check_prefix(old_path, DEFAULT_PACK, older)
    check_prefix(old_path, ENRICHED_PACK, previous)
    old_path.unlink()
    return {**file_entry(new_path, new_count), 'preceding_targets': old_count,
            'excluded_boundary_document_tail': discarded_tail, 'documents': dict(details)}


def add_supplement_history(previous, sp, writer):
    supplement = TRAINING.parent / 'LoopLM-corpus-supplement'
    metadata, files, source_sha = read_supplement(supplement, previous)
    if source_sha != previous['supplement_selection']['corpus_sha256']:
        raise ValueError('Round two supplement manifest differs')
    ids = used_by_enriched(previous, metadata, files, sp)
    kept = 0
    for name, path in files.items():
        scanned = ({'id': row['id'], 'domain': name, 'partition': 'old', 'text': row['text']}
                   for row in parquet_rows(path, ['id', 'text']) if row['id'] in ids)
        while batch := list(itertools.islice(scanned, 1024)):
            writer.write_table(pa.Table.from_pylist(batch, schema=COMPARISON_SCHEMA))
            kept += len(batch)
    if kept != len(ids):
        raise ValueError('Could not recover the earlier supplementary rows')
    return kept


def prepare_legacy():
    earlier = read_pack(DEFAULT_PACK)
    previous = read_pack(ENRICHED_PACK)
    previous_sha = digest(ENRICHED_PACK / 'manifest.json')
    if previous['previous_pack_sha256'] != digest(DEFAULT_PACK / 'manifest.json'):
        raise ValueError('The previous two packs do not form one training lineage')
    inputs = verify_inputs(DATA, TEACHER)
    if any(earlier[key] != item or previous[key] != item for key, item in inputs.items()):
        raise ValueError('The source bundle does not match the earlier two rounds')
    if LEGACY.is_dir():
        info = read_json(LEGACY / 'manifest.json')
        if info['previous_pack_sha256'] != previous_sha:
            raise ValueError('Legacy streams were built from a different base')
        verify_files(LEGACY, info['files'])
        print('Verified existing original-domain continuation streams', flush=True)
        return
    WORK.mkdir(parents=True, exist_ok=True)
    sp = tokenize(DATA / TOKENIZER_FILE)
    protected = build_filter(DATA)
    _, reserved = load_paired(TEACHER)
    with tempfile.TemporaryDirectory(prefix='.legacy-', dir=WORK) as scratch:
        staging = Path(scratch)
        streams = {}
        with pq.ParquetWriter(staging / COMPARISON, COMPARISON_SCHEMA, compression='zstd') as writer:
            for index, domain in enumerate(MIX):
                rows = (synthetic_documents(DATA) if domain == 'synthetic' else shuffled_parquet(
                    DATA / 'training' / 'pretrain' / f'{domain}.parquet', previous['seed'] + index))
                result = encode_old_and_new(domain, rows, previous['domains'][domain],
                                            earlier['domains'][domain], staging, writer, sp, protected, reserved)
                streams[domain] = result
                print(f'{domain}: checked {result["preceding_targets"]:,} earlier targets, '
                      f'packed {result["targets"]:,} new targets', flush=True)
            old_supplement_rows = add_supplement_history(previous, sp, writer)
        info = {**inputs, 'previous_pack_sha256': previous_sha,
                'tokenizer_sha256': digest(DATA / TOKENIZER_FILE), 'streams': streams,
                'prior_supplement_rows': old_supplement_rows,
                'files': checksums(staging.iterdir())}
        write_json(staging / 'manifest.json', info)
        staging.rename(LEGACY)


def pack_round3():
    legacy = read_json(LEGACY / 'manifest.json')
    curated = read_json(FROZEN / 'manifest.json')
    verify_files(LEGACY, legacy['files'])
    verify_files(FROZEN, curated['files'])
    parent = read_json(BASE / 'state.json')
    previous_sha = digest(ENRICHED_PACK / 'manifest.json')
    if (legacy['previous_pack_sha256'] != previous_sha or parent['config']['pack_sha256'] != previous_sha
            or parent['config']['tokenizer_sha256'] != legacy['tokenizer_sha256']
            or curated['legacy_sha256'] != digest(LEGACY / 'manifest.json')
            or curated['tokenizer_sha256'] != legacy['tokenizer_sha256']):
        raise ValueError('Round three corpus and earlier checkpoint do not share a verified lineage')
    selected_sha = digest(FROZEN / 'manifest.json')
    for label, mix in MIXES.items():
        output = PACKS[label]
        if output.is_dir():
            info = read_pack(output)
            if info['round3_dataset_sha256'] != selected_sha or info['round3_mix'] != mix:
                raise ValueError(f'{label} was packed with different sources or proportions')
            print(f'Verified existing {output}', flush=True)
            continue
        with tempfile.TemporaryDirectory(prefix=f'.packing-round3-{label}-', dir=TRAINING) as scratch:
            staging = Path(scratch)
            domains = {}
            for domain in MIX:
                source = legacy['streams'][domain]
                destination = staging / source['file']
                shorten_stream(LEGACY / source['file'], destination, mix[domain])
                domains[domain] = {**file_entry(destination, mix[domain]), 'base_targets': mix[domain],
                                   'reserved_targets': 0, 'source_target_offset': source['preceding_targets']
                                   + source['excluded_boundary_document_tail']}
            web = staging / 'zh_web.u16'
            shorten_stream(FROZEN / 'zh_web.u16', web, mix['zh_web'])
            teachers = {}
            for branch in ('D1', 'D2'):
                file = staging / f'{branch}.u16'
                with file.open('wb') as stream:
                    write_tokens(stream, [1])
                teachers[branch] = {**file_entry(file, 0), 'documents': 0}
            shutil.copyfile(DATA / TOKENIZER_FILE, staging / 'tokenizer.model')
            info = {key: legacy[key] for key in ('data_manifest_sha256', 'teacher_manifest_sha256',
                                                 'tokenizer_sha256', 'previous_pack_sha256')}
            info.update(schema=1, seed=CORPUS_SEED, pretrain_tokens=sum(mix.values()), branch_tokens=0,
                        teacher_limit=0, round3_dataset_sha256=selected_sha, round3_mix=mix,
                        domains=domains, teacher=teachers,
                        supplements={'zh_web': {**file_entry(web, mix['zh_web']), 'domain': 'zh_general'}})
            write_json(staging / 'manifest.json', info)
            read_pack(staging)
            staging.rename(output)
        print(f'Packed {label}: {sum(mix.values()):,} new targets in {output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Rebuild legacy streams or assemble the two final continuation packs')
    parser.add_argument('phase', choices=('legacy', 'pack'))
    (prepare_legacy if parser.parse_args().phase == 'legacy' else pack_round3)()
