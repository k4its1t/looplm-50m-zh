#!/usr/bin/env python3
"""Build a 100% offline 200M-token pure Simplified Chinese continuation pack."""
import argparse
import ctypes
import itertools
import json
import random
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from benchmarks import parquet_rows
from corpus import DATA, TOKENIZER_FILE, after_filter, build_filter, digest, file_entry, read_json, tokenize, write_json, write_tokens
from tools.build_zh_assistant_sft import (
    DISTILLED_PATH,
    MD_TABLE_OR_CODE_RE,
    SPAM_PROMO_RE,
    SUPPLEMENT,
    URL_EMAIL_CONTACT_RE,
    build_round3_dev_filter,
    clean_text_basic,
)
from tools.curate_round3 import PAGE_ARTIFACTS


ROUND3_CORPUS = HERE.parent / 'LoopLM-corpus-round3'
ROUND3_DATA = HERE / 'round3-data'
OUTPUT_PACK = HERE / 'packed-C500M-zh-pure'
SEED = 20261205
TOTAL_TOKENS = 200_000_000
WEB_TARGET = 80_000_000
QA_TARGET = 4_000_000
HAN_RE = re.compile(r'[\u4e00-\u9fff]')

# macOS CoreFoundation Traditional-to-Simplified converter (100% offline)
_CF = ctypes.CDLL('/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation')
_CF.CFStringCreateWithCString.restype = ctypes.c_void_p
_CF.CFStringCreateWithCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
_CF.CFStringCreateMutableCopy.restype = ctypes.c_void_p
_CF.CFStringCreateMutableCopy.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_void_p]
_CF.CFStringTransform.restype = ctypes.c_bool
_CF.CFStringTransform.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_bool]
_CF.CFStringGetCString.restype = ctypes.c_bool
_CF.CFStringGetCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32]
_CF.CFStringGetLength.restype = ctypes.c_long
_CF.CFStringGetLength.argtypes = [ctypes.c_void_p]
_CF.CFStringGetMaximumSizeForEncoding.restype = ctypes.c_long
_CF.CFStringGetMaximumSizeForEncoding.argtypes = [ctypes.c_long, ctypes.c_uint32]
_CF.CFRelease.argtypes = [ctypes.c_void_p]

_KCF_UTF8 = 0x08000100
_TRANSFORM_NAME = _CF.CFStringCreateWithCString(None, b'Traditional-Simplified', _KCF_UTF8)


def t2s(text):
    if not text:
        return text
    raw = text.encode('utf-8')
    src = _CF.CFStringCreateWithCString(None, raw, _KCF_UTF8)
    if not src:
        return text
    mut = _CF.CFStringCreateMutableCopy(None, 0, src)
    _CF.CFRelease(src)
    if not mut:
        return text
    try:
        ok = _CF.CFStringTransform(mut, None, _TRANSFORM_NAME, False)
        if not ok:
            return text
        n_chars = _CF.CFStringGetLength(mut)
        max_bytes = _CF.CFStringGetMaximumSizeForEncoding(n_chars, _KCF_UTF8) + 1
        buf = ctypes.create_string_buffer(max(max_bytes, len(raw) * 2 + 64))
        if _CF.CFStringGetCString(mut, buf, len(buf), _KCF_UTF8):
            return buf.value.decode('utf-8', errors='ignore')
        return text
    finally:
        _CF.CFRelease(mut)


def self_check_t2s():
    out = t2s('臺灣軟體歷史計畫')
    if out != '台湾软体历史计划':
        raise RuntimeError(f'CFStringTransform T2S self-check failed: {out!r}')


def clean_web_candidate(text):
    text = clean_text_basic(text)
    if len(text) < 180 or len(text) > 16000:
        return None
    if URL_EMAIL_CONTACT_RE.search(text) or SPAM_PROMO_RE.search(text):
        return None
    if any(pat.search(text) for pat in PAGE_ARTIFACTS.values()):
        return None
    sc = t2s(text)
    if len(HAN_RE.findall(sc)) / max(1, len(sc)) < 0.65:
        return None
    return sc


def pack_stream(path, doc_iter, target_tokens, sp, data_filter, r3_filter, *, cycle=False):
    filled = 0
    docs_used = 0
    filtered_anchor = 0
    buffered_docs = [] if cycle else None
    t0 = time.monotonic()

    def iter_source():
        for raw_doc in doc_iter:
            if after_filter(raw_doc, data_filter) and after_filter(raw_doc, r3_filter):
                if buffered_docs is not None:
                    buffered_docs.append(raw_doc)
                yield raw_doc
            else:
                nonlocal filtered_anchor
                filtered_anchor += 1
        if cycle and buffered_docs:
            rng = random.Random(SEED)
            while True:
                order = list(buffered_docs)
                rng.shuffle(order)
                for doc in order:
                    yield doc

    with path.open('wb') as stream:
        write_tokens(stream, [sp.bos_id()])
        eligible = iter_source()
        while filled < target_tokens:
            batch = list(itertools.islice(eligible, 128))
            if not batch:
                break
            encoded = sp.encode(batch, out_type=int, num_threads=4)
            for ids in encoded:
                if filled >= target_tokens:
                    break
                if not ids:
                    continue
                tokens = (ids + [sp.eos_id()])[:target_tokens - filled]
                write_tokens(stream, tokens)
                filled += len(tokens)
                docs_used += 1
            if docs_used and docs_used % 20000 < 128:
                print(
                    f'  [{path.stem}] {filled:,}/{target_tokens:,} tok ({docs_used:,} docs, {time.monotonic()-t0:.1f}s)',
                    flush=True,
                )
    return {
        **file_entry(path, filled),
        'documents_used': docs_used,
        'filtered_benchmark_anchor': filtered_anchor,
    }


def read_pure_pack(path):
    info = read_json(path / 'manifest.json')
    if info.get('schema') != 1 or info.get('format') != 'zh_pure_pretrain':
        raise ValueError('Invalid pure Simplified Chinese pack format')
    if digest(path / 'tokenizer.model') != info['tokenizer_sha256']:
        raise ValueError('Tokenizer checksum mismatch')
    total = 0
    for name, row in info['streams'].items():
        fpath = path / row['file']
        if fpath.stat().st_size != 2 * (row['targets'] + 1) or digest(fpath) != row['sha256']:
            raise ValueError(f'Corrupt stream {fpath}')
        total += row['targets']
    if total != info['pretrain_tokens']:
        raise ValueError(f'Stream targets {total:,} != pretrain_tokens {info["pretrain_tokens"]:,}')
    return info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=OUTPUT_PACK)
    parser.add_argument('--total-tokens', type=int, default=TOTAL_TOKENS)
    parser.add_argument('--web-target', type=int, default=WEB_TARGET)
    parser.add_argument('--qa-target', type=int, default=QA_TARGET)
    args = parser.parse_args()

    self_check_t2s()
    print('CFStringTransform T2S self-check passed.', flush=True)

    output = args.output.resolve()
    if output.exists():
        info = read_pure_pack(output)
        print(f'Verified existing pack {output} ({info["pretrain_tokens"]:,} targets)', flush=True)
        return

    tok_path = DATA / TOKENIZER_FILE
    sp = tokenize(tok_path)
    tok_sha = digest(tok_path)
    data_manifest_sha = digest(DATA / 'manifest.json')

    data_filter = build_filter(DATA)
    r3_filter = build_round3_dev_filter()
    r3_manifest = read_json(ROUND3_DATA / 'manifest.json')
    heldout_sites = set(r3_manifest['split']['heldout_site_names'])

    seen_web_ids = {row['id'] for row in parquet_rows(ROUND3_DATA / 'zh_web_train.parquet', ['id'])}
    print(f'Loaded {len(seen_web_ids):,} round3 seen web IDs and {len(heldout_sites)} heldout sites.', flush=True)

    def web_candidates():
        pf = pq.ParquetFile(ROUND3_CORPUS / 'zh_web_candidates.parquet')
        groups = list(range(pf.num_row_groups))
        random.Random(SEED).shuffle(groups)
        for rg in groups:
            tbl = pf.read_row_group(rg, columns=['id', 'site', 'text'])
            rows = list(zip(tbl['id'].to_pylist(), tbl['site'].to_pylist(), tbl['text'].to_pylist()))
            random.Random(SEED + rg).shuffle(rows)
            for sid, site, raw_txt in rows:
                if sid in seen_web_ids or site in heldout_sites:
                    continue
                cleaned = clean_web_candidate(raw_txt)
                if cleaned is not None:
                    yield cleaned

    def wiki_unused_candidates():
        pf = pq.ParquetFile(DATA / 'training/pretrain/zh_general.parquet')
        groups = list(range(pf.num_row_groups))
        # Match corpus.shuffled_parquet(seed=42) and cleanly skip first 250 row groups (~300M tokens)
        random.Random(42).shuffle(groups)
        unused_groups = groups[250:]
        random.Random(SEED).shuffle(unused_groups)
        for rg in unused_groups:
            tbl = pf.read_row_group(rg, columns=['text'])
            texts = tbl['text'].to_pylist()
            random.Random(SEED + rg).shuffle(texts)
            for raw_txt in texts:
                txt = clean_text_basic(raw_txt)
                if len(txt) < 120:
                    continue
                sc = t2s(txt)
                if len(HAN_RE.findall(sc)) / max(1, len(sc)) >= 0.55:
                    yield sc

    def qa_candidates():
        docs = []
        pf = pq.ParquetFile(DATA / 'training/pretrain/instruction_qa.parquet')
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=['source', 'text'])
            for src, raw_txt in zip(tbl['source'].to_pylist(), tbl['text'].to_pylist()):
                if 'OL-CC' not in src:
                    continue
                txt = clean_text_basic(raw_txt)
                if txt.startswith('<|user|>\n') and '\n<|assistant|>\n' in txt and not MD_TABLE_OR_CODE_RE.search(txt.replace('<|user|>', '').replace('<|assistant|>', '')):
                    sc = t2s(txt)
                    if len(sc) <= 1500:
                        docs.append(sc)
        if DISTILLED_PATH.exists():
            for line in DISTILLED_PATH.read_text(encoding='utf-8').splitlines():
                if line.strip():
                    docs.append(json.loads(line)['text'])
        for row in parquet_rows(SUPPLEMENT / 'gsm8k_zh_train.parquet', ['text']):
            docs.append(t2s(clean_text_basic(row['text'])))
        random.Random(SEED).shuffle(docs)
        for doc in docs:
            yield doc

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.packing-r4-', dir=output.parent) as tmp_dir:
        folder = Path(tmp_dir)
        streams = {}

        print('Packing zh_web_sc...', flush=True)
        web_entry = pack_stream(folder / 'zh_web_sc.u16', web_candidates(), args.web_target, sp, data_filter, r3_filter)
        streams['zh_web_sc'] = web_entry
        print(f'zh_web_sc finished: {web_entry["targets"]:,} targets ({web_entry["documents_used"]:,} docs)', flush=True)

        print('Packing zh_qa_sc...', flush=True)
        qa_entry = pack_stream(folder / 'zh_qa_sc.u16', qa_candidates(), args.qa_target, sp, data_filter, r3_filter, cycle=True)
        if qa_entry['targets'] != args.qa_target:
            raise RuntimeError(f'zh_qa_sc reached only {qa_entry["targets"]:,} of {args.qa_target:,}')
        streams['zh_qa_sc'] = qa_entry
        print(f'zh_qa_sc finished: {qa_entry["targets"]:,} targets', flush=True)

        wiki_target = args.total_tokens - web_entry['targets'] - qa_entry['targets']
        print(f'Packing zh_wiki_sc (target={wiki_target:,})...', flush=True)
        wiki_entry = pack_stream(folder / 'zh_wiki_sc.u16', wiki_unused_candidates(), wiki_target, sp, data_filter, r3_filter)
        if wiki_entry['targets'] != wiki_target:
            raise RuntimeError(f'zh_wiki_sc exhausted at {wiki_entry["targets"]:,} of {wiki_target:,}')
        streams['zh_wiki_sc'] = wiki_entry
        print(f'zh_wiki_sc finished: {wiki_entry["targets"]:,} targets ({wiki_entry["documents_used"]:,} docs)', flush=True)

        shutil.copyfile(tok_path, folder / 'tokenizer.model')
        manifest = {
            'schema': 1,
            'format': 'zh_pure_pretrain',
            'seed': SEED,
            'pretrain_tokens': args.total_tokens,
            'tokenizer_sha256': tok_sha,
            'data_manifest_sha256': data_manifest_sha,
            't2s_method': 'macOS CFStringTransform Traditional-Simplified',
            'wiki_row_group_skip': 250,
            'streams': streams,
        }
        write_json(folder / 'manifest.json', manifest)
        read_pure_pack(folder)
        folder.rename(output)
    print(f'Successfully packed {args.total_tokens:,} pure Simplified Chinese tokens into {output}', flush=True)


if __name__ == '__main__':
    main()
