import argparse
import hashlib
import json
import random
import re
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import ahocorasick
import pyarrow as pa
import pyarrow.parquet as pq

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.round3_sources import (COMPARISON, CORPUS_SEED, DATA, FROZEN, LEGACY, MIXES, RAW, TOKENIZER_FILE, WORK,
                                  checksums, digest, parquet_rows, read_json, tokenize, verify_files, write_json,
                                  write_tokens)
from corpus import build_filter, normalized


DEV = 'zh_web_dev.parquet'
SELECTED = 'zh_web_train.parquet'
TASKS = 'zh_tasks_dev.jsonl'
WEB_TOKENS = 'zh_web.u16'
DEV_BUDGET = 300_000
DEV_SITE_CAP = 4_000
TRAIN_CANDIDATE_BUDGET = 68_000_000
TRAIN_SITE_CAP = 260_000
TASKS_PER_KIND = 32
SPAN_LENGTH = 40
MATCH_REQUIRED = 2
HAN = re.compile(r'[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]')
SENTENCE = re.compile(r'[^。！？!?\n]+[。！？!?]+[”’」』）]?')
BOILERPLATE = re.compile(r'^(?:首页|返回首页|联系我们|相关阅读|本文目录|发表评论|上一篇|下一篇|文章导航|\s*分享到)\s*[：:]?.{0,28}$')
ORPHAN_URL = re.compile(r'^(?:https?://|www\.)\S+$', re.I)
MASKED_MARKUP = re.compile(r'<\|(?:user|assistant)\|>|</?s>|<pad>|\ufffd')
WIKI = re.compile(r'维基百科，自由的百科全书|維基百科，自由的百科全書|跳转到导航\s*跳转到搜索|'
                  r'出自.{0,12}維基百科|维基百科中.{0,12}相关的引用')
HARD_SPAM = re.compile(r'备用网址\s*[：:]|在线博彩平台|博彩送彩金|注册即送.{0,12}(彩金|红包)|'
                       r'刷单赚佣金|破解软件免费下载|点击下载.*破解版')
PROMO = re.compile(r'点击下载|免费下载|限时优惠|在线咨询|微信联系|联系客服|立即报名|'
                   r'立即购买|马上加盟|加盟费|最新报价|本站提供|欢迎收藏|'
                   r'分享到朋友圈|本文小编|今天给各位分享|文章由.{0,12}整理发布|'
                   r'免费在线阅读|全文免费阅读|小说最新章节|百度网盘下载')
YEAR = re.compile(r'(?<!\d)(?:19[5-9]\d|20[0-2]\d)年')
PUNCT_ONLY = re.compile(r'^\s*(?:\W|_)+\s*$')
PAGE_ARTIFACTS = {
    'injected_advertising': re.compile(r'(?i)彩神代理|时时彩|五分彩|北京赛车|网上.{0,8}赌场|'
                                       r'博彩.{0,12}(?:代理|网址|开户|下注)|澳门.{0,6}(?:百家乐|赌场|棋牌)|'
                                       r'成人影片.{0,6}(?:下载|在线)|麻豆.{0,6}(?:app|传媒|傳媒|官方)'),
    'scraped_novel_listing': re.compile(r'(?:热门|熱門|好看|火热|火熱|推荐|推薦|有口皆碑|超棒的).{0,4}(?:小说|小說)|'
                                         r'在線閱讀.{0,5}-p[0-9]|(?:小說|小说)[–—-].{0,45}[–—-](?:小說|小说)|'
                                         r'(?:免费|免費)阅读最新章节|全文免費閱讀'),
    'page_scaffolding': re.compile(r'文章来源.{0,130}文章来源|文章来源.{0,100}上一篇.{0,80}下一篇|内容为空\s|'
                                    r'-[pP][0-9]+\s*(?:小說|小说)|Work Text:\s*(?:0\d|第)'),
    'sales_title': re.compile(r'加盟.{0,9}(?:費用|费用|热线|推薦)|(?:報名|报名).{0,6}(?:優惠|优惠)|立即(?:上车|下单|下單)'),
}
SCHEMA = pa.schema([
    ('id', pa.string()), ('source', pa.string()), ('source_ref', pa.string()), ('site', pa.string()),
    ('crawl_date', pa.string()), ('text', pa.string()), ('target_tokens', pa.int32()),
    ('quality_score', pa.float32()),
])


@dataclass(slots=True)
class Candidate:
    row: dict
    canonical: str
    score: float


def polish(row):
    text = row['text'].replace('\r\n', '\n').replace('\r', '\n').replace('\u200b', '').replace('\ufeff', '')
    text = re.sub(r'[\x00-\x08\x0b-\x1f\x7f]', '', text)
    lines = [line.strip() for line in text.split('\n')]
    lines = [line for line in lines if not line or not (BOILERPLATE.fullmatch(line)
                                                        or ORPHAN_URL.fullmatch(line) or PUNCT_ONLY.fullmatch(line))]
    text = re.sub(r'\n{3,}', '\n\n', '\n'.join(lines)).strip()
    if len(text) < 260 or len(text) > 18000 or row['language_score'] < 0.88:
        return None, 'length_or_language_score'
    if MASKED_MARKUP.search(text) or WIKI.search(text) or HARD_SPAM.search(text):
        return None, 'wiki_markup_or_spam'
    promo = len(PROMO.findall(text))
    if promo >= 3 or (promo >= 2 and len(text) < 900):
        return None, 'promotional_page'
    han = len(HAN.findall(text)) / len(text)
    if han < 0.62:
        return None, 'chinese_character_share'
    sentences = [s[0].strip() for s in SENTENCE.finditer(text)]
    prose = sum(len(sentence) for sentence in sentences if 16 <= len(sentence) <= 260)
    if len(sentences) < 5 or prose < 0.57 * len(text):
        return None, 'low_prose_continuity'
    if len(set(sentences)) < 0.82 * len(sentences):
        return None, 'repetitive_sentences'
    body = normalized(text)
    if len(body) < 200:
        return None, 'short_normalized_body'
    score = round(2.6 * min(1.0, prose / len(text)) + 1.5 * han
                  + 0.35 * min(1.0, len(sentences) / 12) + 0.25 * row['language_score'] - 0.30 * promo, 5)
    clean = {name: row[name] for name in ('id', 'source', 'source_ref', 'site', 'crawl_date')}
    clean.update(text=text, quality_score=score)
    return Candidate(clean, body, score), None


def source_candidates(raw, protected):
    stats = Counter()
    candidates = []
    hashes = set()
    for row in parquet_rows(raw):
        stats['downloaded_candidates'] += 1
        candidate, reason = polish(row)
        if candidate is None:
            stats[reason] += 1
            continue
        body = candidate.canonical
        key = hashlib.blake2b(body.encode(), digest_size=16).digest()
        if key in hashes:
            stats['normalized_duplicate_after_cleaning'] += 1
        elif next(protected.iter(body), None) is not None:
            stats['protected_benchmark_anchor_after_cleaning'] += 1
        else:
            hashes.add(key)
            candidates.append(candidate)
    rng = random.Random(CORPUS_SEED)
    rng.shuffle(candidates)
    candidates.sort(key=lambda item: item.score, reverse=True)
    stats['quality_candidates'] = len(candidates)
    return candidates, stats


def anchor_index(candidates):
    machine = ahocorasick.Automaton(ahocorasick.STORE_INTS)
    owners = []
    for idx, candidate in enumerate(candidates):
        span = len(candidate.canonical) - SPAN_LENGTH
        for start in {span * numerator // 4 for numerator in range(5)}:
            key = candidate.canonical[start:start + SPAN_LENGTH]
            slot = machine.get(key, -1)
            if slot == -1:
                slot = len(owners)
                owners.append([idx])
                machine.add_word(key, slot)
            elif len(owners[slot]) <= 16 and owners[slot][-1] != idx:
                owners[slot].append(idx)
    machine.make_automaton()
    return machine, owners


def overlaps(text, machine, owners):
    found_slots = set()
    hits = Counter()
    for _, slot in machine.iter(text):
        if slot in found_slots or len(owners[slot]) > 16:
            continue
        found_slots.add(slot)
        hits.update(owners[slot])
    return {idx for idx, count in hits.items() if count >= MATCH_REQUIRED}


def deduplicate(candidates, stats):
    machine, owners = anchor_index(candidates)
    print(f'Indexed {len(machine):,} candidate text spans for duplicate screening', flush=True)
    legacy = set()
    for row in parquet_rows(LEGACY / COMPARISON, ['text']):
        legacy.update(overlaps(normalized(row['text']), machine, owners))
    stats['cross_corpus_overlap'] = len(legacy)
    retained = set()
    blocked = set(legacy)
    for idx, document in enumerate(candidates):
        if idx in blocked:
            continue
        matches = overlaps(document.canonical, machine, owners) - {idx}
        if not matches.isdisjoint(retained) or not matches.isdisjoint(legacy):
            blocked.add(idx)
            continue
        blocked.update(matches)
        retained.add(idx)
    stats['web_overlap'] = len(blocked - legacy)
    stats['deduplicated_candidates'] = len(retained)
    return [document.row for idx, document in enumerate(candidates) if idx in retained]


def count_tokens(rows, sp):
    for start in range(0, len(rows), 512):
        batch = rows[start:start + 512]
        for row, ids in zip(batch, sp.encode([row['text'] for row in batch], out_type=int, num_threads=4), strict=True):
            row['target_tokens'] = len(ids) + 1


def choose_splits(rows):
    by_site = defaultdict(list)
    for row in rows:
        by_site[row['site']].append(row)
    rng = random.Random(CORPUS_SEED + 1)
    site_order = sorted(by_site)
    rng.shuffle(site_order)
    dev = []
    dev_sites = set()
    dev_count = 0
    for site in site_order:
        used = 0
        for row in by_site[site]:
            tokens = row['target_tokens']
            if row['quality_score'] < 3.45 or not 400 <= tokens <= 3_400 or used + tokens > DEV_SITE_CAP:
                continue
            dev.append(row)
            used += tokens
            dev_count += tokens
            dev_sites.add(site)
            if dev_count >= DEV_BUDGET:
                break
        if dev_count >= DEV_BUDGET:
            break
    train = []
    sites = Counter()
    train_count = 0
    for row in rows:
        site, tokens = row['site'], row['target_tokens']
        if site in dev_sites or sites[site] + tokens > TRAIN_SITE_CAP:
            continue
        train.append(row)
        sites[site] += tokens
        train_count += tokens
        if train_count >= TRAIN_CANDIDATE_BUDGET:
            break
    if dev_count < DEV_BUDGET or train_count < TRAIN_CANDIDATE_BUDGET:
        raise ValueError(f'Insufficient screened web text: {train_count:,} train and {dev_count:,} dev targets')
    if dev_sites & sites.keys():
        raise ValueError('Web dev and training share a site')
    rng.shuffle(train)
    return train, dev, {'train_sites': len(sites), 'heldout_sites': len(dev_sites), 'train_candidate_targets': train_count,
                        'dev_targets_with_eos': dev_count, 'train_selection_min_quality': min(row['quality_score'] for row in train),
                        'heldout_site_names': sorted(dev_sites),
                        'all_rows_excluded_by_heldout_site': sum(len(by_site[site]) for site in dev_sites)}


def passage_for(row, sp, kind):
    sentences = list(SENTENCE.finditer(row['text']))
    for start in range(min(14, len(sentences))):
        parts = sentences[start:start + 4]
        if len(parts) != 4:
            break
        passage = row['text'][parts[0].start():parts[-1].end()].strip()
        if any(not 20 <= len(part[0].strip()) <= 160 for part in parts):
            continue
        if not 130 <= len(sp.encode(passage)) <= 320:
            continue
        if kind != 'reading':
            return passage, None
        for part in parts:
            sentence = part[0].strip()
            matches = list(YEAR.finditer(sentence))
            if len(matches) == 1 and 28 <= len(sentence) <= 95:
                year = matches[0][0]
                if passage.count(year) == 1:
                    return passage, (sentence.replace(year, '____'), year)
    return None, None


def writing_tasks(rows, sp):
    rows = list(rows)
    rng = random.Random(CORPUS_SEED + 2)
    rng.shuffle(rows)
    used = set()
    tasks = []
    for kind in ('reading', 'summary', 'rewrite'):
        count = 0
        for row in rows:
            if row['id'] in used:
                continue
            passage, reading = passage_for(row, sp, kind)
            if passage is None:
                continue
            item = {'id': f'{kind}-{count + 1:02d}', 'source_id': row['id'], 'kind': kind, 'passage': passage}
            if kind == 'reading':
                masked, answer = reading
                options = [answer, *(f'{int(answer[:-1]) + delta}年' for delta in rng.sample([-4, -3, -2, -1, 1, 2, 3, 4], 3))]
                rng.shuffle(options)
                item.update(prompt=f'阅读下面的材料。\n\n{passage}\n\n根据材料补全这句话中的年份。\n{masked}\n答案：',
                            options=options, gold=options.index(answer), evidence=masked.replace('____', answer))
            elif kind == 'summary':
                item.update(prompt=f'用一到两句中文概括这段材料的主要信息。\n\n{passage}',
                            rubric=['覆盖主要事件或论点', '关键事实和关系准确', '表达简明通顺，长度符合要求'])
            else:
                item.update(prompt=f'把下面一段话改写成更清楚、自然的中文，保留其中的主要事实和关系。\n\n{passage}',
                            rubric=['保留主要事实和关系', '措辞和句式经过改写', '用词准确，表达自然'])
            if len(sp.encode(f'<|user|>\n{item["prompt"]}\n<|assistant|>\n')) + 1 > 416:
                continue
            tasks.append(item)
            used.add(row['id'])
            count += 1
            if count == TASKS_PER_KIND:
                break
        if count != TASKS_PER_KIND:
            raise ValueError(f'Only {count} eligible {kind} prompts in held-out web documents')
    return tasks


def write_table(path, rows):
    with pq.ParquetWriter(path, SCHEMA, compression='zstd') as writer:
        for start in range(0, len(rows), 768):
            writer.write_table(pa.Table.from_pylist(rows[start:start + 768], schema=SCHEMA))


def write_web_stream(path, rows, sp):
    ceiling = max(mix['zh_web'] for mix in MIXES.values())
    written = 0
    source_docs = 0
    with path.open('wb') as stream:
        write_tokens(stream, [sp.bos_id()])
        for start in range(0, len(rows), 384):
            batch = rows[start:start + 384]
            pieces = sp.encode([row['text'] for row in batch], out_type=int, num_threads=4)
            for row, ids in zip(batch, pieces, strict=True):
                ids.append(sp.eos_id())
                if len(ids) != row['target_tokens']:
                    raise ValueError('Web token count changed between selection and packing')
                included = ids[:ceiling - written]
                write_tokens(stream, included)
                written += len(included)
                source_docs += 1
                if written == ceiling:
                    return source_docs
    raise ValueError('Web corpus exhausted before the scheduled target count')


def filter_page_artifacts(rows):
    counts = Counter()
    retained = []
    for row in rows:
        edges = row['text'][:650] + row['text'][-450:]
        flags = [name for name, pattern in PAGE_ARTIFACTS.items() if pattern.search(edges)]
        if row['target_tokens'] > 10_000:
            flags.append('over_10000_targets')
        if flags:
            counts.update(flags)
            counts['removed_documents'] += 1
            counts['removed_target_tokens'] += row['target_tokens']
        else:
            retained.append(row)
    return retained, dict(counts)


def publish(train, dev, info, sp, previous=None):
    train, train_screening = filter_page_artifacts(train)
    dev, dev_screening = filter_page_artifacts(dev)
    heldout = {row['site'] for row in dev}
    train_sites = {row['site'] for row in train}
    if not heldout.isdisjoint(train_sites):
        raise ValueError('Web dev shares a site with training text')
    train_targets = sum(row['target_tokens'] for row in train)
    dev_targets = sum(row['target_tokens'] for row in dev)
    if train_targets < max(mix['zh_web'] for mix in MIXES.values()) or not 200_000 <= dev_targets <= 500_000:
        raise ValueError(f'Final content screen left {train_targets:,} train and {dev_targets:,} dev targets')
    split = {**info['split'], 'train_sites': len(train_sites), 'heldout_sites': len(heldout),
             'train_candidate_targets': train_targets, 'dev_targets_with_eos': dev_targets,
             'heldout_site_names': sorted(heldout),
             'train_selection_min_quality': min(row['quality_score'] for row in train)}
    tasks = writing_tasks(dev, sp)
    with tempfile.TemporaryDirectory(prefix='.round3-data-', dir=FROZEN.parent) as scratch:
        staging = Path(scratch)
        write_table(staging / SELECTED, train)
        write_table(staging / DEV, dev)
        with (staging / TASKS).open('w', encoding='utf-8') as handle:
            for item in tasks:
                handle.write(json.dumps(item, ensure_ascii=False) + '\n')
        documents = write_web_stream(staging / WEB_TOKENS, train, sp)
        info = {**info, 'split': split, 'final_page_screen': {'train': train_screening, 'dev': dev_screening},
                'web_training_candidate_documents': len(train), 'web_training_stream_documents': documents,
                'web_training_stream_targets': max(mix['zh_web'] for mix in MIXES.values()),
                'web_dev_documents': len(dev), 'web_dev_tasks': dict(Counter(task['kind'] for task in tasks)),
                'files': checksums(staging.iterdir())}
        write_json(staging / 'manifest.json', info)
        if previous is None:
            staging.rename(FROZEN)
        else:
            FROZEN.rename(previous)
            try:
                staging.rename(FROZEN)
            except OSError:
                previous.rename(FROZEN)
                raise
    print(f'Frozen {train_targets:,} train candidates and {dev_targets:,} dev targets '
          f'across {len(heldout)} sites, with {len(tasks)} fixed prompts', flush=True)


def refine_existing():
    info = read_json(FROZEN / 'manifest.json')
    verify_files(FROZEN, info['files'])
    if 'final_page_screen' in info:
        print(f'Verified the final screened corpus {FROZEN}', flush=True)
        return
    previous = WORK / 'round3-data-initial'
    if previous.exists():
        raise FileExistsError(f'Existing corpus archive {previous}')
    tokenizer = DATA / TOKENIZER_FILE
    if digest(tokenizer) != info['tokenizer_sha256']:
        raise ValueError('Tokenizer differs from the frozen selection')
    publish(list(parquet_rows(FROZEN / SELECTED)), list(parquet_rows(FROZEN / DEV)), info, tokenize(tokenizer), previous)


def main():
    downloaded = read_json(RAW / 'manifest.json')
    old = read_json(LEGACY / 'manifest.json')
    verify_files(RAW, downloaded['files'])
    verify_files(LEGACY, old['files'])
    settings = {'download_manifest_sha256': digest(RAW / 'manifest.json'), 'legacy_sha256': digest(LEGACY / 'manifest.json'),
                'tokenizer_sha256': digest(DATA / TOKENIZER_FILE), 'seed': CORPUS_SEED}
    if downloaded['tokenizer_sha256'] != settings['tokenizer_sha256']:
        raise ValueError('Downloaded web pool and original tokenizer disagree')
    if FROZEN.is_dir():
        manifest = read_json(FROZEN / 'manifest.json')
        verify_files(FROZEN, manifest['files'])
        if any(manifest[key] != value for key, value in settings.items()):
            raise ValueError('Existing frozen corpus came from other inputs')
        print(f'Verified the existing frozen corpus {FROZEN}', flush=True)
        return
    sp = tokenize(DATA / TOKENIZER_FILE)
    protected = build_filter(DATA)
    candidates, stats = source_candidates(RAW / 'zh_web_candidates.parquet', protected)
    anchor_count = len(protected)
    del protected
    print(f'{len(candidates):,} documents passed the prose checks', flush=True)
    eligible = deduplicate(candidates, stats)
    del candidates
    print(f'{stats["cross_corpus_overlap"]:,} documents overlapped legacy text, '
          f'{stats["web_overlap"]:,} overlapped other candidate text', flush=True)
    count_tokens(eligible, sp)
    train, dev, split = choose_splits(eligible)
    info = {**settings, 'schema': 1, 'split': split, 'screening': dict(stats),
            'overlap_method': {'normalized_characters_per_sampled_span': SPAN_LENGTH,
                               'distinct_exact_span_matches_required': MATCH_REQUIRED,
                               'existing_benchmark_anchors': anchor_count}}
    publish(train, dev, info, sp)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Screen and freeze the web text for the final continuation round')
    parser.add_argument('--refine-existing', action='store_true', help='Apply the last content screen to a first-pass corpus')
    (refine_existing if parser.parse_args().refine_existing else main)()
