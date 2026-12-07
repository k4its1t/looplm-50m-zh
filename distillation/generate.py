#!/usr/bin/env python3
import argparse
import fcntl
import gzip
import hashlib
import heapq
import json
import operator
import os
import re
import time
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener


OUTPUT = Path(__file__).resolve().parent
WORKSPACE = OUTPUT.parents[1]
PROMPT_VERSION = 'compact-trace-v4'
SEED = 20261129
QUOTAS = {
    'arithmetic': {'1_digit': 10, '2_digits': 65, '3_digits_no_carry': 45, '3_digits_carry': 130},
    'chain': {'1': 25, '2': 50, '3': 75, '4': 100},
    'state': {'2': 25, '3': 50, '4': 75, '5': 100},
    'retrieve': {'4-7': 40, '8-11': 75, '12-16': 135},
}
INT = re.compile(r'-?\d+\Z', re.ASCII)
NODE = re.compile(r'[A-Z]\d{1,2}\Z', re.ASCII)
OPS = {'+': operator.add, '-': operator.sub, '*': operator.mul}


def compact(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def file_hash(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def rows_in(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def bucket_for(row):
    task, difficulty = row['task'], row['difficulty']
    if task == 'arithmetic':
        digits = difficulty['digits']
        if digits < 3:
            return {1: '1_digit', 2: '2_digits'}[digits]
        return '3_digits_carry' if difficulty['carries'] else '3_digits_no_carry'
    if task == 'chain':
        return str(difficulty['hops'])
    if task == 'state':
        return str(difficulty['steps'])
    keys = difficulty['keys']
    return '4-7' if keys <= 7 else '8-11' if keys <= 11 else '12-16'


def problem(row):
    text = row['question']
    for suffix in ('只输出整数。', '只输出节点编号。', '题目如下。\n'):
        text = text.replace(suffix, '')
    return text.strip()


def expected(row):
    task, data = row['task'], row['instance']
    trace = []
    if task == 'arithmetic':
        left, right = data['operands']
        answer = str(left + right)
        carry = 0
        for column in range(max(len(str(left)), len(str(right)))):
            base = 10 ** column
            total = (left // base) % 10 + (right // base) % 10 + carry
            carry = total // 10
            trace.append(str(total))
    elif task == 'chain':
        next_node = dict(data['edges'])
        node = data['start']
        for _ in range(data['hops']):
            node = next_node[node]
            trace.append(node)
        answer = node
    elif task == 'state':
        value = data['initial']
        for operation, operand in data['steps']:
            value = OPS[operation](value, operand)
            trace.append(str(value))
        answer = str(value)
    else:
        key = data['query']
        answer = str(dict(data['pairs'])[key])
        trace = [f'{key}={answer}']
    if answer != row['answer']:
        raise ValueError(f"Source answer failed independent verification for {row['id']}")
    return answer, trace


def parse_response(task, text):
    text = unicodedata.normalize('NFKC', text).replace('−', '-').strip()
    if text.startswith('```') and text.endswith('```'):
        lines = text.splitlines()
        text = '\n'.join(lines[1:-1]).strip()
    if '\n' in text or text.count('|') != 1:
        return None
    body, answer = (part.strip() for part in text.split('|'))
    parts = [part.strip() for part in body.replace('、', ',').split(',')]
    if task == 'chain':
        if not NODE.fullmatch(answer) or not all(NODE.fullmatch(part) for part in parts):
            return None
    elif not INT.fullmatch(answer):
        return None
    elif task == 'retrieve':
        if len(parts) != 1 or not re.fullmatch(r'[A-Z]\d{1,2}\s*=\s*-?\d+', parts[0], re.ASCII):
            return None
        key, value = (part.strip() for part in parts[0].split('='))
        parts = [f'{key}={int(value)}']
        answer = str(int(answer))
    else:
        if not all(INT.fullmatch(part) for part in parts):
            return None
        parts = [str(int(part)) for part in parts]
        answer = str(int(answer))
    return answer, parts


def prompt_for(row):
    task, data = row['task'], row['instance']
    if task == 'chain':
        instruction = ('从题给起点出发，过程只写每走一步到达的节点，起点不写在过程中。'
                       f'逗号分隔的过程恰有 {data["hops"]} 个节点，竖线后再写终点。'
                       '例如从 S0 沿 S0→M0→E0 走两步，一行写 M0,E0|E0。')
    else:
        instruction = ('找到查询的键和值，过程写成 键=值，竖线后写值。'
                       '例如查询 X0，已知 X0=42，一行写 X0=42|42。')
    return instruction + '\n只给一行，格式为 过程|答案，不加标题或说明。\n' + problem(row)


def score(row, raw):
    parsed = parse_response(row['task'], raw)
    if parsed is None:
        return 'format'
    answer, trace = expected(row)
    if parsed[0] != answer:
        return 'answer'
    return 'accepted' if parsed[1] == trace else 'trace'


def ask_teacher(endpoint, prompt, seed, maximum):
    data = {
        'model': 'looplm-gemma-teacher',
        'messages': [{'role': 'user', 'content': prompt}],
        'temperature': 0.0, 'max_tokens': maximum, 'seed': seed,
        'chat_template_kwargs': {'enable_thinking': False},
        'cache_prompt': True, 'stream': False,
    }
    opener = build_opener(ProxyHandler({}))
    req = Request(f'{endpoint}/v1/chat/completions', data=compact(data).encode('utf-8'),
                  headers={'Content-Type': 'application/json'})
    for attempt in range(3):
        try:
            with opener.open(req, timeout=180) as response:
                result = json.load(response)
            break
        except HTTPError as error:
            if error.code < 500 or attempt == 2:
                raise RuntimeError(f'Model request failed with status {error.code}: {error.read(500)}') from error
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
        time.sleep(1 + attempt)
    choice = result['choices'][0]
    usage = result.get('usage') or {}
    return {'content': choice['message'].get('content') or '', 'finish_reason': choice.get('finish_reason'),
            'usage': {key: usage[key] for key in ('prompt_tokens', 'completion_tokens', 'total_tokens') if key in usage}}


def parse_integer(content):
    text = unicodedata.normalize('NFKC', content).replace('−', '-').strip()
    match = re.fullmatch(r'(?:The answer is\s+|Answer\s*:\s*|答案\s*:\s*)?`?(-?\d+)`?[.。]?', text, re.ASCII | re.IGNORECASE)
    return int(match[1]) if match else None


def arithmetic_steps(row):
    left, right = row['instance']['operands']
    amount = max(len(str(left)), len(str(right)))
    return [(left // 10**column % 10, right // 10**column % 10) for column in range(amount)]


def step_expression(left, operation, right, carry=0):
    expression = f'{left} {operation} {right}'
    return f'{expression} + {carry}' if carry else expression


def ask_steps(endpoint, row, seed):
    answer, reference = expected(row)
    arithmetic = row['task'] == 'arithmetic'
    steps = arithmetic_steps(row) if arithmetic else row['instance']['steps']
    responses, values = [], []
    usage = Counter()
    current = 0 if arithmetic else row['instance']['initial']
    for index, (left, right) in enumerate(steps):
        expression = step_expression(left, '+', right, current) if arithmetic else step_expression(current, left, right)
        prompt = f'Compute exactly. Give a single signed integer and no explanation.\n{expression} ='
        result = ask_teacher(endpoint, prompt, seed + index, 20)
        responses.append({'expression': expression, 'content': result['content'], 'seed': seed + index})
        usage.update(result['usage'])
        value = parse_integer(result['content'])
        if value is None or value != int(reference[index]):
            status = 'format' if value is None else 'trace'
            return {**result, 'usage': dict(usage), 'status': status, 'step_responses': responses}
        values.append(value)
        current = value // 10 if arithmetic else value
    if arithmetic:
        digits = ''.join(str(value % 10) for value in reversed(values))
        final = str(int(f'{current}{digits}'))
    else:
        final = str(current)
    assert answer == final
    content = ','.join(map(str, values)) + '|' + final
    return {'content': content, 'usage': dict(usage), 'status': score(row, content), 'finish_reason': 'stop',
            'step_responses': responses}


def generate_row(endpoint, row):
    seed = int(hashlib.sha256(row['id'].encode()).hexdigest()[:7], 16)
    start = time.monotonic()
    if row['task'] in {'arithmetic', 'state'}:
        response = ask_steps(endpoint, row, seed)
    else:
        response = ask_teacher(endpoint, prompt_for(row), seed, 64)
        response['status'] = score(row, response['content'])
    return {'id': row['id'], 'task': row['task'], 'bucket': bucket_for(row), **response,
            'seed': seed, 'prompt_version': PROMPT_VERSION, 'seconds': round(time.monotonic() - start, 4)}


def input_files(bundle):
    manifest_path = bundle / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    checksums = {row['file']: row['sha256'] for row in manifest['files']}
    source = {task: f'training/synthetic/core/{task}.jsonl.gz' for task in QUOTAS}
    protected = {task: [f'benchmarks/loopbench/core/{split}/{task}.jsonl' for split in ('dev', 'test')]
                 for task in QUOTAS}
    used = [*source.values(), *(name for names in protected.values() for name in names)]
    for name in used:
        if file_hash(bundle / name) != checksums[name]:
            raise ValueError(f'Input differs from the frozen manifest: {name}')
    return source, protected, {'manifest_sha256': file_hash(manifest_path), 'files': {name: checksums[name] for name in used}}


def select_candidates(bundle, source, protected):
    queues = {}
    for task, buckets in QUOTAS.items():
        reserved = {row['instance_sha256'] for name in protected[task] for row in rows_in(bundle / name)}
        heaps = {bucket: [] for bucket in buckets}
        for row in rows_in(bundle / source[task]):
            if row['split'] != 'train' or row['task'] != task or row['instance_sha256'] in reserved:
                raise ValueError(f"Invalid or reserved training item {row['id']}")
            bucket = bucket_for(row)
            rank = int(hashlib.sha256(f"{SEED}:{row['id']}".encode()).hexdigest(), 16)
            item = (-rank, row['id'], row)
            heap = heaps[bucket]
            cap = max(64, buckets[bucket] * 8)
            if len(heap) < cap:
                heapq.heappush(heap, item)
            elif item > heap[0]:
                heapq.heapreplace(heap, item)
        for bucket, heap in heaps.items():
            if len(heap) < buckets[bucket]:
                raise ValueError(f'Insufficient {task}/{bucket} candidates')
            queues[task, bucket] = [row for _, _, row in sorted(heap, reverse=True)]
    return queues


def load_attempts(path):
    if not path.exists():
        return []
    with path.open('r+b') as f:
        complete = f.read()
        if complete and not complete.endswith(b'\n'):
            end = complete.rfind(b'\n') + 1
            f.seek(end)
            f.truncate()
            complete = complete[:end]
    return [json.loads(line) for line in complete.splitlines() if line]


def round_robin(queues):
    for index in range(max(map(len, queues))):
        for queue in queues:
            if index < len(queue):
                yield queue[index]


def explain(row, trace):
    task = row['task']
    if task == 'arithmetic':
        digits = '、'.join(trace)
        return f'从个位起逐列相加，计入上一列传来的进位，各列的和依次是 {digits}。'
    if task == 'chain':
        route = ' → '.join([row['instance']['start'], *trace])
        return f'沿有向边依次到达 {route}。'
    if task == 'state':
        values = '、'.join(trace)
        return f'每次操作结束后，x 依次为 {values}。'
    key, value = trace[0].split('=')
    return f'表里键 {key} 对应的值是 {value}。'


def atomic_write(path, content):
    pending = path.with_name(f'.{path.name}.pending')
    pending.write_text(content, encoding='utf-8')
    pending.replace(path)


def training_example(base, completion):
    return {**base, 'completion': completion,
            'text': f'<|user|>\n{base["prompt"]}\n<|assistant|>\n{completion}'}


def export(queues, attempts, info, elapsed):
    accepted = {entry['id']: entry for entry in attempts if entry['status'] == 'accepted'}
    d1, d2 = [], []
    for (task, bucket), candidates in queues.items():
        limit = QUOTAS[task][bucket]
        verified = [row for row in candidates if row['id'] in accepted][:limit]
        if len(verified) != limit:
            raise RuntimeError(f'{task}/{bucket} has {len(verified)} of {limit} required records')
        for row in verified:
            attempt = accepted[row['id']]
            answer, trace = expected(row)
            assert parse_response(task, attempt['content']) == (answer, trace)
            question = problem(row) + '\n可以简述过程，最后一行写“答案：”及结果。'
            base = {'id': row['id'], 'split': 'train', 'task': task, 'bucket': bucket,
                    'difficulty': row['difficulty'], 'instance_sha256': row['instance_sha256'],
                    'original_question': row['question'], 'prompt': question, 'answer': answer}
            plain = f'答案：{answer}'
            d1.append(training_example(base, plain))
            teacher = {'content': attempt['content'], 'verified_trace': trace,
                       'seed': attempt['seed'], 'prompt_version': attempt['prompt_version']}
            if 'step_responses' in attempt:
                teacher['step_responses'] = attempt['step_responses']
            d2.append({**training_example(base, f'{explain(row, trace)}\n{plain}'), 'teacher': teacher})
    files = {}
    for name, records in (('D1-program-answers.jsonl', d1), ('D2-gemma-verified.jsonl', d2)):
        path = OUTPUT / name
        atomic_write(path, ''.join(compact(row) + '\n' for row in records))
        files[name] = {'rows': len(records), 'sha256': file_hash(path)}
    stats = {task: dict(Counter(row['status'] for row in attempts if row['task'] == task)) for task in QUOTAS}
    summary = {**info, 'quota': QUOTAS, 'attempts_by_task': stats, 'output': files,
               'prompt_tokens': sum(row['usage'].get('prompt_tokens', 0) for row in attempts),
               'completion_tokens': sum(row['usage'].get('completion_tokens', 0) for row in attempts),
               'last_session_seconds': round(elapsed, 2)}
    atomic_write(OUTPUT / 'manifest.json', json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(f'Exported {len(d2)} verified teacher records and {len(d1)} matched program controls', flush=True)


def run(args):
    start = time.monotonic()
    source, protected, provenance = input_files(args.bundle)
    info = {'source': provenance, 'teacher': json.loads(args.model_info.read_text()),
            'runtime': json.loads(args.runtime_info.read_text()), 'sampling_seed': SEED}
    settings = args.runtime_info.with_name('server-settings.json')
    if settings.is_file():
        info['server_settings'] = json.loads(settings.read_text())
    config = args.run / 'configuration.json'
    identity_keys = ('source', 'teacher', 'runtime', 'sampling_seed')
    previous = json.loads(config.read_text()) if config.exists() else info
    if any(previous[key] != info[key] for key in identity_keys):
        raise ValueError('The journal belongs to a different teacher, runtime or dataset')
    history = previous.get('server_settings_history', [])
    for setting in (previous.get('server_settings'), info.get('server_settings')):
        if setting is not None and setting not in history:
            history.append(setting)
    info['server_settings_history'] = history
    atomic_write(config, compact(info) + '\n')
    queues = select_candidates(args.bundle, source, protected)
    journal = args.run / 'attempts.jsonl'
    prior = load_attempts(journal)
    finished = {row['id'] for row in prior if row['status'] == 'accepted' or row['prompt_version'] == PROMPT_VERSION}
    accepted = [row for row in prior if row['status'] == 'accepted']
    assert len({row['id'] for row in accepted}) == len(accepted)
    totals = Counter((row['task'], row['bucket']) for row in accepted)
    print(f'Loaded {sum(map(len, queues.values())):,} candidates and {len(prior):,} prior attempts', flush=True)

    with journal.open('a', encoding='utf-8') as log, ThreadPoolExecutor(max_workers=args.workers) as workers:
        def submit(batch):
            for result in workers.map(lambda row: generate_row(args.endpoint, row), batch):
                prior.append(result)
                finished.add(result['id'])
                log.write(compact(result) + '\n')
                log.flush()
                if result['status'] == 'accepted':
                    totals[result['task'], result['bucket']] += 1
                if len(prior) % 20 == 0:
                    os.fsync(log.fileno())
                    print(f"{len(prior)} attempts, {sum(totals.values())} accepted ({result['task']})", flush=True)

        if args.pilot_per_task:
            for task, buckets in QUOTAS.items():
                candidates = round_robin([queues[task, bucket] for bucket in buckets])
                count = sum(row['task'] == task and row['prompt_version'] == PROMPT_VERSION for row in prior)
                pending = [row for row in candidates if row['id'] not in finished][:max(0, args.pilot_per_task - count)]
                for index in range(0, len(pending), args.workers):
                    submit(pending[index:index + args.workers])
                task_counts = Counter(row['status'] for row in prior if row['task'] == task and row['prompt_version'] == PROMPT_VERSION)
                print(f'Pilot {task} {dict(task_counts)}', flush=True)
            return

        for key, candidates in queues.items():
            task, bucket = key
            needed = QUOTAS[task][bucket]
            pending = iter(row for row in candidates if row['id'] not in finished)
            while totals[key] < needed:
                slots = min(args.workers, needed - totals[key])
                batch = [row for row in (next(pending, None) for _ in range(slots)) if row is not None]
                if not batch:
                    raise RuntimeError(f'Exhausted {task}/{bucket} candidates at {totals[key]}/{needed}')
                submit(batch)
            print(f'Completed {task}/{bucket} ({totals[key]}/{needed})', flush=True)
        os.fsync(log.fileno())
    export(queues, prior, info, time.monotonic() - start)


if __name__ == '__main__':
    stage = WORKSPACE / 'work' / 'looplm_gemma'
    parser = argparse.ArgumentParser(description='Generate and verify LoopLM training-only Gemma traces')
    parser.add_argument('--bundle', type=Path, default=OUTPUT.parent / 'LoopLM-data')
    parser.add_argument('--run', type=Path, default=stage / 'run')
    parser.add_argument('--model-info', type=Path, default=stage / 'model-source.json')
    parser.add_argument('--runtime-info', type=Path, default=stage / 'runtime-source.json')
    parser.add_argument('--endpoint', default='http://127.0.0.1:18238')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--pilot-per-task', type=int, default=0)
    args = parser.parse_args()
    endpoint = urlsplit(args.endpoint)
    if endpoint.scheme != 'http' or endpoint.hostname not in {'127.0.0.1', '::1', 'localhost'} or endpoint.path:
        parser.error('Teacher endpoint must be a local HTTP server')
    if not 1 <= args.workers <= 8 or args.pilot_per_task < 0:
        parser.error('Invalid worker or pilot count')
    args.run.mkdir(parents=True, exist_ok=True)
    with (args.run / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)
