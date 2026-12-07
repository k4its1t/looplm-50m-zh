import itertools
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache

import mlx.core as mx
import mlx.nn as nn

from benchmarks import CORE, EXTENDED, PUBLIC, chid_groups, choices, json_rows, lm_path, loopbench, public_paths
from corpus import TOKENIZER_FILE, digest, read_json, tokenize, write_json
from model import LoopLM, configure_metal
from trainer import checkpoint_state, resolve_checkpoint


ANSWER_LINE = re.compile(r'^\s*(?:\*\*)?(?:最终答案|答案|Answer)\s*(?:\*\*)?\s*:\s*(.+?)\s*$', re.I)
LAST_WORD = re.compile(r'\s+\S+\s*$')
PRIMARY_PUBLIC = ('chid', 'c3')


class Inference:
    def __init__(self, checkpoint, config, tokenizer, repeats):
        self.tokenizer = tokenizer
        self.context = config['context']
        self.repeats = repeats
        self.model = LoopLM(config['variant'])
        self.model.load_weights(str(checkpoint / 'model.safetensors'), strict=True)
        self.model.eval()
        mx.eval(self.model.parameters())

    def encode(self, text):
        return [self.tokenizer.bos_id(), *self.tokenizer.encode(text)]

    def text_loss(self, text):
        ids = self.encode(text)
        first = 1
        count = len(ids) - 1
        total_loss = correct = 0
        while first < len(ids):
            stride = self.context if first == 1 else max(1, self.context // 2)
            end = min(len(ids), first + stride)
            start = max(0, end - self.context - 1)
            tokens = mx.array([ids[start:end - 1]])
            targets = mx.array([ids[first:end]])
            logits = self.model(tokens, self.repeats, position=first - start - 1)
            loss = nn.losses.cross_entropy(logits, targets, reduction='sum')
            hits = mx.sum(mx.argmax(logits, axis=-1) == targets)
            mx.eval(loss, hits)
            total_loss += loss.item()
            correct += hits.item()
            first = end
        return count, total_loss, correct, len(text.encode('utf-8'))

    def generate(self, question, limit):
        ids = self.encode(f'<|user|>\n{question}\n<|assistant|>\n')
        if len(ids) >= self.context:
            return '', 'prompt_too_long'
        stop = {self.tokenizer.eos_id(), self.tokenizer.pad_id(), self.tokenizer.bos_id(),
                self.tokenizer.piece_to_id('<|user|>'), self.tokenizer.piece_to_id('<|assistant|>')}
        stop.discard(self.tokenizer.unk_id())
        room = self.context - len(ids)
        steps = min(room, limit)
        logits, cache = self.model.decode(mx.array([ids]), self.repeats)
        generated = []
        for step in range(steps):
            best = mx.argmax(logits, axis=-1)
            mx.eval(best, cache)
            next_token = best.item()
            if next_token in stop:
                return self.tokenizer.decode(generated), 'stop_token'
            generated.append(next_token)
            if step + 1 < steps:
                logits, cache = self.model.decode(mx.array([[next_token]]), self.repeats, cache)
        return self.tokenizer.decode(generated), 'context_limit' if room < limit else 'generation_limit'

    def score_options(self, prompt, options):
        prefix = self.encode(prompt)
        encoded = [self.encode(prompt + option) for option in options]
        shared = 0
        for token, *candidates in zip(prefix, *encoded):
            if any(value != token for value in candidates):
                break
            shared += 1
        targets = [choice[shared:] for choice in encoded]
        longest = max(map(len, targets))
        if not all(targets) or longest > self.context:
            return None, False
        start = max(0, shared + longest - self.context - 1)
        first, cache = self.model.decode(mx.array([prefix[start:shared]]), self.repeats)
        mx.eval(first, cache)
        scores = []
        for target in targets:
            logits = first[:, None, :]
            if len(target) > 1:
                hidden, _ = self.model.hidden(mx.array([target[:-1]]), self.repeats, cache=cache)
                suffix = self.model.embedding.as_linear(self.model.final_norm(hidden))
                logits = mx.concatenate((logits, suffix), axis=1)
            target_ids = mx.array([target])
            loss = nn.losses.cross_entropy(logits, target_ids, reduction='mean')
            exact = mx.all(mx.argmax(logits, axis=-1) == target_ids)
            mx.eval(loss, exact)
            scores.append((-loss.item(), bool(exact.item())))
        return scores, start != 0


def limit_rows(rows, limit):
    return itertools.islice(rows, limit) if limit is not None else rows


def summarize_loss(counts):
    tokens, loss, correct, byte_count = (counts[key] for key in ('tokens', 'loss', 'correct', 'utf8_bytes'))
    return {'documents': counts['documents'], 'tokens': tokens, 'utf8_bytes': byte_count,
            'nll_per_token': loss / tokens if tokens else None,
            'perplexity': math.exp(loss / tokens) if tokens else None,
            'bits_per_byte': loss / (byte_count * math.log(2)) if byte_count else None,
            'next_token_accuracy': correct / tokens if tokens else None}


def eval_language_model(runner, bundle, split, limit, write_item):
    domains = defaultdict(Counter)
    total = Counter()
    for row in limit_rows(json_rows(lm_path(bundle, split)), limit):
        count, loss, correct, bytes_used = runner.text_loss(row['text'])
        metrics = {'documents': 1, 'tokens': count, 'loss': loss, 'correct': correct, 'utf8_bytes': bytes_used}
        domains[row['domain']].update(metrics)
        total.update(metrics)
        write_item({'benchmark': 'language_modeling', 'id': row['id'], 'domain': row['domain'], **metrics})
    return {'overall': summarize_loss(total), 'domains': {domain: summarize_loss(c) for domain, c in domains.items()}}


def normalize_answer(task, text):
    text = unicodedata.normalize('NFKC', text).strip()
    lines = [match[1] for line in text.splitlines() if (match := ANSWER_LINE.fullmatch(line))]
    answer = (lines[-1] if lines else text).strip(' *`。')
    if task in ('chain', 'graph'):
        answer = answer.upper()
        return answer if re.fullmatch(r'[A-Z]\d{1,2}', answer) else None
    if task in ('copy', 'sort'):
        try:
            values = json.loads(answer)
        except ValueError:
            return None
        return values if isinstance(values, list) and all(type(value) is int for value in values) else None
    return int(answer) if re.fullmatch(r'[+-]?[0-9]+', answer) else None


def record_result(counts, prediction, gold, *, format_error=False, truncated=False):
    counts['items'] += 1
    counts['correct'] += prediction is not None and prediction == gold
    counts['skipped'] += prediction is None and not format_error
    counts['format_errors'] += format_error
    counts['truncated_prompts'] += truncated


def summarize_accuracy(counts):
    return dict(counts, accuracy=counts['correct'] / counts['items'] if counts['items'] else None)


def eval_loopbench(runner, bundle, split, track, limit, max_new_tokens, write_item):
    accum = defaultdict(Counter)
    seen = Counter()
    tasks = CORE if track == 'core' else EXTENDED
    for row in loopbench(bundle, split, track):
        task, regime = row['task'], row['regime']
        if limit is not None and seen[task] >= limit:
            if all(seen[name] >= limit for name in tasks):
                break
            continue
        seen[task] += 1
        response, reason = runner.generate(row['question'], max_new_tokens)
        prediction, gold = normalize_answer(task, response), normalize_answer(task, row['answer'])
        format_error = prediction is None and reason != 'prompt_too_long'
        for key in ('overall', f'task:{task}', f'regime:{regime}', f'{task}:{regime}'):
            record_result(accum[key], prediction, gold, format_error=format_error)
        write_item({'benchmark': f'loopbench_{track}', 'id': row['id'], 'task': task, 'regime': regime,
                    'bucket': row['bucket'], 'prediction': prediction, 'gold': gold, 'response': response,
                    'finish_reason': reason, 'correct': prediction is not None and prediction == gold})
        if seen[task] % 100 == 0:
            print(f'LoopBench {track}/{task}: {seen[task]} items', flush=True)
    return {key: summarize_accuracy(counts) for key, counts in accum.items()}


def best_assignment(scores):
    columns = len(scores[0])

    @lru_cache(maxsize=None)
    def search(row, used):
        if row == len(scores):
            return 0.0, ()
        best_score, best_path = -math.inf, ()
        for index in range(columns):
            flag = 1 << index
            if used & flag:
                continue
            rest, path = search(row + 1, used | flag)
            value = scores[row][index] + rest
            if value > best_score:
                best_score, best_path = value, (index, *path)
        return best_score, best_path

    return search(0, 0)[1]


def choice_result(name, key, prediction, gold, scores, truncated, counts, write_item):
    record_result(counts, prediction, gold, truncated=truncated)
    write_item({'benchmark': name, 'id': key, 'prediction': prediction, 'gold': gold,
                'choice_log_probability_per_token': scores, 'truncated_prompt': truncated,
                'correct': prediction is not None and prediction == gold})


def eval_chid(runner, bundle, split, limit, write_item):
    counts = Counter()
    groups_correct = groups_seen = 0
    for group in limit_rows(chid_groups(bundle, split), limit):
        scored = [runner.score_options(row.prompt, row.options) for row in group]
        scores = [None if values is None else [value for value, _ in values] for values, _ in scored]
        predictions = (None,) * len(group) if any(row is None for row in scores) else best_assignment(scores)
        for row, prediction, values, (_, truncated) in zip(group, predictions, scores, scored, strict=True):
            choice_result('chid', row.key, prediction, row.gold, values, truncated, counts, write_item)
        groups_seen += 1
        groups_correct += all(prediction == row.gold for row, prediction in zip(group, predictions, strict=True))
        if groups_seen % 100 == 0:
            print(f'Public chid: {groups_seen} groups', flush=True)
    return dict(summarize_accuracy(counts), groups=groups_seen,
                group_accuracy=groups_correct / groups_seen if groups_seen else None)


def eval_lambada(runner, bundle, split, limit, write_item):
    counts = Counter()
    path, = public_paths(bundle, 'lambada_openai', split)
    for index, row in enumerate(limit_rows(json_rows(path), limit)):
        text = row['text'].rstrip()
        ending = LAST_WORD.search(text)
        scores, truncated = (None, False) if ending is None else runner.score_options(text[:ending.start()], (ending[0],))
        prediction = None if scores is None else int(scores[0][1])
        choice_result('lambada_openai', index, prediction, 1, None if scores is None else [scores[0][0]],
                      truncated, counts, write_item)
        if (index + 1) % 100 == 0:
            print(f'Public lambada_openai: {index + 1} items', flush=True)
    return summarize_accuracy(counts)


def eval_public(runner, bundle, split, names, limit, write_item):
    results = {}
    for name in names:
        paths = public_paths(bundle, name, split)
        if not paths:
            continue
        if name == 'chid':
            summary = eval_chid(runner, bundle, split, limit, write_item)
        elif name == 'lambada_openai':
            summary = eval_lambada(runner, bundle, split, limit, write_item)
        else:
            counts = Counter()
            for row in limit_rows(choices(bundle, name, split), limit):
                values, truncated = runner.score_options(row.prompt, row.options)
                scores = None if values is None else [value for value, _ in values]
                prediction = None if scores is None else max(range(len(scores)), key=scores.__getitem__)
                choice_result(name, row.key, prediction, row.gold, scores, truncated, counts, write_item)
                if counts['items'] % 100 == 0:
                    print(f'Public {name}: {counts["items"]} items', flush=True)
            summary = summarize_accuracy(counts)
        results[name] = dict(summary, files=[path.relative_to(bundle).as_posix() for path in paths])
    return results


def evaluate(args):
    checkpoint = resolve_checkpoint(args.run)
    state = checkpoint_state(checkpoint)
    config = state['config']
    bundle = args.data.resolve()
    tokenizer = bundle / TOKENIZER_FILE
    if digest(tokenizer) != config['tokenizer_sha256']:
        raise ValueError('Evaluation requires the original training tokenizer')
    manifest = bundle / 'manifest.json'
    expected = config.get('data_manifest_sha256')
    if expected is not None and digest(manifest) != expected:
        raise ValueError('Evaluation data manifest differs from the one used for training')

    core = args.suite in ('core', 'lm-loopbench', 'all')
    extended = args.suite in ('extended', 'all')
    public = PUBLIC if args.suite in ('public', 'all') else PRIMARY_PUBLIC if args.suite == 'core' else ()
    paths = [lm_path(bundle, args.split)] if core else []
    for enabled, track, tasks in ((core, 'core', CORE), (extended, 'extended', EXTENDED)):
        if enabled:
            paths.extend(bundle / 'benchmarks' / 'loopbench' / track / args.split / f'{task}.jsonl' for task in tasks)
    for name in public:
        paths.extend(public_paths(bundle, name, args.split))
    hashes = {file['file']: file['sha256'] for file in read_json(manifest)['files']}
    for path in paths:
        if digest(path) != hashes[path.relative_to(bundle).as_posix()]:
            raise ValueError(f'Evaluation file differs from the frozen manifest: {path}')

    repeats = config['repeats'] if args.repeats is None else args.repeats
    name = f'{args.split}-{args.suite}-{checkpoint.name}-r{repeats}'
    if args.limit is not None:
        name += f'-n{args.limit}'
    run = checkpoint.parent.parent if checkpoint.parent.name == 'checkpoints' else checkpoint.parent
    output = args.output or run / 'evaluations' / name
    output.mkdir(parents=True, exist_ok=False)
    configure_metal()
    runner = Inference(checkpoint, config, tokenize(tokenizer), repeats)
    summary = {'checkpoint': str(checkpoint), 'model_sha256': state['files']['model.safetensors'],
               'variant': config['variant'], 'training_branch': config['branch'], 'training_tokens': state['tokens'],
               'split': args.split, 'suite': args.suite, 'context': runner.context, 'repeats': repeats,
               'item_limit': args.limit, 'max_new_tokens': args.max_new_tokens, 'benchmarks': {}}
    if 'training_objective' in config:
        summary['training_objective'] = config['training_objective']
    results = summary['benchmarks']
    with (output / 'predictions.jsonl').open('w', encoding='utf-8') as predictions:
        def write_item(item):
            predictions.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + '\n')

        if core:
            results['language_modeling'] = eval_language_model(runner, bundle, args.split, args.limit, write_item)
            results['loopbench_core'] = eval_loopbench(runner, bundle, args.split, 'core',
                                                      args.limit, args.max_new_tokens, write_item)
        if extended:
            results['loopbench_extended'] = eval_loopbench(runner, bundle, args.split, 'extended',
                                                          args.limit, args.max_new_tokens, write_item)
        if public:
            results['public'] = eval_public(runner, bundle, args.split, public, args.limit, write_item)
    write_json(output / 'summary.json', summary)
    print(f'Evaluation summary {output.resolve() / "summary.json"}', flush=True)
