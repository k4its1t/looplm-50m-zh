import argparse
import ast
import hashlib
import json
import operator
import random
import re
import shutil
import sys
import tempfile
import unicodedata
from collections import Counter
from fractions import Fraction
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


TRAINING = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TRAINING))
from benchmarks import json_rows, parquet_rows
from corpus import DATA, TOKENIZER_FILE, after_filter, build_filter, digest, normalized, tokenize, write_json

sys.path.insert(0, str(DATA / 'tools'))
from build_loopbench import CORE, compact, make_instance


SEED = 202612022
ZH_REVISION = '4a5009abc37cbb2d3fd1a745f80e5ea1405ba9aa'
CALC_REVISION = '5142d8cea9154be7f1825c3956b176bea8270d68'
GSM_REVISION = '3101c7d5072418e28b9008a6636bde82a006892c'
ZH_DATA = 'GSM8K_zh.json'
CALC_DATA = 'Calc-ape210k-train.parquet'
GSM_DATA = 'OpenAI-gsm8k-train.jsonl'
NUMBER = re.compile(r'(?<![\d.])[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?')
PERCENT = re.compile(r'(\d+(?:\.\d+)?)\s*%')
HAN = re.compile(r'[\u3400-\u9fff]')
MATH_QUERY = re.compile(r'多少|几[吨件元米人张岁分个次本千辆时支块倍只条页天道组双升克盒份户]|求|百分之几')
OPERATIONS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
LABELS = re.compile(r'<\|(?:user|assistant)\|>|</?s>|<pad>')
FIELDS = pa.schema([
    ('id', pa.string()), ('source', pa.string()), ('source_ref', pa.string()), ('split', pa.string()),
    ('task', pa.string()), ('question', pa.string()), ('answer', pa.string()), ('text', pa.string()),
    ('target_tokens', pa.int32()), ('instance_sha256', pa.string()),
])


def clean(text):
    return unicodedata.normalize('NFKC', text or '').strip()


def scalar(text):
    try:
        return Fraction(text.strip().replace(',', ''))
    except (ValueError, ZeroDivisionError):
        return None


def numbers(text):
    return [value for match in NUMBER.finditer(clean(text)) if (value := scalar(match[0])) is not None]


def expression_value(text):
    expression = PERCENT.sub(r'(\1/100)', clean(text).replace('^', '**').replace('×', '*').replace('÷', '/'))
    if len(expression) > 180 or not re.fullmatch(r'[0-9.+*/() -]+', expression):
        raise ValueError('Unsupported equation')
    root = ast.parse(expression, mode='eval').body

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = Fraction(str(node.value))
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            operand = visit(node.operand)
            value = -operand if isinstance(node.op, ast.USub) else operand
        elif isinstance(node, ast.BinOp):
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and right.denominator == 1 and abs(right) <= 6:
                value = left ** int(right)
            elif type(node.op) in OPERATIONS:
                value = OPERATIONS[type(node.op)](left, right)
            else:
                raise ValueError('Unsupported operation')
        else:
            raise ValueError('Unsupported equation term')
        if max(value.numerator.bit_length(), value.denominator.bit_length()) > 256:
            raise ValueError('Equation magnitude exceeds the data filter')
        return value

    if not any(isinstance(node, ast.BinOp) for node in ast.walk(root)):
        raise ValueError('No arithmetic computation')
    return visit(root)


def existing_questions():
    existing = set()
    for domain in ('math_logic', 'instruction_qa'):
        for row in parquet_rows(DATA / 'training' / 'pretrain' / f'{domain}.parquet', ['text']):
            text = row['text'].removeprefix('<|user|>')
            existing.add(normalized(text.split('<|assistant|>', 1)[0]))
    return existing


def prior_instances(task):
    paths = [DATA / 'training' / 'synthetic' / 'core' / f'{task}.jsonl.gz']
    paths.extend(DATA / 'benchmarks' / 'loopbench' / 'core' / split / f'{task}.jsonl'
                 for split in ('dev', 'test'))
    return {row['instance_sha256'] for path in paths for row in json_rows(path)}


class CorpusWriter:
    def __init__(self, sp, protected):
        self.sp = sp
        self.protected = protected
        self.questions = existing_questions()
        self.counts = {}

    def statistics(self, source):
        return self.counts.setdefault(source, Counter())

    def row(self, source, source_ref, task, question, answer, instance=None, original=None):
        stats = self.statistics(source)
        key = normalized(question)
        if not key or key in self.questions or (original and normalized(original) in self.questions):
            stats['duplicate_question'] += 1
            return None
        text = f'<|user|>\n{question}\n<|assistant|>\n{answer}'
        if LABELS.search(question) or LABELS.search(answer) or not after_filter(text, self.protected):
            stats['reserved_or_holdout_text'] += 1
            return None
        targets = len(self.sp.encode(text)) + 1
        if not 16 <= targets <= 512:
            stats['outside_token_window'] += 1
            return None
        self.questions.add(key)
        if original:
            self.questions.add(normalized(original))
        stats['kept_rows'] += 1
        stats['kept_target_tokens'] += targets
        return {'id': hashlib.sha256(f'{source}\n{key}'.encode()).hexdigest(),
                'source': source, 'source_ref': source_ref, 'split': 'train', 'task': task,
                'question': question, 'answer': answer, 'text': text,
                'target_tokens': targets, 'instance_sha256': instance}


def translated_rows(raw, builder):
    source = 'meta-math/GSM8K_zh'
    originals = {normalized(row['question']): scalar(row['answer'].rsplit('####', 1)[1])
                 for row in json_rows(raw / GSM_DATA)}
    entries = json.loads((raw / ZH_DATA).read_text(encoding='utf-8'))
    stats = builder.statistics(source)
    for line, row in enumerate(entries, 1):
        if row.get('split') != 'train':
            stats['non_training_split'] += 1
            continue
        stats['training_candidates'] += 1
        question, answer = clean(row.get('question_zh')), clean(row.get('answer_zh'))
        original = clean(row.get('question'))
        gold = originals.get(normalized(original))
        final = numbers(answer)
        if gold is None or gold != scalar(str(row.get('answer_only', ''))) or not final or final[-1] != gold:
            stats['unverified_final_answer'] += 1
            continue
        if (len(HAN.findall(question)) < 8 or len(HAN.findall(answer)) < 3
                or not set(numbers(original)).issubset(set(numbers(question)))):
            stats['language_or_quantity_mismatch'] += 1
            continue
        answer = re.sub(r'####\s*([+-]?[\d,.]+)\s*$', r'答案：\1', answer)
        result = builder.row(source, f'{ZH_REVISION}:GSM8K_zh.json#{line}', 'math_word_problem',
                             question, answer, original=original)
        if result is not None:
            yield result


def calculated_rows(raw, builder):
    source = 'MU-NLPC/Calc-ape210k'
    stats = builder.statistics(source)
    templates = Counter()
    for row in parquet_rows(raw / CALC_DATA, ['id', 'question', 'question_chinese', 'equation', 'result']):
        stats['training_candidates'] += 1
        question, equation = clean(row['question_chinese']), clean(row['equation'])
        result_text = clean(row['result'])
        if len(HAN.findall(question)) < 8 or not MATH_QUERY.search(question):
            stats['not_a_clear_chinese_numeric_question'] += 1
            continue
        lhs, sep, rhs = equation.partition('=')
        expression = rhs if sep and lhs.strip().lower() in ('x', 'y') else equation
        try:
            if expression_value(expression) != scalar(result_text):
                raise ValueError('The equation does not reproduce the published result')
        except (ValueError, SyntaxError, ArithmeticError):
            stats['equation_not_verified'] += 1
            continue
        template = normalized(NUMBER.sub('数字', question))
        if templates[template] >= 5:
            stats['template_cap'] += 1
            continue
        answer = f'按题意列式：{expression.strip()}。计算结果为 {result_text}。\n答案：{result_text}'
        sample = builder.row(source, f'{CALC_REVISION}:original-splits/train/{row["id"]}', 'math_word_problem',
                             question, answer, original=row['question'])
        if sample is not None:
            templates[template] += 1
            yield sample


def reasoning_example(task, item, gold, rng):
    if task == 'arithmetic':
        left, right = item['operands']
        prompts = (f'同一库房先后收到 {left} 件和 {right} 件货物。两批合计多少件？',
                   f'两笔入账分别为 {left} 和 {right} 元。总入账是多少？')
        carry = 0
        steps = []
        for index, (a, b) in enumerate(zip(reversed(str(left)), reversed(str(right)), strict=True), 1):
            total = int(a) + int(b) + carry
            steps.append(f'从右数第 {index} 列，{a}+{b}+{carry}={total}，写 {total % 10}，进位 {total // 10}。')
            carry = total // 10
        assert str(left + right) == gold
        explanation = ''.join(steps) + (f'最左边再写 {carry}。' if carry else '')
    elif task == 'chain':
        edges = item['edges'].copy()
        rng.shuffle(edges)
        table = '; '.join(f'{left} => {right}' for left, right in edges)
        prompts = (f'以下是单向换乘表：{table}。从 {item["start"]} 出发，第 {item["hops"]} 次换乘后在哪个站点？',
                   f'路线表的每项为「起点 => 下一站」。\n{table}\n起点为 {item["start"]}，走 {item["hops"]} 次。写出到站编号。')
        successors = dict(edges)
        path = [item['start']]
        for _ in range(item['hops']):
            path.append(successors[path[-1]])
        assert path[-1] == gold
        explanation = '按表依次到达 ' + '、'.join(path[1:]) + '。'
    elif task == 'state':
        op_text = {'+': '加上', '-': '减去', '*': '乘以'}
        ops = {'+': operator.add, '-': operator.sub, '*': operator.mul}
        sequence = ' → '.join(f'{op_text[op]}{value}' for op, value in item['steps'])
        prompts = (f'计数器从 {item["initial"]} 开始，按顺序执行 {sequence}。最终读数是多少？',
                   f'初始记录为 {item["initial"]}。按以下流程更新一次记录：{sequence}。读出最后结果。')
        steps = []
        result = item['initial']
        for op, value in item['steps']:
            result = ops[op](result, value)
            steps.append(str(result))
        assert str(result) == gold
        explanation = '各步更新后的读数为 ' + '、'.join(steps) + '。'
    else:
        pairs = item['pairs'].copy()
        rng.shuffle(pairs)
        table = ' | '.join(f'{key}:{value}' for key, value in pairs)
        query = item['query']
        prompts = (f'每项依次是箱号和数量：{table}。查询箱号 {query} 的数量。',
                   f'按标签查库存。\n{table}\n请返回与 {query} 对应的数量。')
        assert str(dict(pairs)[query]) == gold
        explanation = f'在表中找到标签 {query}，该项对应 {gold}。'
    question = rng.choice(prompts)
    short = rng.random() < 0.60
    instruction = ('仅写不带引号的终点编号。' if task == 'chain' else '仅写一个整数。') if short else '简述步骤，最后一行写答案。'
    return question + instruction, gold if short else explanation + '\n答案：' + gold


def generated_rows(builder, per_task):
    source = 'looplm-local-verified-reasoning-v2'
    counts = builder.statistics(source)
    for index, task in enumerate(CORE):
        rng = random.Random(SEED + index)
        seen = prior_instances(task)
        produced = 0
        for _ in range(per_task * 20):
            if produced == per_task:
                break
            amount = {'arithmetic': (2, 3), 'chain': (1, 4), 'state': (2, 5), 'retrieve': (4, 16)}[task]
            depth = rng.randint(*amount) if task != 'arithmetic' else (3 if rng.random() < 0.9 else 2)
            item, gold, _ = make_instance(task, depth, rng, 'train')
            key = hashlib.sha256(compact(item).encode()).hexdigest()
            counts['training_candidates'] += 1
            if key in seen:
                counts['existing_instance'] += 1
                continue
            seen.add(key)
            question, answer = reasoning_example(task, item, gold, rng)
            row = builder.row(source, f'{task}/{key}', task, question, answer, instance=key)
            if row is not None:
                produced += 1
                yield row
        if produced != per_task:
            raise RuntimeError(f'Insufficient unique new {task} examples')


def parquet_write(path, rows):
    counts = Counter()
    batch = []
    with pq.ParquetWriter(path, FIELDS, compression='zstd') as writer:
        for row in rows:
            counts['records'] += 1
            counts['target_tokens'] += row['target_tokens']
            batch.append(row)
            if len(batch) == 2048:
                writer.write_table(pa.Table.from_pylist(batch, schema=FIELDS))
                batch.clear()
        if batch:
            writer.write_table(pa.Table.from_pylist(batch, schema=FIELDS))
    return {'file': path.name, 'sha256': digest(path), **counts}


def main():
    cli = argparse.ArgumentParser(description='Build an audited training-only LoopLM corpus supplement')
    cli.add_argument('--raw', type=Path, required=True)
    cli.add_argument('--output', type=Path, default=TRAINING.parent / 'LoopLM-corpus-supplement')
    cli.add_argument('--per-task', type=int, default=12_000)
    args = cli.parse_args()
    args.output = args.output.resolve()
    if args.output.exists() or args.per_task < 1:
        raise ValueError('Use a new output directory and a positive task example count')
    metadata = [
        {'repo': 'meta-math/GSM8K_zh', 'revision': ZH_REVISION, 'file': ZH_DATA,
         'upstream_file': ZH_DATA, 'release_license': 'MIT', 'accepted_split': 'train'},
        {'repo': 'MU-NLPC/Calc-ape210k', 'revision': CALC_REVISION, 'file': CALC_DATA,
         'upstream_file': 'original-splits/train-00000-of-00001-94f3143b81911768.parquet',
         'release_license': 'MIT', 'accepted_split': 'original-splits/train'},
        {'repo': 'openai/grade-school-math', 'revision': GSM_REVISION, 'file': GSM_DATA,
         'upstream_file': 'grade_school_math/data/train.jsonl', 'release_license': 'MIT',
         'accepted_split': 'train', 'purpose': 'reference answers only'},
    ]
    for item in metadata:
        item['sha256'] = digest(args.raw / item['file'])
    assert metadata[1]['sha256'] == '09f4fb7a2f86b1eb28750f7c61dbdac739aa21b07550278dae3fa087a687ca5b'
    chinese = (args.raw / ZH_DATA).read_bytes()
    assert hashlib.sha1(f'blob {len(chinese)}\0'.encode() + chinese).hexdigest() == '7c4288f114f6a6e9eeb3b94c9ea16f176ad5ff94'
    del chinese
    tokenizer = DATA / TOKENIZER_FILE
    builder = CorpusWriter(tokenize(tokenizer), build_filter(DATA))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.supplement-', dir=args.output.parent) as temp:
        out = Path(temp)
        tables = {'gsm8k_zh': parquet_write(out / 'gsm8k_zh_train.parquet', translated_rows(args.raw, builder)),
                  'calc_ape210k': parquet_write(out / 'calc_ape210k_train.parquet', calculated_rows(args.raw, builder)),
                  'reasoning': parquet_write(out / 'verified_reasoning_train.parquet', generated_rows(builder, args.per_task))}
        (out / 'sources').mkdir()
        for filename in ('metamath-gsm8k-zh-card.md', 'calc-ape210k-card.md', 'OpenAI-gsm8k-LICENSE'):
            shutil.copyfile(args.raw / filename, out / 'sources' / filename)
        report = {'schema': 1, 'tokenizer_sha256': digest(tokenizer), 'data_manifest_sha256': digest(DATA / 'manifest.json'),
                  'tables': tables, 'source_versions': metadata, 'screened_anchor_count': len(builder.protected),
                  'selection_counts': builder.counts, 'local_generation_seed': SEED,
                  'local_examples_per_core_task': args.per_task}
        write_json(out / 'manifest.json', report)
        out.rename(args.output)
    print(json.dumps(tables, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
