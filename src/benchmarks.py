import gzip
import json
import re
from dataclasses import dataclass

import pyarrow.parquet as pq


CORE = ('arithmetic', 'chain', 'state', 'retrieve')
EXTENDED = ('graph', 'copy', 'sort', 'dsl')
PUBLIC = ('chid', 'c3', 'arc_easy', 'piqa', 'hellaswag', 'winogrande', 'lambada_openai')
IDIOM = re.compile(r'#idiom\d+#')


@dataclass(frozen=True)
class Choice:
    key: str
    prompt: str
    options: tuple
    gold: int


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def json_rows(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def parquet_rows(path, columns=None):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=384, columns=columns):
        yield from batch.to_pylist()


def lm_path(bundle, split):
    return bundle / 'benchmarks' / 'language_modeling' / f'{split}.jsonl.gz'


def loopbench(bundle, split, track='core'):
    tasks = CORE if track == 'core' else EXTENDED
    for name in tasks:
        yield from json_rows(bundle / 'benchmarks' / 'loopbench' / track / split / f'{name}.jsonl')


def public_paths(bundle, name, split):
    root = bundle / 'benchmarks' / 'public' / name
    if name == 'chid':
        part = 'dev' if split == 'dev' else 'test1.0'
        return (root / 'clue' / f'{part}.json', root / 'clue' / f'{part}_answer.json')
    if name == 'c3':
        if split == 'dev':
            return (root / 'clue' / 'd-dev.json', root / 'clue' / 'm-dev.json')
        return (root / 'clue' / 'test1.0.json', root / 'clue' / 'test1.0_answer.json')
    if name == 'arc_easy':
        return (root / ('validation.parquet' if split == 'dev' else 'test.parquet'),)
    if split == 'dev':
        return ()
    if name == 'piqa':
        return (root / 'valid.jsonl', root / 'valid-labels.lst')
    if name == 'lambada_openai':
        return (root / 'test_en.jsonl',)
    return (root / 'validation.parquet',)


def chid_groups(bundle, split):
    questions, answers = public_paths(bundle, 'chid', split)
    gold = read_json(answers)
    for index, row in enumerate(json_rows(questions)):
        options = tuple(row['candidates'])
        group = []
        for paragraph in row['content']:
            for blank in IDIOM.findall(paragraph):
                text = IDIOM.sub(lambda match: '【目标空】' if match[0] == blank else '【空】', paragraph)
                prompt = f'选择合适的成语填入目标空。\n{text}\n目标空的成语：'
                group.append(Choice(blank, prompt, options, int(gold[blank])))
        if len(group) > len(options):
            raise ValueError(f'ChID group {index} has fewer candidates than blanks')
        if group:
            yield group


def c3_choices(bundle, split):
    paths = public_paths(bundle, 'c3', split)
    gold = None if split == 'dev' else read_json(paths[1])
    for path in paths if split == 'dev' else paths[:1]:
        for group_index, record in enumerate(read_json(path)):
            passages, questions = record[:2]
            passage = '\n'.join(passages)
            for question_index, question in enumerate(questions):
                options = tuple(question['choice'])
                if gold is None:
                    key = f'{path.stem}-{group_index}-{question_index}'
                    answer = question['answer']
                else:
                    key = str(question['id'])
                    answer = gold[key]
                prompt = f'阅读下面的材料并回答问题。\n{passage}\n{question["question"]}\n答案：'
                yield Choice(key, prompt, options, options.index(answer))


def choices(bundle, name, split):
    if name == 'c3':
        yield from c3_choices(bundle, split)
        return
    paths = public_paths(bundle, name, split)
    if not paths:
        return
    if name == 'piqa':
        labels = paths[1].read_text(encoding='utf-8').split()
        for index, (row, gold) in enumerate(zip(json_rows(paths[0]), labels, strict=True)):
            yield Choice(str(index), row['goal'] + '\nAnswer: ', (row['sol1'], row['sol2']), int(gold))
        return
    for index, row in enumerate(parquet_rows(paths[0])):
        if name == 'arc_easy':
            options = tuple(row['choices']['text'])
            gold = row['choices']['label'].index(row['answerKey'])
            yield Choice(row['id'], row['question'] + '\nAnswer: ', options, gold)
        elif name == 'hellaswag':
            yield Choice(str(index), row['ctx'] + ' ', tuple(row['endings']), int(row['label']))
        elif name == 'winogrande':
            left, gap, right = row['sentence'].partition('_')
            if not gap:
                raise ValueError('WinoGrande item has no blank')
            options = (row['option1'] + right, row['option2'] + right)
            yield Choice(str(index), left, options, int(row['answer']) - 1)


def protected_texts(bundle):
    for split in ('dev', 'test'):
        for row in json_rows(lm_path(bundle, split)):
            yield row['text']
        for track in ('core', 'extended'):
            for row in loopbench(bundle, split, track):
                yield row['question']

    public = bundle / 'benchmarks' / 'public'
    for part in ('dev', 'test1.0', 'test1.1'):
        for row in json_rows(public / 'chid' / 'clue' / f'{part}.json'):
            for passage in row['content']:
                yield from IDIOM.split(passage)
    for part in ('d-dev', 'm-dev', 'test1.0', 'test1.1'):
        for row in read_json(public / 'c3' / 'clue' / f'{part}.json'):
            yield from row[0]
            for question in row[1]:
                yield question['question']
    for split in ('validation', 'test'):
        for row in parquet_rows(public / 'arc_easy' / f'{split}.parquet', ['question']):
            yield row['question']
        for row in parquet_rows(public / 'hellaswag' / f'{split}.parquet', ['ctx']):
            yield row['ctx']
        for row in parquet_rows(public / 'winogrande' / f'{split}.parquet', ['sentence']):
            yield row['sentence']
    for name in ('valid.jsonl', 'tests.jsonl'):
        for row in json_rows(public / 'piqa' / name):
            yield row['goal']
    for row in json_rows(public / 'lambada_openai' / 'test_en.jsonl'):
        yield row['text']
