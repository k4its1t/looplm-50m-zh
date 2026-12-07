#!/usr/bin/env python3
import gzip
import hashlib
import json
import random
import string
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
VERSION = 'loopbench-v1.3-local-2'
SEED = 20261129
TASKS = {
    'arithmetic': ((2, 2), (3, 3), (4, 4), (5, 5)),
    'chain': ((2, 2), (4, 4), (5, 6), (7, 8)),
    'state': ((2, 3), (5, 5), (6, 8), (9, 10)),
    'retrieve': ((4, 6), (14, 16), (24, 27), (28, 32)),
    'graph': ((2, 2), (4, 4), (5, 6), (7, 8)),
    'copy': ((4, 5), (7, 8), (12, 13), (14, 16)),
    'sort': ((4, 5), (7, 8), (12, 13), (14, 16)),
    'dsl': ((2, 3), (5, 5), (6, 8), (9, 10)),
}
CORE = ('arithmetic', 'chain', 'state', 'retrieve')
LABELS = tuple(f'{letter}{number}' for letter in string.ascii_uppercase for number in range(100))


def compact(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def get_rng(*parts):
    tag = '/'.join([VERSION, str(SEED), *parts])
    return random.Random(int(hashlib.sha256(tag.encode()).hexdigest(), 16))


def training_length(task, rng):
    if task == 'arithmetic':
        return rng.choices((1, 2, 3), (1, 40, 959))[0]
    low = 1 if task == 'chain' else TASKS[task][0][0]
    return rng.randint(low, TASKS[task][1][1])


def carries(left, right):
    count = carry = 0
    while left or right:
        carry = int(left % 10 + right % 10 + carry >= 10)
        count += carry
        left //= 10
        right //= 10
    return count


def paths_with_distractors(hops, count, rng):
    lengths = [hops + 1 + rng.randint(0, 2) for _ in range(count)]
    labels = iter(rng.sample(LABELS, sum(lengths)))
    paths = [[next(labels) for _ in range(length)] for length in lengths]
    chosen = rng.randrange(count)
    start = rng.randrange(lengths[chosen] - hops)
    return paths, chosen, start


def make_instance(task, amount, rng, band):
    if task == 'arithmetic':
        lower, upper = 10 ** (amount - 1), 10 ** amount - 1
        while True:
            left, right = sorted((rng.randint(lower, upper), rng.randint(lower, upper)))
            carry_count = carries(left, right)
            if band == 'id_easy' and carry_count:
                continue
            if band in {'id_hard', 'format_ood'} and not carry_count:
                continue
            break
        instance = {'operands': [left, right]}
        return instance, str(left + right), {'digits': amount, 'carries': carry_count}

    if task == 'chain':
        paths, chosen, start = paths_with_distractors(amount, 3, rng)
        edges = [list(edge) for path in paths for edge in zip(path, path[1:])]
        path = paths[chosen]
        instance = {'edges': sorted(edges), 'start': path[start], 'hops': amount}
        return instance, path[start + amount], {'hops': amount, 'distractor_edges': len(edges) - amount}

    if task == 'state':
        initial = rng.randint(0, 90)
        steps = [(rng.choice(('+', '-', '*')), rng.randint(1, 4)) for _ in range(amount)]
        result = initial
        for op, value in steps:
            if op == '+':
                result += value
            elif op == '-':
                result -= value
            else:
                result *= value
        return {'initial': initial, 'steps': steps}, str(result), {'steps': amount}

    if task == 'retrieve':
        keys = rng.sample(LABELS, amount)
        values = rng.sample(range(100, 1000), amount)
        index = rng.randrange(amount)
        instance = {'pairs': sorted(zip(keys, values)), 'query': keys[index]}
        return instance, str(values[index]), {'keys': amount}

    if task == 'graph':
        paths, chosen, start = paths_with_distractors(amount, 2, rng)
        colors = tuple('红蓝黄绿')
        all_nodes = [node for path in paths for node in path]
        edges = []
        color_paths = [rng.choices(colors, k=len(path) - 1) for path in paths]
        for path, steps in zip(paths, color_paths):
            for left, right, color in zip(path, path[1:], steps):
                edges.append([left, color, right])
                other = rng.choice([candidate for candidate in colors if candidate != color])
                target = rng.choice([node for node in all_nodes if node != right])
                edges.append([left, other, target])
        path = paths[chosen]
        route = color_paths[chosen][start:start + amount]
        instance = {'edges': sorted(edges), 'start': path[start], 'route': route}
        return instance, path[start + amount], {'hops': amount, 'distractor_edges': len(edges) - amount}

    if task in {'copy', 'sort'}:
        values = rng.choices(range(100), k=amount)
        result = values if task == 'copy' else sorted(values)
        return {'values': values}, compact(result), {'items': amount}

    initial = [rng.randint(1, 30), rng.randint(1, 30)]
    registers = initial.copy()
    steps = []
    for _ in range(amount):
        register = rng.randrange(2)
        op = rng.choice(('ADD', 'SUB', 'MUL', 'COPY'))
        operand = rng.randint(1, 4) if op != 'COPY' else 1 - register
        steps.append([op, register, operand])
        if op == 'ADD':
            registers[register] += operand
        elif op == 'SUB':
            registers[register] -= operand
        elif op == 'MUL':
            registers[register] *= operand
        else:
            registers[register] = registers[operand]
    query = rng.randrange(2)
    instance = {'initial': initial, 'steps': steps, 'query': query}
    return instance, str(registers[query]), {'instructions': amount}


def render(task, instance, form, rng):
    shuffled = dict(instance)
    for field in ('edges', 'pairs', 'operands'):
        if field in instance:
            shuffled[field] = list(instance[field])
            rng.shuffle(shuffled[field])
    fields = shuffled
    descriptions = {
        'arithmetic': '求 operands 里两个整数的和。只输出整数。',
        'chain': '沿 edges 从 start 每次走一条有向边，正好走 hops 步。只输出终点。',
        'state': '从 initial 开始，依次执行 steps 中的运算。只输出最后的整数。',
        'retrieve': '在 pairs 中查找 query 对应的值。只输出该整数。',
        'graph': '从 start 开始依次按 route 的颜色走 edges 中的有向边。只输出终点。',
        'copy': '按原顺序复写 values。只输出 JSON 整数数组。',
        'sort': '将 values 升序排列，保留重复值。只输出 JSON 整数数组。',
        'dsl': '仅处理两个寄存器 0 和 1。依次用 steps 更新 initial。ADD 加、SUB 减、MUL 乘，COPY 把第 3 项指定寄存器的值抄到第 2 项指定寄存器。只输出 query 指定的寄存器值。',
    }
    if form == 'dev_format':
        return '参数记录\n' + '\n'.join(f'【{key}】{compact(value)}' for key, value in fields.items()) + '\n' + descriptions[task]
    if form == 'test_format':
        return descriptions[task] + '\n<数据>\n' + compact(fields) + '\n</数据>'

    if task == 'arithmetic':
        left, right = fields['operands']
        body = f'{left} + {right} = ?' if form == 'train_a' else f'将整数 {left} 与 {right} 相加。'
    elif task == 'chain':
        items = '，'.join(f'{left}→{right}' for left, right in fields['edges'])
        body = f'有向边：{items}。从 {fields["start"]} 恰走 {fields["hops"]} 步，终点是哪个？'
    elif task == 'state':
        items = '，'.join(f'{op.replace("*", "×")}{value}' for op, value in fields['steps'])
        body = f'x 初值为 {fields["initial"]}。依次执行 {items}。最后 x 等于多少？'
    elif task == 'retrieve':
        items = '，'.join(f'{key}={value}' for key, value in fields['pairs'])
        body = f'键值表：{items}。查找键 {fields["query"]} 对应的值。'
    elif task == 'graph':
        items = ' '.join(f'{left}-{color}>{right}' for left, color, right in fields['edges'])
        colors = ''.join(fields['route'])
        body = f'有向边按「起点-颜色>终点」记录。{items}\n从 {fields["start"]} 按颜色 {colors} 逐步走，终点是哪个？'
    elif task in {'copy', 'sort'}:
        action = '按原顺序逐项抄写' if task == 'copy' else '升序排列并保留重复值'
        body = f'对数组 {compact(fields["values"])} {action}。'
    else:
        names = 'AB'
        a, b = fields['initial']
        commands = '；'.join(f'{op} {names[register]} {names[operand] if op == "COPY" else operand}' for op, register, operand in fields['steps'])
        body = f'A={a}，B={b}。ADD 加、SUB 减、MUL 乘、COPY 把右侧寄存器的值复制到左侧。顺序执行 {commands}。求 {names[fields["query"]]}。'
    answer_type = '节点编号' if task in {'graph', 'chain'} else 'JSON 整数数组' if task in {'copy', 'sort'} else '整数'
    if form == 'train_a':
        return body + f'只输出{answer_type}。'
    return f'只输出{answer_type}。题目如下。\n' + body


def generate(task, split, band, count, seen):
    rng = get_rng(task, split, band)
    bounds = TASKS[task]
    test_bounds = dict(zip(('id_easy', 'id_hard', 'length_ood_low', 'length_ood_high'), bounds))
    test_bounds['format_ood'] = bounds[1]
    produced = 0
    for _ in range(count * 40):
        if produced == count:
            return
        amount = training_length(task, rng) if split == 'train' else rng.randint(*test_bounds[band])
        instance, answer, difficulty = make_instance(task, amount, rng, band)
        footprint = hashlib.sha256(compact(instance).encode()).hexdigest()
        if footprint in seen:
            continue
        seen.add(footprint)
        if band == 'format_ood':
            form = f'{split}_format'
        else:
            form = rng.choice(('train_a', 'train_b'))
        if band in {'id_easy', 'id_hard'}:
            regime = 'id'
        elif band.startswith('length_ood'):
            regime = 'length_ood'
        else:
            regime = band
        yield {
            'id': f'{task}-{footprint[:24]}', 'instance_sha256': footprint,
            'task': task, 'split': split, 'regime': regime, 'bucket': band,
            'difficulty': difficulty, 'template_id': f'{task}/{form}',
            'question': render(task, instance, form, rng), 'answer': answer, 'instance': instance,
        }
        produced += 1
    raise RuntimeError(f'Unable to generate {count} unique examples for {task}/{split}/{band}')


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + '.part')
    count = 0
    if path.suffix == '.gz':
        with pending.open('wb') as raw:
            with gzip.GzipFile(filename='', fileobj=raw, mode='wb', compresslevel=3, mtime=0) as out:
                for row in rows:
                    out.write(compact(row).encode() + b'\n')
                    count += 1
    else:
        with pending.open('w', encoding='utf-8') as out:
            for row in rows:
                out.write(compact(row) + '\n')
                count += 1
    pending.replace(path)
    return count


def create():
    for task in TASKS:
        seen = set()
        track = 'core' if task in CORE else 'extended'
        for split, count in (('test', 200), ('dev', 30)):
            bands = ('id_easy', 'id_hard', 'length_ood_low', 'length_ood_high', 'format_ood')
            rows = (row for band in bands for row in generate(task, split, band, count, seen))
            path = ROOT / 'benchmarks' / 'loopbench' / track / split / f'{task}.jsonl'
            print(f'{path.relative_to(ROOT)} {write_jsonl(path, rows):,}', flush=True)
        train_count = 50_000 if track == 'core' else 5_000
        path = ROOT / 'training' / 'synthetic' / track / f'{task}.jsonl.gz'
        rows = generate(task, 'train', 'train', train_count, seen)
        print(f'{path.relative_to(ROOT)} {write_jsonl(path, rows):,}', flush=True)


if __name__ == '__main__':
    create()
