#!/usr/bin/env python3
import argparse
import json
from collections import Counter
from pathlib import Path

import sentencepiece as spm

from generate import (OUTPUT, QUOTAS, WORKSPACE, arithmetic_steps, bucket_for, expected, explain, file_hash,
                      input_files, parse_integer, parse_response, problem, rows_in, step_expression, training_example)


def unique(rows):
    result = {}
    for row in rows:
        if row['id'] in result:
            raise ValueError(f"Duplicate item {row['id']}")
        result[row['id']] = row
    return result


def verify_raw_steps(src, teacher, trace):
    arithmetic = src['task'] == 'arithmetic'
    operations = arithmetic_steps(src) if arithmetic else src['instance']['steps']
    steps = teacher['step_responses']
    assert len(steps) == len(operations) == len(trace)
    current = 0 if arithmetic else src['instance']['initial']
    for index, ((first, second), step, result) in enumerate(zip(operations, steps, trace)):
        expression = step_expression(first, '+', second, current) if arithmetic else step_expression(current, first, second)
        assert step['expression'] == expression and step['seed'] == teacher['seed'] + index
        value = parse_integer(step['content'])
        assert value == int(result)
        current = value // 10 if arithmetic else value


def verify(bundle, journal):
    manifest = json.loads((OUTPUT / 'manifest.json').read_text(encoding='utf-8'))
    source, protected, provenance = input_files(bundle)
    assert provenance == manifest['source']
    assert manifest['quota'] == QUOTAS
    names = ('D1-program-answers.jsonl', 'D2-gemma-verified.jsonl')
    comparisons = []
    for name in names:
        path = OUTPUT / name
        records = unique(rows_in(path))
        meta = manifest['output'][name]
        assert file_hash(path) == meta['sha256'] and len(records) == meta['rows'] == 1000
        comparisons.append(records)
    d1, d2 = comparisons
    assert list(d1) == list(d2)

    matches = {}
    for task in QUOTAS:
        blocked = {row['instance_sha256'] for suffix in protected[task] for row in rows_in(bundle / suffix)}
        for row in rows_in(bundle / source[task]):
            if row['id'] in d2:
                assert row['split'] == 'train' and row['task'] == task
                assert row['instance_sha256'] not in blocked and row['id'] not in matches
                matches[row['id']] = row
    assert set(matches) == set(d2)

    attempts = list(rows_in(journal))
    accepted = unique(attempt for attempt in attempts if attempt['status'] == 'accepted')
    observed = {task: dict(Counter(a['status'] for a in attempts if a['task'] == task)) for task in QUOTAS}
    assert observed == manifest['attempts_by_task'] and set(d2) <= set(accepted)
    tokenizer = spm.SentencePieceProcessor(model_file=str(bundle / 'tokenizer' / 'looplm-8192.model'))
    counts = Counter()
    stepwise = Counter()
    prompt_tokens = 0
    completion_tokens = [0, 0]
    maximum_shape = [0, 0]
    for item, teacher_row in d2.items():
        src = matches[item]
        program_row = d1[item]
        attempt = accepted[item]
        assert {key: val for key, val in teacher_row.items() if key not in {'completion', 'text', 'teacher'}} == {
            key: val for key, val in program_row.items() if key not in {'completion', 'text'}}
        assert src['instance_sha256'] == teacher_row['instance_sha256']
        assert src['question'] == teacher_row['original_question']
        assert teacher_row['prompt'] == problem(src) + '\n可以简述过程，最后一行写“答案：”及结果。'
        task, bucket = src['task'], bucket_for(src)
        assert teacher_row['task'] == task and teacher_row['bucket'] == bucket
        counts[task, bucket] += 1
        answer, trace = expected(src)
        teacher = teacher_row['teacher']
        assert teacher['content'] == attempt['content'] and teacher['seed'] == attempt['seed']
        assert teacher['prompt_version'] == attempt['prompt_version']
        assert parse_response(task, teacher['content']) == (answer, trace) and teacher['verified_trace'] == trace
        assert teacher.get('step_responses') == attempt.get('step_responses')
        if 'step_responses' in teacher:
            verify_raw_steps(src, teacher, trace)
            stepwise[task] += 1
        assert teacher_row['answer'] == answer and program_row['completion'] == f'答案：{answer}'
        assert teacher_row['completion'] == f'{explain(src, trace)}\n答案：{answer}'
        prompt_tokens += len(tokenizer.encode(teacher_row['prompt']))
        for index, row in enumerate((program_row, teacher_row)):
            completion_tokens[index] += len(tokenizer.encode(row['completion']))
            assert row['text'] == training_example(row, row['completion'])['text']
            shape = len(tokenizer.encode(row['text'])) + 2
            maximum_shape[index] = max(maximum_shape[index], shape)
    required = {(task, bucket): count for task, buckets in QUOTAS.items() for bucket, count in buckets.items()}
    assert dict(counts) == required and max(maximum_shape) <= 512
    return {'rows_per_branch': len(d2), 'attempts': len(attempts), 'attempts_by_task': observed,
            'model_responses_verified_against_journal': len(d2), 'stepwise_samples': dict(stepwise), 'heldout_overlap': 0,
            'student_prompt_tokens': prompt_tokens, 'student_completion_tokens': dict(zip(names, completion_tokens)),
            'max_student_sequence_tokens_with_bos_eos': dict(zip(names, maximum_shape)),
            'journal_sha256': file_hash(journal), 'manifest_sha256': file_hash(OUTPUT / 'manifest.json')}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--bundle', type=Path, default=OUTPUT.parent / 'LoopLM-data')
    parser.add_argument('--journal', type=Path, default=WORKSPACE / 'work' / 'looplm_gemma' / 'run' / 'attempts.jsonl')
    args = parser.parse_args()
    result = verify(args.bundle, args.journal)
    rendered = json.dumps(result, ensure_ascii=False, indent=2) + '\n'
    (OUTPUT / 'verification.json').write_text(rendered, encoding='utf-8')
    print(rendered, end='')
