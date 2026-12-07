import argparse
import errno
import importlib.metadata
import json
import platform
import socket
from pathlib import Path

from corpus import (CONTINUATION_PACK, DATA, DEFAULT_PACK, ENRICHED_PACK, HERE, TEACHER, TOKENIZER_FILE,
                    digest, make_continuation_pack, make_pack, read_json, read_pack, verify_inputs)
from sft_data import SFTBatches, SFT_FORMAT, SFT_PACK, prepare_sft, read_sft_pack


RUNS = HERE / 'runs'
DEFAULT_RUN = RUNS / 'C100M'
CONTINUATION_RUN = RUNS / 'C200M'
CONTINUATION_BASE = DEFAULT_RUN / 'checkpoints' / 'step-00003052'
SFT_RUN = RUNS / 'C100M-SFT'


def positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError('Expected a positive integer')
    return number


def rate(value):
    number = float(value)
    if not 0 < number <= 1:
        raise argparse.ArgumentTypeError('Expected a positive rate of at most 1')
    return number


def warmup(value):
    number = float(value)
    if not 0 < number < 1:
        raise argparse.ArgumentTypeError('Expected a fraction between 0 and 1')
    return number


def offline_probe():
    with socket.socket() as client:
        client.settimeout(1)
        try:
            client.connect(('127.0.0.1', 1))
        except OSError as error:
            return error.errno in (errno.EPERM, errno.EACCES)
    return False


def check(args):
    import mlx.core as mx
    from model import configure_metal

    configure_metal()
    value = (mx.ones((2, 2), stream=mx.gpu) @ mx.ones((2, 2), stream=mx.gpu)).tolist()
    manifest = args.pack / 'manifest.json'
    assistant_only = read_json(manifest).get('format') == SFT_FORMAT
    if assistant_only:
        info = read_sft_pack(args.pack)
        SFTBatches(args.pack, info, context=512)
        input_info = {'data_manifest_sha256': digest(args.data / 'manifest.json'),
                      'tokenizer_sha256': digest(args.data / TOKENIZER_FILE)}
        counts = {'training_objective': 'assistant_only', 'examples': info['examples'],
                  'supervised_answer_targets': info['supervised_targets']}
    else:
        info = read_pack(args.pack)
        input_info = verify_inputs(args.data, args.teacher)
        counts = {'pretrain_tokens': info['pretrain_tokens'], 'branch_tokens': info['branch_tokens'],
                  'paired_examples': info['teacher']['D2']['documents']}
    if any(info[key] != val for key, val in input_info.items()):
        raise ValueError('Pack and source bundle manifests differ')
    status = {'network_denied': offline_probe(), 'metal': mx.device_info(mx.gpu)['device_name'],
              'metal_result': value, 'macos': platform.mac_ver()[0],
              'packages': {name: importlib.metadata.version(name) for name in
                           ('mlx', 'mlx-metal', 'numpy', 'pyarrow', 'sentencepiece', 'pyahocorasick')},
              'pack': str(args.pack.resolve()), 'pack_sha256': digest(manifest), **counts}
    if 'previous_pack_sha256' in info:
        status['previous_pack_sha256'] = info['previous_pack_sha256']
        status['previous_targets_excluded'] = sum(row['source_target_offset'] for row in info['domains'].values())
    if info.get('supplements'):
        status['supplementary_pretrain_targets'] = {name: row['targets'] for name, row in info['supplements'].items()}
    print(json.dumps(status, ensure_ascii=False, indent=2), flush=True)
    if not status['network_denied']:
        raise RuntimeError('Use run.sh to verify the OS-level offline policy')


def input_args(parser):
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--teacher', type=Path, default=TEACHER)
    parser.add_argument('--pack', type=Path, default=DEFAULT_PACK)


def training_args(parser):
    parser.add_argument('--pack', type=Path, default=DEFAULT_PACK)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop-at-step', type=positive)
    parser.add_argument('--checkpoint-every', type=positive)
    parser.add_argument('--variant', choices=('A', 'B', 'C'))
    parser.add_argument('--context', type=positive)
    parser.add_argument('--repeats', type=int, choices=(1, 2, 3, 4))
    parser.add_argument('--accumulation', type=positive)
    parser.add_argument('--learning-rate', type=rate)
    parser.add_argument('--warmup-fraction', type=warmup)
    parser.add_argument('--seed', type=int)


def main():
    parser = argparse.ArgumentParser(description='Local-only LoopLM model training and evaluation')
    commands = parser.add_subparsers(dest='command', required=True)
    input_args(commands.add_parser('check', help='Verify data, wheels, Metal and the offline policy'))
    prep = commands.add_parser('prepare', help='Build a local token pack from frozen sources')
    input_args(prep)
    prep.add_argument('--tokens', type=positive, default=100_000_000)
    prep.add_argument('--branch-tokens', type=positive, default=1_000_000)
    prep.add_argument('--teacher-limit', type=positive, default=1000)
    prep.add_argument('--seed', type=int, default=42)
    prep_next = commands.add_parser('prepare-next', help='Pack new targets after a verified prior pack')
    input_args(prep_next)
    prep_next.set_defaults(pack=CONTINUATION_PACK)
    prep_next.add_argument('--previous-pack', type=Path, default=DEFAULT_PACK)
    prep_next.add_argument('--source-pack', type=Path, help='Reuse a rebuilt full prefix and suffix')
    prep_next.add_argument('--tokens', type=positive, default=100_000_000)
    prep_next.add_argument('--branch-tokens', type=positive, default=1_000_000)
    enriched = commands.add_parser('prepare-enriched', help='Mix audited supplementary data into the next stage')
    enriched.add_argument('--base-pack', type=Path, default=CONTINUATION_PACK)
    enriched.add_argument('--supplement', type=Path, default=HERE.parent / 'LoopLM-corpus-supplement')
    enriched.add_argument('--pack', type=Path, default=ENRICHED_PACK)
    enriched.add_argument('--math-tokens', type=positive, default=2_000_000)
    enriched.add_argument('--reasoning-tokens', type=positive, default=3_000_000)
    sft_prep = commands.add_parser('prepare-sft', help='Pack audited examples with answer boundaries')
    sft_prep.add_argument('--enriched-pack', type=Path, default=ENRICHED_PACK)
    sft_prep.add_argument('--supplement', type=Path, default=HERE.parent / 'LoopLM-corpus-supplement')
    sft_prep.add_argument('--pack', type=Path, default=SFT_PACK)
    train = commands.add_parser('train', help='Pretrain from scratch or resume the same run')
    training_args(train)
    train.set_defaults(branch=None, base=None)
    continuation = commands.add_parser('continue', help='Extend pretraining on a verified new token pack')
    training_args(continuation)
    continuation.add_argument('--base', type=Path, default=CONTINUATION_BASE)
    continuation.set_defaults(branch=None, pack=CONTINUATION_PACK, run=CONTINUATION_RUN)
    sft = commands.add_parser('sft', help='Fine-tune a local checkpoint on assistant answer tokens')
    training_args(sft)
    sft.add_argument('--base', type=Path, default=CONTINUATION_BASE)
    sft.set_defaults(branch=None, pack=SFT_PACK, run=SFT_RUN)
    distill = commands.add_parser('distill', help='Continue pretraining from a common base checkpoint')
    training_args(distill)
    distill.add_argument('--branch', choices=('D0', 'D1', 'D2'), required=True)
    distill.add_argument('--base', type=Path, default=DEFAULT_RUN)
    evaluation = commands.add_parser('evaluate', help='Run frozen, local benchmarks from a checkpoint')
    evaluation.add_argument('--run', type=Path, default=DEFAULT_RUN)
    evaluation.add_argument('--data', type=Path, default=DATA)
    evaluation.add_argument('--split', choices=('dev', 'test'), default='dev')
    evaluation.add_argument('--suite', choices=('core', 'lm-loopbench', 'extended', 'public', 'all'), default='core')
    evaluation.add_argument('--output', type=Path)
    evaluation.add_argument('--limit', type=positive)
    evaluation.add_argument('--max-new-tokens', type=positive, default=64)
    evaluation.add_argument('--repeats', type=int, choices=(1, 2, 3, 4, 8, 16))
    round3_check = commands.add_parser('check-round3', help='Verify both final continuation configurations offline')
    round3_check.add_argument('--output', type=Path)
    round3_evaluate = commands.add_parser('evaluate-round3', help='Score a checkpoint on the final round development sets')
    round3_evaluate.add_argument('--run', type=Path, required=True)
    round3_evaluate.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    if args.command == 'check':
        check(args)
    elif args.command == 'prepare':
        make_pack(args.data, args.teacher, args.pack, args.tokens, args.branch_tokens, args.seed, args.teacher_limit)
    elif args.command == 'prepare-next':
        make_continuation_pack(args.data, args.teacher, args.previous_pack, args.pack,
                               args.tokens, args.branch_tokens, args.source_pack)
    elif args.command == 'prepare-enriched':
        from supplements import prepare_enriched_pack
        prepare_enriched_pack(args.base_pack, args.supplement, args.pack, args.math_tokens, args.reasoning_tokens)
    elif args.command == 'prepare-sft':
        prepare_sft(args.enriched_pack, args.supplement, args.pack)
    elif args.command == 'evaluate':
        from evaluator import evaluate
        evaluate(args)
    elif args.command in ('check-round3', 'evaluate-round3'):
        if not offline_probe():
            raise RuntimeError('Use run.sh to verify the OS-level offline policy')
        from tools import round3_eval as final_round
        if args.command == 'check-round3':
            final_round.preflight(args.output)
        else:
            final_round.evaluate(args.run, args.output)
    else:
        if args.context is not None and not 2 <= args.context <= 512:
            parser.error('Training context must be between 2 and 512')
        if args.run is None:
            args.run = DEFAULT_RUN if args.branch is None else RUNS / f'C100M-{args.branch}'
        from trainer import execute
        execute(args)


if __name__ == '__main__':
    main()
