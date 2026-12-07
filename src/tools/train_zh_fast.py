#!/usr/bin/env python3
"""Accelerated 100% offline FP16 mixed-precision / FP32 + mx.compile trainer for LoopLM."""
import argparse
import fcntl
import json
import math
import operator
import shutil
import signal
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_map, tree_unflatten

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from corpus import PackedMix, digest, write_json
from looplm import offline_probe
from model import LoopLM, configure_metal
from tools.build_round4_zh_pure import read_pure_pack
from trainer import checkpoint_state, new_optimizer, resolve_checkpoint, restore_metrics, save_checkpoint, schedule


MILESTONE_STEPS = {0, 1500, 3052, 4500}


def streams_for_pure(pack, info):
    return {
        name: (pack / row['file'], 0, row['targets'])
        for name, row in info['streams'].items()
        if row['targets'] > 0
    }


def pull_micro_batch(data, micro_batch, context, pad=3):
    rows = []
    valids = []
    total_valid = 0
    for _ in range(micro_batch):
        if data.remaining == 0:
            break
        ids, valid = data.batch(context, pad=pad)
        rows.append(ids[0])
        valids.append(valid)
        total_valid += valid
    if not rows:
        return None, None, 0
    while len(rows) < micro_batch:
        rows.append(np.full((context + 1,), pad, dtype=np.int32))
        valids.append(0)
    return np.stack(rows, axis=0), np.asarray(valids, dtype=np.int32), total_valid


def prune_checkpoints(run_dir, keep_milestones):
    folder = run_dir / 'checkpoints'
    if not folder.is_dir():
        return
    ckpts = sorted(
        p for p in folder.iterdir()
        if p.is_dir() and p.name.startswith('step-') and (p / 'state.json').is_file()
    )
    if len(ckpts) <= 2:
        return
    latest_two = {p.name for p in ckpts[-2:]}
    for p in ckpts:
        step_num = int(p.name.split('-')[1])
        if step_num in keep_milestones or p.name in latest_two:
            continue
        shutil.rmtree(p, ignore_errors=True)


def execute_fast(args):
    if not offline_probe():
        raise RuntimeError('Refusing to run without OS-level offline sandbox (network must be denied)')
    configure_metal()

    run = args.run.resolve()
    pack = args.pack.resolve()
    info = read_pure_pack(pack)
    pack_hash = digest(pack / 'manifest.json')
    if args.resume and not run.is_dir():
        raise FileNotFoundError(f'No run to resume at {run}')
    run.mkdir(parents=True, exist_ok=True)

    with (run / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resume:
            origin = resolve_checkpoint(run)
            state = checkpoint_state(origin, optimizer=True)
            config = state['config']
            if config['pack_sha256'] != pack_hash or config.get('precision') not in ('fp16_mixed', 'fp32'):
                raise ValueError('Resume checkpoint does not match the current pack or trainer config')
            if args.precision is not None and args.precision != config['precision']:
                raise ValueError(f'Resume requires saved precision {config["precision"]}')
            cursor = state['cursors']
            loss_scale = float(state.get('loss_scale', args.loss_scale))
            clean_steps = int(state.get('clean_steps', 0))
        else:
            occupied = [p for p in run.iterdir() if p.name != 'run.lock']
            if any(p.name != 'checkpoints' or not p.is_dir()
                   or any(not c.name.startswith('.pending-') for c in p.iterdir()) for p in occupied):
                raise FileExistsError(f'Run directory already contains results: {run}. Use --resume or another --run.')
            origin = resolve_checkpoint(args.base) if args.base is not None else None
            base = None if origin is None else checkpoint_state(origin, optimizer=False)
            precision = args.precision or 'fp16_mixed'
            config = {
                'schema': 1,
                'variant': 'C',
                'context': args.context,
                'repeats': args.repeats,
                'micro_batch': args.micro_batch,
                'accumulation': args.accumulation,
                'branch': None,
                'precision': precision,
                'pack_sha256': pack_hash,
                'tokenizer_sha256': info['tokenizer_sha256'],
                'data_manifest_sha256': info['data_manifest_sha256'],
                'total_tokens': info['pretrain_tokens'],
                'learning_rate': args.learning_rate,
                'warmup_fraction': args.warmup_fraction,
                'seed': args.seed,
                'checkpoint_every': args.checkpoint_every,
            }
            if base is not None:
                if base['config']['tokenizer_sha256'] != info['tokenizer_sha256']:
                    raise ValueError('Base checkpoint uses a different tokenizer')
                config['base_model_sha256'] = base['files']['model.safetensors']
                config['base_checkpoint'] = str(origin)
            loss_scale = float(args.loss_scale)
            clean_steps = 0
            state = {
                'schema': 1,
                'step': 0,
                'tokens': 0,
                'loss_scale': loss_scale,
                'clean_steps': clean_steps,
                'config': config,
            }
            cursor = None

        data = PackedMix(streams_for_pure(pack, info), cursor)
        if config['total_tokens'] - data.remaining != state['tokens']:
            raise ValueError('Checkpoint token counter and data cursors disagree')
        if data.remaining == 0:
            print(f'Run already reached {state["tokens"]:,} tokens. Checkpoint {origin}', flush=True)
            return origin
        if args.stop_at_step is not None and args.stop_at_step <= state['step']:
            raise ValueError('--stop-at-step must be greater than current checkpoint step')

        mx.random.seed(config['seed'])
        master = LoopLM(config['variant'])
        compute = LoopLM(config['variant'])
        optimizer = new_optimizer(config['learning_rate'])
        if origin is not None:
            master.load_weights(str(origin / 'model.safetensors'), strict=True)
        if args.resume:
            optimizer.state = tree_unflatten(list(mx.load(str(origin / 'optimizer.safetensors')).items()))
            if any(int(item['step'].item()) != state['step'] for item in optimizer.state['states']):
                raise ValueError('Saved optimizer step disagrees with checkpoint step')
        else:
            optimizer.init(master.trainable_parameters())
        if not args.resume:
            state['cursors'] = dict(data.cursors)
        mx.eval(master.state, optimizer.state)

        precision = config['precision']
        repeats = config['repeats']
        context = config['context']
        mb = config['micro_batch']
        accum = config['accumulation']
        total_steps_est = math.ceil(config['total_tokens'] / (mb * accum * context))
        keep_milestones = MILESTONE_STEPS | {total_steps_est}

        if precision == 'fp16_mixed':
            def loss_fn(model, ids, valid_vec, scale_arr):
                logits = model(ids[:, :-1], repeats)
                losses = nn.losses.cross_entropy(logits.astype(mx.float32), ids[:, 1:], reduction='none')
                active = mx.arange(losses.shape[1])[None, :] < valid_vec[:, None]
                return mx.sum(mx.where(active, losses, 0.0)) * scale_arr

            vg = nn.value_and_grad(compute, loss_fn)

            @mx.compile
            def fwd_bwd(c_params, ids, valid_vec, scale_arr):
                compute.update(c_params)
                loss, grad = vg(compute, ids, valid_vec, scale_arr)
                return loss, tree_map(lambda a: a.astype(mx.float32), grad)
        else:
            def loss_fn(model, ids, valid_vec, _scale_arr):
                logits = model(ids[:, :-1], repeats)
                losses = nn.losses.cross_entropy(logits, ids[:, 1:], reduction='none')
                active = mx.arange(losses.shape[1])[None, :] < valid_vec[:, None]
                return mx.sum(mx.where(active, losses, 0.0))

            vg = nn.value_and_grad(compute, loss_fn)

            @mx.compile
            def fwd_bwd(c_params, ids, valid_vec, scale_arr):
                compute.update(c_params)
                return vg(compute, ids, valid_vec, scale_arr)

        stop_signal = None

        def request_stop(signum, frame):
            nonlocal stop_signal
            stop_signal = signum

        prior_handlers = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
        checkpoint = origin if args.resume else None
        try:
            metrics_path = run / 'metrics.jsonl'
            if not args.resume:
                checkpoint = save_checkpoint(run, master, optimizer, state)
                write_json(run / 'config.json', config)
            else:
                restore_metrics(metrics_path, state['step'])
            mx.reset_peak_memory()
            with metrics_path.open('a', encoding='utf-8') as metrics:
                while data.remaining and stop_signal is None:
                    saved_cursors = dict(data.cursors)
                    saved_remaining = data.remaining
                    t0 = time.monotonic()

                    if precision == 'fp16_mixed':
                        c_params = tree_map(lambda a: a.astype(mx.float16), master.parameters())
                        scale_factor = loss_scale / (mb * context)
                    else:
                        c_params = master.parameters()
                        scale_factor = 1.0
                    scale_arr = mx.array(scale_factor, dtype=mx.float32)

                    acc_grad = None
                    tot_loss = 0.0
                    count = 0
                    for _ in range(accum):
                        ids_np, valids_np, n_valid = pull_micro_batch(data, mb, context, pad=3)
                        if ids_np is None:
                            break
                        scaled_loss, grad_fp32 = fwd_bwd(c_params, mx.array(ids_np), mx.array(valids_np), scale_arr)
                        acc_grad = grad_fp32 if acc_grad is None else tree_map(operator.add, acc_grad, grad_fp32)
                        mx.eval(scaled_loss, acc_grad)
                        tot_loss += float(scaled_loss.item()) / scale_factor
                        count += n_valid

                    mean_loss = tot_loss / count
                    effective_scale = count * scale_factor
                    gradients = tree_map(lambda g: g / effective_scale, acc_grad)
                    gradients, norm = optim.clip_grad_norm(gradients, 1.0)
                    mx.eval(norm, gradients)
                    grad_norm = float(norm.item())

                    if not (math.isfinite(mean_loss) and math.isfinite(grad_norm)):
                        if precision == 'fp16_mixed' and loss_scale > 1.0:
                            loss_scale = max(1.0, loss_scale / 2.0)
                            clean_steps = 0
                            data.cursors = dict(saved_cursors)
                            data.remaining = saved_remaining
                            print(f'[fp16_mixed] Non-finite step; lowering loss_scale to {loss_scale} and retrying...', flush=True)
                            continue
                        raise FloatingPointError('Non-finite loss or gradient norm.')

                    rate = schedule(config, state['tokens'] + count)
                    optimizer.learning_rate = rate
                    optimizer.update(master, gradients)
                    mx.eval(master.state, optimizer.state)
                    mx.synchronize()
                    seconds = time.monotonic() - t0

                    if precision == 'fp16_mixed':
                        clean_steps += 1
                        if clean_steps >= 500 and loss_scale < 64.0:
                            loss_scale = min(64.0, loss_scale * 2.0)
                            clean_steps = 0

                    result = {
                        'targets': count,
                        'loss': mean_loss,
                        'gradient_norm': grad_norm,
                        'learning_rate': rate,
                        'loss_scale': loss_scale if precision == 'fp16_mixed' else 1.0,
                        'seconds': seconds,
                        'tokens_per_second': count / max(seconds, 1e-9),
                        'mlx_peak_mib': mx.get_peak_memory() / 1024**2,
                    }

                    state['step'] += 1
                    state['tokens'] += count
                    state['cursors'] = dict(data.cursors)
                    state['loss_scale'] = loss_scale
                    state['clean_steps'] = clean_steps
                    state['last_update'] = result
                    metrics.write(json.dumps({'step': state['step'], 'tokens': state['tokens'], **result}, allow_nan=False) + '\n')
                    metrics.flush()
                    print(
                        f"step {state['step']:5d}  {state['tokens']:,}/{config['total_tokens']:,} tok  "
                        f"loss {mean_loss:.4f}  gnorm {grad_norm:.2f}  lr {rate:.2e}  "
                        f"{result['tokens_per_second']:.0f} tok/s  peak {result['mlx_peak_mib']:.0f} MiB",
                        flush=True,
                    )
                    capped = args.stop_at_step is not None and state['step'] >= args.stop_at_step
                    if stop_signal is not None or capped or not data.remaining or state['step'] % config['checkpoint_every'] == 0:
                        checkpoint = save_checkpoint(run, master, optimizer, state)
                        prune_checkpoints(run, keep_milestones | {state['step']})
                    if capped:
                        break
            if stop_signal is not None and state['step'] and (checkpoint is None or checkpoint.name != f'step-{state["step"]:08d}'):
                checkpoint = save_checkpoint(run, master, optimizer, state)
                prune_checkpoints(run, keep_milestones | {state['step']})
        finally:
            for signum, handler in prior_handlers.items():
                signal.signal(signum, handler)
        if stop_signal is not None:
            print('Stopped at a complete update. Use --resume to continue.', flush=True)
            raise SystemExit(128 + stop_signal)
        return checkpoint


def main():
    parser = argparse.ArgumentParser(description='Offline FP16 mixed-precision / FP32 trainer for LoopLM')
    parser.add_argument('--pack', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--base', type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop-at-step', type=int)
    parser.add_argument('--precision', choices=('fp16_mixed', 'fp32'))
    parser.add_argument('--loss-scale', type=float, default=16.0)
    parser.add_argument('--context', type=int, default=512)
    parser.add_argument('--repeats', type=int, default=4)
    parser.add_argument('--micro-batch', type=int, default=2)
    parser.add_argument('--accumulation', type=int, default=32)
    parser.add_argument('--learning-rate', type=float, default=6e-5)
    parser.add_argument('--warmup-fraction', type=float, default=0.03)
    parser.add_argument('--checkpoint-every', type=int, default=100)
    parser.add_argument('--seed', type=int, default=20261205)
    args = parser.parse_args()
    execute_fast(args)


if __name__ == '__main__':
    main()
