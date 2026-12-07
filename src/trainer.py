import fcntl
import json
import math
import operator
import re
import signal
import tempfile
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from corpus import PackedMix, digest, read_json, read_pack, streams_for, write_json
from model import LoopLM, configure_metal
from sft_data import SFTBatches, read_sft_pack


STEP_NAME = re.compile(r'step-(\d{8})\Z')


def resolve_checkpoint(path):
    if (path / 'state.json').is_file():
        return path.resolve()
    candidates = []
    folder = path / 'checkpoints'
    if folder.is_dir():
        for item in folder.iterdir():
            if STEP_NAME.fullmatch(item.name) and item.is_dir() and (item / 'state.json').is_file():
                candidates.append(item)
    if not candidates:
        raise FileNotFoundError(f'No complete checkpoint in {path}')
    return max(candidates).resolve()


def checkpoint_state(checkpoint, optimizer=False):
    state = read_json(checkpoint / 'state.json')
    if state['schema'] != 1:
        raise ValueError('Unsupported checkpoint schema')
    files = ('model.safetensors', 'optimizer.safetensors') if optimizer else ('model.safetensors',)
    for name in files:
        if digest(checkpoint / name) != state['files'][name]:
            raise ValueError(f'Checkpoint checksum mismatch: {checkpoint / name}')
    return state


def save_checkpoint(run, model, optimizer, state):
    folder = run / 'checkpoints'
    folder.mkdir(exist_ok=True)
    path = folder / f'step-{state["step"]:08d}'
    if not path.exists():
        with tempfile.TemporaryDirectory(prefix='.pending-', dir=folder) as name:
            tmp = Path(name)
            params, moments = model.parameters(), optimizer.state
            mx.eval(params, moments)
            mx.synchronize()
            mx.save_safetensors(str(tmp / 'model.safetensors'), dict(tree_flatten(params)))
            mx.save_safetensors(str(tmp / 'optimizer.safetensors'), dict(tree_flatten(moments)))
            files = {name: digest(tmp / name) for name in ('model.safetensors', 'optimizer.safetensors')}
            write_json(tmp / 'state.json', {**state, 'files': files})
            tmp.rename(path)
    write_json(run / 'latest.json', {'checkpoint': path.relative_to(run).as_posix(),
                                    'step': state['step'], 'tokens': state['tokens']})
    print(f'Checkpoint {path.resolve()}', flush=True)
    return path


def new_optimizer(rate):
    return optim.MultiOptimizer(
        [optim.AdamW(rate, betas=[0.9, 0.95], weight_decay=0.0),
         optim.AdamW(rate, betas=[0.9, 0.95], weight_decay=0.1)],
        [lambda name, value: 'norm' in name],
    )


def sum_loss(model, ids, valid, repeats):
    logits = model(ids[:, :-1], repeats)
    losses = nn.losses.cross_entropy(logits, ids[:, 1:], reduction='none')
    active = mx.arange(losses.shape[1]) < valid
    return mx.sum(mx.where(active, losses, 0.0))


def answer_loss(model, ids, first_answer, repeats):
    logits = model(ids[:, :-1], repeats, position=first_answer - 1)
    return nn.losses.cross_entropy(logits, ids[:, first_answer:], reduction='sum')


def schedule(config, tokens):
    total = config['total_tokens']
    warmup = max(1.0, total * config['warmup_fraction'])
    if tokens < warmup:
        initial = config.get('start_learning_rate', 0.0)
        return initial + (config['learning_rate'] - initial) * (tokens / warmup)
    progress = (tokens - warmup) / max(1.0, total - warmup)
    scale = 0.10 + 0.90 * (1 + math.cos(math.pi * progress)) / 2
    return config['learning_rate'] * scale


def optimizer_step(model, loss_and_grad, optimizer, data, config, prior_tokens):
    count = 0
    total_loss = 0.0
    accumulated = None
    assistant_only = config.get('training_objective') == 'assistant_only'
    start = time.monotonic()
    for _ in range(config['accumulation']):
        if data.remaining == 0:
            break
        ids, valid = data.batch(config['context'], pad=3)
        loss, grad = loss_and_grad(model, mx.array(ids), valid, config['repeats'])
        accumulated = grad if accumulated is None else tree_map(operator.add, accumulated, grad)
        mx.eval(loss, accumulated)
        total_loss += float(loss.item())
        count += ids.shape[1] - valid if assistant_only else valid
    mean_loss = total_loss / count
    gradients = tree_map(lambda grad: grad / count, accumulated)
    gradients, norm = optim.clip_grad_norm(gradients, 1.0)
    mx.eval(norm, gradients)
    grad_norm = float(norm.item())
    if not (math.isfinite(mean_loss) and math.isfinite(grad_norm)):
        raise FloatingPointError('Non-finite loss or gradient norm. The last complete checkpoint is retained.')
    rate = schedule(config, prior_tokens + count)
    optimizer.learning_rate = rate
    optimizer.update(model, gradients)
    mx.eval(model.state, optimizer.state)
    mx.synchronize()
    seconds = time.monotonic() - start
    return {'targets': count, 'loss': mean_loss, 'gradient_norm': grad_norm, 'learning_rate': rate,
            'seconds': seconds, 'tokens_per_second': count / max(seconds, 1e-9),
            'mlx_peak_mib': mx.get_peak_memory() / 1024**2}


def new_config(args, info, pack_hash, base_state):
    continuing = args.command == 'continue'
    assistant_only = args.command == 'sft'
    if base_state is None:
        architecture = {'variant': 'C', 'context': 512, 'repeats': 4, 'accumulation': 64}
    else:
        origin = base_state['config']
        architecture = {key: origin[key] for key in ('variant', 'context', 'repeats', 'accumulation')}
    if assistant_only:
        architecture['accumulation'] = 16
    for key in architecture:
        value = getattr(args, key)
        if value is not None:
            if base_state is not None and key != 'accumulation' and value != architecture[key]:
                raise ValueError(f'Continuation must use the base checkpoint {key}')
            architecture[key] = value
    default_rate = {'train': 3e-4, 'continue': 1e-4, 'distill': 2e-4, 'sft': 3e-5}[args.command]
    total = info['supervised_targets'] if assistant_only else (
        info['pretrain_tokens'] if args.branch is None else info['branch_tokens'])
    checkpoint_every = {'train': 100, 'continue': 100, 'distill': 20, 'sft': 50}[args.command]
    config = {'schema': 1, **architecture, 'branch': args.branch, 'pack_sha256': pack_hash,
              'tokenizer_sha256': info['tokenizer_sha256'],
              'data_manifest_sha256': info['data_manifest_sha256'],
              'total_tokens': total,
              'learning_rate': args.learning_rate if args.learning_rate is not None else default_rate,
              'warmup_fraction': args.warmup_fraction if args.warmup_fraction is not None else 0.02,
              'seed': args.seed if args.seed is not None else 42,
              'checkpoint_every': args.checkpoint_every if args.checkpoint_every is not None else checkpoint_every}
    if assistant_only:
        config['training_objective'] = 'assistant_only'
    if base_state is not None:
        prior = base_state['config']
        if prior['tokenizer_sha256'] != info['tokenizer_sha256']:
            raise ValueError('The initial checkpoint must use the same tokenizer')
        if not assistant_only and (prior['branch'] is not None or prior.get('training_objective') == 'assistant_only'):
            raise ValueError('Continuation expects a pretraining checkpoint')
        config['base_model_sha256'] = base_state['files']['model.safetensors']
        if continuing:
            if base_state['tokens'] != prior['total_tokens'] or not base_state['step']:
                raise ValueError('Extending pretraining requires the completed prior training stage')
            if info.get('previous_pack_sha256') != prior['pack_sha256']:
                raise ValueError('The new pack must follow the source checkpoint token pack')
            config.update(prior_pretraining_tokens=prior.get('prior_pretraining_tokens', 0) + base_state['tokens'],
                          optimizer_step_offset=prior.get('optimizer_step_offset', 0) + base_state['step'],
                          base_optimizer_sha256=base_state['files']['optimizer.safetensors'],
                          start_learning_rate=base_state['last_update']['learning_rate'])
    return config


def load_resume(args, pack_hash, run):
    checkpoint = resolve_checkpoint(run)
    state = checkpoint_state(checkpoint, optimizer=True)
    config = state['config']
    if (config['pack_sha256'] != pack_hash or config['branch'] != args.branch
            or ('prior_pretraining_tokens' in config) != (args.command == 'continue')
            or (config.get('training_objective') == 'assistant_only') != (args.command == 'sft')):
        raise ValueError('Resume requires the original token pack and training stage')
    for key in ('variant', 'context', 'repeats', 'accumulation', 'learning_rate', 'warmup_fraction', 'seed', 'checkpoint_every'):
        value = getattr(args, key)
        if value is not None and value != config[key]:
            raise ValueError(f'Resume requires the saved {key} value')
    return checkpoint, state


def restore_metrics(path, step):
    if not path.exists():
        return
    with path.open('rb+') as stream:
        offset = 0
        for line in iter(stream.readline, b''):
            if not line.endswith(b'\n'):
                break
            try:
                recorded = json.loads(line)['step']
            except (ValueError, KeyError):
                break
            if recorded > step:
                break
            offset = stream.tell()
        stream.truncate(offset)


def execute(args):
    configure_metal()
    continuing = args.command == 'continue'
    assistant_only = args.command == 'sft'
    run = args.run.resolve()
    pack = args.pack.resolve()
    info = read_sft_pack(pack) if assistant_only else read_pack(pack)
    pack_hash = digest(pack / 'manifest.json')
    if args.resume and not run.is_dir():
        raise FileNotFoundError(f'No run to resume at {run}')
    run.mkdir(parents=True, exist_ok=True)
    with (run / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resume:
            origin, state = load_resume(args, pack_hash, run)
            config = state['config']
            cursor = state['cursors']
        else:
            occupied = [path for path in run.iterdir() if path.name != 'run.lock']
            if any(path.name != 'checkpoints' or not path.is_dir()
                   or any(not child.name.startswith('.pending-') for child in path.iterdir()) for path in occupied):
                raise FileExistsError(f'Run directory already contains results: {run}. Use --resume or another --run.')
            origin = resolve_checkpoint(args.base) if args.base is not None else None
            base = None if origin is None else checkpoint_state(origin, optimizer=continuing)
            config = new_config(args, info, pack_hash, base)
            state = {'schema': 1, 'step': 0, 'tokens': 0, 'config': config}
            cursor = None

        data = (SFTBatches(pack, info, config['context'], cursor) if assistant_only
                else PackedMix(streams_for(pack, info, config['branch']), cursor))
        if config['total_tokens'] - data.remaining != state['tokens']:
            raise ValueError('Checkpoint token counter and data cursors disagree')
        if data.remaining == 0:
            print(f'Run already reached {state["tokens"]:,} tokens. Checkpoint {origin}', flush=True)
            return origin
        if args.stop_at_step is not None and args.stop_at_step <= state['step']:
            raise ValueError('--stop-at-step must be greater than the current checkpoint step')

        mx.random.seed(config['seed'])
        model = LoopLM(config['variant'])
        optimizer = new_optimizer(config['learning_rate'])
        if origin is not None:
            model.load_weights(str(origin / 'model.safetensors'), strict=True)
        if args.resume or continuing:
            optimizer.state = tree_unflatten(list(mx.load(str(origin / 'optimizer.safetensors')).items()))
            expected_step = config.get('optimizer_step_offset', 0) + state['step']
            if any(int(item['step'].item()) != expected_step for item in optimizer.state['states']):
                raise ValueError('Saved optimizer steps disagree with the checkpoint')
        else:
            optimizer.init(model.trainable_parameters())
        if not args.resume:
            state['cursors'] = dict(data.cursors)
        mx.eval(model.state, optimizer.state)
        loss_and_grad = nn.value_and_grad(model, answer_loss if assistant_only else sum_loss)

        stop_signal = None

        def request_stop(signum, frame):
            nonlocal stop_signal
            stop_signal = signum

        prior_handlers = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
        checkpoint = origin if args.resume else None
        try:
            metrics_path = run / 'metrics.jsonl'
            if not args.resume:
                checkpoint = save_checkpoint(run, model, optimizer, state)
                write_json(run / 'config.json', config)
            else:
                restore_metrics(metrics_path, state['step'])
            mx.reset_peak_memory()
            with metrics_path.open('a', encoding='utf-8') as metrics:
                while data.remaining and stop_signal is None:
                    result = optimizer_step(model, loss_and_grad, optimizer, data, config, state['tokens'])
                    state['step'] += 1
                    state['tokens'] += result['targets']
                    state['cursors'] = dict(data.cursors)
                    state['last_update'] = result
                    metrics.write(json.dumps({'step': state['step'], 'tokens': state['tokens'], **result}, allow_nan=False) + '\n')
                    metrics.flush()
                    print(f"step {state['step']:5d}  {state['tokens']:,}/{config['total_tokens']:,} tok  "
                          f"loss {result['loss']:.4f}  {result['tokens_per_second']:.0f} tok/s  "
                          f"peak {result['mlx_peak_mib']:.0f} MiB", flush=True)
                    capped = args.stop_at_step is not None and state['step'] >= args.stop_at_step
                    if stop_signal is not None or capped or not data.remaining or state['step'] % config['checkpoint_every'] == 0:
                        checkpoint = save_checkpoint(run, model, optimizer, state)
                    if capped:
                        break
            if stop_signal is not None and state['step'] and (checkpoint is None or checkpoint.name != f'step-{state["step"]:08d}'):
                checkpoint = save_checkpoint(run, model, optimizer, state)
        finally:
            for signum, handler in prior_handlers.items():
                signal.signal(signum, handler)
        if stop_signal is not None:
            print('Stopped at a complete update. Use --resume to continue.', flush=True)
            raise SystemExit(128 + stop_signal)
        return checkpoint
