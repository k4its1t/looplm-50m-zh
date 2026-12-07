#!/usr/bin/env python3
"""Interactive or single-prompt CLI chat for LoopLM checkpoints."""
import argparse
import random
import sys
from pathlib import Path

import mlx.core as mx

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from corpus import DATA, TOKENIZER_FILE, tokenize
from evaluator import Inference
from model import configure_metal
from trainer import checkpoint_state, resolve_checkpoint


REPO_ROOT = HERE.parent
DEFAULT_TOKENIZER = REPO_ROOT / 'tokenizer' / 'looplm-8192.model'
if not DEFAULT_TOKENIZER.is_file():
    DEFAULT_TOKENIZER = DATA / TOKENIZER_FILE
DEFAULT_RUN = REPO_ROOT / 'weights' / 'C500M-zh-pure-SFT-step-00000200'


def generate_reply(runner, question, *, max_new=160, temp=0.7, top_p=0.9, rep_penalty=1.15, greedy=False, seed=42):
    sp = runner.tokenizer
    ids = runner.encode(f'<|user|>\n{question}\n<|assistant|>\n')
    if len(ids) >= runner.context:
        return '', 'prompt_too_long'
    stop = {
        sp.eos_id(), sp.pad_id(), sp.bos_id(),
        sp.piece_to_id('<|user|>'), sp.piece_to_id('<|assistant|>'),
    }
    stop.discard(sp.unk_id())

    logits, cache = runner.model.decode(mx.array([ids]), runner.repeats)
    mx.eval(logits, cache)
    generated = []
    rng = random.Random(seed)
    steps = min(max_new, runner.context - len(ids))
    reason = 'context_limit' if (runner.context - len(ids)) < max_new else 'generation_limit'

    for step in range(steps):
        if greedy:
            nxt = int(mx.argmax(logits[0]).item())
        else:
            vals = logits[0].tolist()
            if rep_penalty != 1.0 and generated:
                for tok in set(generated[-64:]):
                    vals[tok] = vals[tok] / rep_penalty if vals[tok] > 0 else vals[tok] * rep_penalty
            probs = mx.softmax(mx.array(vals) / max(temp, 1e-5))
            mx.eval(probs)
            indexed = sorted(enumerate(probs.tolist()), key=lambda x: x[1], reverse=True)
            kept, cum = [], 0.0
            for idx, p in indexed:
                kept.append((idx, p))
                cum += p
                if cum >= top_p:
                    break
            r = rng.random() * sum(p for _, p in kept)
            acc, nxt = 0.0, kept[0][0]
            for idx, p in kept:
                acc += p
                if acc >= r:
                    nxt = idx
                    break
        if nxt in stop:
            reason = 'stop_token'
            break
        generated.append(nxt)
        if step + 1 < steps:
            logits, cache = runner.model.decode(mx.array([[nxt]]), runner.repeats, cache)
            mx.eval(logits, cache)
    return sp.decode(generated), reason


def main():
    parser = argparse.ArgumentParser(description='Chat with a LoopLM checkpoint')
    parser.add_argument('--run', type=Path, default=DEFAULT_RUN, help='Run directory or checkpoint path')
    parser.add_argument('--tokenizer', type=Path, default=DEFAULT_TOKENIZER, help='SentencePiece tokenizer path')
    parser.add_argument('--prompt', type=str, help='Single prompt to run and exit')
    parser.add_argument('--max-new', type=int, default=160)
    parser.add_argument('--temp', type=float, default=0.7)
    parser.add_argument('--top-p', type=float, default=0.9)
    parser.add_argument('--rep-penalty', type=float, default=1.15)
    parser.add_argument('--greedy', action='store_true')
    parser.add_argument('--repeats', type=int)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    configure_metal()
    ckpt = resolve_checkpoint(args.run)
    state = checkpoint_state(ckpt)
    repeats = args.repeats or state['config']['repeats']
    runner = Inference(ckpt, state['config'], tokenize(args.tokenizer), repeats)

    if args.prompt is not None:
        reply, reason = generate_reply(
            runner, args.prompt, max_new=args.max_new, temp=args.temp,
            top_p=args.top_p, rep_penalty=args.rep_penalty, greedy=args.greedy, seed=args.seed,
        )
        print(reply)
        return

    print(f'Loaded {ckpt} (R={repeats}). Type "exit" or Ctrl-D to quit.')
    turn = 0
    while True:
        try:
            user_input = input('\nUser> ').strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_input:
            continue
        if user_input.lower() in ('exit', 'quit'):
            break
        reply, reason = generate_reply(
            runner, user_input, max_new=args.max_new, temp=args.temp,
            top_p=args.top_p, rep_penalty=args.rep_penalty, greedy=args.greedy, seed=args.seed + turn,
        )
        turn += 1
        print(f'Assistant ({reason})> {reply}')


if __name__ == '__main__':
    main()
