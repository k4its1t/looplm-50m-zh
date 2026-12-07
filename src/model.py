import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten


MODEL_SPECS = {
    'A': (256, 4, 7_212_288),
    'B': (512, 8, 24_648_192),
    'C': (768, 12, 52_307_712),
}
VOCAB_SIZE = 8192


def configure_metal():
    if not mx.metal.is_available():
        raise RuntimeError('Metal is unavailable on this Mac')
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(256 * 1024**2)


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.head_width = width // heads
        self.attention_norm = nn.RMSNorm(width)
        self.feedforward_norm = nn.RMSNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.output = nn.Linear(width, width, bias=False)
        self.gate = nn.Linear(width, 3 * width, bias=False)
        self.up = nn.Linear(width, 3 * width, bias=False)
        self.down = nn.Linear(3 * width, width, bias=False)
        self.rope = nn.RoPE(self.head_width)
        residual_scale = (2 * 18) ** -0.5
        self.output.weight = self.output.weight * residual_scale
        self.down.weight = self.down.weight * residual_scale

    def __call__(self, hidden, past=None):
        batch, length, width = hidden.shape
        qkv = self.qkv(self.attention_norm(hidden))
        qkv = qkv.reshape(batch, length, 3, self.heads, self.head_width)
        query, key, value = (qkv[:, :, i].transpose(0, 2, 1, 3) for i in range(3))
        offset = 0 if past is None else past[0].shape[2]
        query = self.rope(query, offset=offset)
        key = self.rope(key, offset=offset)
        if past is not None:
            key = mx.concatenate((past[0], key), axis=2)
            value = mx.concatenate((past[1], value), axis=2)
        attended = mx.fast.scaled_dot_product_attention(
            query, key, value, scale=self.head_width ** -0.5,
            mask='causal' if length > 1 else None,
        )
        hidden = hidden + self.output(attended.transpose(0, 2, 1, 3).reshape(batch, length, width))
        normalized = self.feedforward_norm(hidden)
        hidden = hidden + self.down(nn.silu(self.gate(normalized)) * self.up(normalized))
        return hidden, (key, value)


class LoopLM(nn.Module):
    def __init__(self, variant):
        super().__init__()
        width, heads, expected = MODEL_SPECS[variant]
        self.embedding = nn.Embedding(VOCAB_SIZE, width)
        self.prelude = Block(width, heads)
        self.core = [Block(width, heads) for _ in range(4)]
        self.coda = Block(width, heads)
        self.final_norm = nn.RMSNorm(width)
        size = sum(array.size for _, array in tree_flatten(self.parameters()))
        if size != expected:
            raise RuntimeError(f'{variant} parameter count {size:,} differs from {expected:,}')

    def hidden(self, tokens, repeats, cache=None, keep_cache=False):
        blocks = [self.prelude, *(self.core * repeats), self.coda]
        hidden = self.embedding(tokens)
        new_cache = []
        if cache is not None and len(blocks) != len(cache):
            raise ValueError('KV cache was made for a different repetition count')
        for index, block in enumerate(blocks):
            hidden, past = block(hidden, None if cache is None else cache[index])
            if keep_cache:
                new_cache.append(past)
        return hidden, new_cache

    def __call__(self, tokens, repeats, position=0):
        hidden, _ = self.hidden(tokens, repeats)
        return self.embedding.as_linear(self.final_norm(hidden[:, position:]))

    def decode(self, tokens, repeats, cache=None):
        hidden, next_cache = self.hidden(tokens, repeats, cache=cache, keep_cache=True)
        return self.embedding.as_linear(self.final_norm(hidden[:, -1])), next_cache
