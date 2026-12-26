#!/usr/bin/env python3
"""Compute the expected choices and logits of the small Qwen4 decoder.

This is a second implementation of the text decoder, kept apart from the Rust one: it evaluates
the whole sequence layer by layer in 64-bit floats, where the Rust decoder advances one token at a
time in 32-bit floats. It uses the formulas of the published model code and only the standard
library. The weights are generated from the tensor names, as the Rust test generates them.

Usage: python3 generate.py    (reads config.json beside it, writes expected.json)
"""

import json
import math
from pathlib import Path

HERE = Path(__file__).parent
CONFIG = json.loads((HERE / "config.json").read_text())["text_config"]
DECODER = "model.language_model"
HIDDEN = CONFIG["hidden_size"]
STREAMS = CONFIG["hc_count"]
EPSILON = CONFIG["rms_norm_eps"]
MASK = (1 << 64) - 1
GAMMA = 0x9E3779B97F4A7C15
# Logits recorded for each token; an error in the last hidden state shows in all of them.
RECORDED_LOGITS = 8
# Scores that decide a choice must differ by at least this much.
CLOSEST_SCORES = 1e-5

TOKENS = [7, 40, 3, 96, 0, 12, 5, 40, 3, 3, 71, 8, 8, 55, 20, 33, 7, 40, 61, 2, 90, 14, 3, 77]


def position(token):
    """Nine text tokens, a two by three grid of image positions, then text again."""
    if token < 9:
        return [token] * 3
    if token < 15:
        return [9, 9 + (token - 9) // 3, 9 + (token - 9) % 3]
    return [token - 3] * 3


def splitmix64(state):
    value = (state + GAMMA) & MASK
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK
    return value ^ (value >> 31)


def tensor(name, *shape):
    """Multiples of 1/256 in [-1/4, 1/4), as nested lists."""
    seed = 0xCBF29CE484222325
    for byte in name.encode():
        seed = ((seed ^ byte) * 0x100000001B3) & MASK
    values = [
        ((splitmix64((seed + GAMMA * i) & MASK) >> 57) - 64) / 256 for i in range(math.prod(shape))
    ]
    for size in reversed(shape[1:]):
        values = split(values, size)
    return values


def split(values, size):
    return [values[i : i + size] for i in range(0, len(values), size)]


def dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b))


def apply(matrix, vector):
    return [dot(row, vector) for row in matrix]


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def silu(x):
    return x * sigmoid(x)


def softmax(values):
    exponentials = [math.exp(value) for value in values]
    total = math.fsum(exponentials)
    return [value / total for value in exponentials]


def rms_norm(values, weight):
    scale = 1 / math.sqrt(dot(values, values) / len(values) + EPSILON)
    return [value * scale * (1 + extra) for value, extra in zip(values, weight)]


def stream_norm(values, weight):
    """Normalise each residual stream on its own."""
    parts = zip(split(values, HIDDEN), split(weight, HIDDEN))
    return [value for part, extra in parts for value in rms_norm(part, extra)]


def top(scores, count):
    """Indices of the largest scores. Refuses scores that rounding could put in another order."""
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    for kept, after in zip(order[:count], order[1:]):
        if scores[kept] - scores[after] < CLOSEST_SCORES:
            raise ValueError(f"scores {scores[kept]} and {scores[after]} are too close to record")
    return order[:count]


def causal_convolution(inputs, weight, dilation):
    """One filter for each channel, followed by SiLU. Inputs before the first are zero."""
    taps = len(weight[0][0])
    outputs = []
    for t in range(len(inputs)):
        sources = [(tap, t - (taps - 1 - tap) * dilation) for tap in range(taps)]
        sources = [(tap, source) for tap, source in sources if source >= 0]
        outputs.append(
            [
                silu(math.fsum(kernel[tap] * inputs[source][channel] for tap, source in sources))
                for channel, (kernel,) in enumerate(weight)
            ]
        )
    return outputs


def mix(prefix, sequence, inject):
    """The mixed input of a block and, if asked for, the scale of its output in each stream."""
    width, rank = STREAMS * HIDDEN, CONFIG["hc_lowrank"]
    norm = tensor(f"{prefix}.hc_norm.weight", width)
    down = tensor(f"{prefix}.input_mix_weight_down.weight", rank, width)
    up = tensor(f"{prefix}.input_mix_weight_up.weight", width, rank)
    injection = tensor(f"{prefix}.block_inject_weight.weight", STREAMS, width) if inject else []
    mixed, scales = [], []
    for streams in sequence:
        streams = stream_norm(streams, norm)
        narrow = [silu(value / STREAMS) for value in apply(down, streams)]
        gated = [sigmoid(gate) * value for gate, value in zip(apply(up, narrow), streams)]
        mixed.append([math.fsum(gated[i::HIDDEN]) / STREAMS for i in range(HIDDEN)])
        scales.append([2 * sigmoid(value / STREAMS) for value in apply(injection, streams)])
    return mixed, scales


def residual_block(prefix, sequence, block):
    mixed, scales = mix(prefix, sequence, inject=True)
    results = []
    for streams, scale, output in zip(sequence, scales, block(mixed)):
        added = [s * value for s in scale for value in output]
        results.append([a + b for a, b in zip(streams, added)])
    return results


def linear_attention(prefix, sequence):
    key_heads, value_heads = CONFIG["linear_num_key_heads"], CONFIG["linear_num_value_heads"]
    key_dim, value_dim = CONFIG["linear_key_head_dim"], CONFIG["linear_value_head_dim"]
    keys, values = key_heads * key_dim, value_heads * value_dim
    project = tensor(f"{prefix}.in_proj_qkv.weight", 2 * keys + values, HIDDEN)
    filters = tensor(
        f"{prefix}.conv1d.weight", 2 * keys + values, 1, CONFIG["linear_conv_kernel_dim"]
    )
    gate = tensor(f"{prefix}.in_proj_z.weight", values, HIDDEN)
    rate = tensor(f"{prefix}.in_proj_b.weight", value_heads, HIDDEN)
    decay = tensor(f"{prefix}.in_proj_a.weight", value_heads, HIDDEN)
    decay_log = tensor(f"{prefix}.A_log", value_heads)
    decay_bias = tensor(f"{prefix}.dt_bias", value_heads)
    # Unlike the other norms, this one stores the whole scale.
    norm = tensor(f"{prefix}.norm.weight", value_dim)
    output = tensor(f"{prefix}.out_proj.weight", HIDDEN, values)

    def unit(vector):
        length = math.sqrt(dot(vector, vector) + 1e-6)
        return [value / length for value in vector]

    mixed = causal_convolution([apply(project, x) for x in sequence], filters, 1)
    states = [[[0.0] * value_dim for _ in range(key_dim)] for _ in range(value_heads)]
    results = []
    for x, qkv in zip(sequence, mixed):
        query = split(qkv[:keys], key_dim)
        key = split(qkv[keys : 2 * keys], key_dim)
        value = split(qkv[2 * keys :], value_dim)
        gates, rates, decays = split(apply(gate, x), value_dim), apply(rate, x), apply(decay, x)
        attended = []
        for head in range(value_heads):
            source = head * key_heads // value_heads
            q = [v / math.sqrt(key_dim) for v in unit(query[source])]
            k = unit(key[source])
            softplus = math.log1p(math.exp(decays[head] + decay_bias[head]))
            keep = math.exp(-math.exp(decay_log[head]) * softplus)
            state = [[v * keep for v in row] for row in states[head]]
            recalled = [dot(column, k) for column in zip(*state)]
            step = sigmoid(rates[head])
            delta = [step * (new - old) for new, old in zip(value[head], recalled)]
            state = [[v + k[i] * d for v, d in zip(row, delta)] for i, row in enumerate(state)]
            states[head] = state
            read = [dot(column, q) for column in zip(*state)]
            scale = 1 / math.sqrt(dot(read, read) / value_dim + EPSILON)
            attended += [
                v * scale * weight * sigmoid(z) for v, weight, z in zip(read, norm, gates[head])
            ]
        results.append(apply(output, attended))
    return results


def rotate(head, at):
    rope = CONFIG["rope_parameters"]
    rotary = int(CONFIG["head_dim"] * rope["partial_rotary_factor"])
    half = rotary // 2
    axes = [0] * half
    for axis in (1, 2):
        for i in range(axis, min(half, 3 * rope["mrope_section"][axis]), 3):
            axes[i] = axis
    rotated = list(head)
    for i, axis in enumerate(axes):
        angle = at[axis] / rope["rope_theta"] ** (2 * i / rotary)
        a, b = head[i], head[i + half]
        rotated[i] = a * math.cos(angle) - b * math.sin(angle)
        rotated[i + half] = b * math.cos(angle) + a * math.sin(angle)
    return rotated


def sparse_attention(prefix, sequence, positions, chosen):
    heads, kv_heads, dim = (
        CONFIG[name] for name in ("num_attention_heads", "num_key_value_heads", "head_dim")
    )
    index_heads, index_dim, size = (
        CONFIG[name] for name in ("indexer_n_heads", "indexer_head_dim", "indexer_compress_ratio")
    )

    def weight(name, *shape):
        return tensor(f"{prefix}.{name}.weight", *shape)

    query_gate = weight("q_proj", 2 * heads * dim, HIDDEN)
    key, value = (weight(name, kv_heads * dim, HIDDEN) for name in ("k_proj", "v_proj"))
    output = weight("o_proj", HIDDEN, heads * dim)
    query_norm, key_norm = weight("q_norm", dim), weight("k_norm", dim)
    index = weight("indexer.index_qk_proj", (index_heads + 1) * index_dim, HIDDEN)
    index_query_norm = weight("indexer.q_layernorm", index_dim)
    index_key_norm = weight("indexer.k_layernorm", index_dim)

    keys = [
        [rotate(rms_norm(head, key_norm), at) for head in split(apply(key, x), dim)]
        for x, at in zip(sequence, positions)
    ]
    values = [split(apply(value, x), dim) for x in sequence]
    index_heads_of = [split(apply(index, x), index_dim) for x in sequence]
    group_keys = []
    for start in range(0, len(sequence) - size + 1, size):
        members = [index_heads_of[start + i][index_heads] for i in range(size)]
        mean = [math.fsum(column) / size for column in zip(*members)]
        group_keys.append(rotate(rms_norm(mean, index_key_norm), positions[start]))

    results = []
    for t, x in enumerate(sequence):
        whole = (t + 1) // size
        queries = [
            rotate(rms_norm(head, index_query_norm), positions[t])
            for head in index_heads_of[t][:index_heads]
        ]
        scores = [
            math.fsum(max(0.0, dot(q, k)) for q in queries) / math.sqrt(index_dim)
            for k in group_keys[:whole]
        ]
        groups = sorted(top(scores, CONFIG["indexer_budget"] // size))
        chosen.append(groups)
        visible = [group * size + i for group in groups for i in range(size)]
        visible += range(whole * size, t + 1)
        attended = []
        for head, both in enumerate(split(apply(query_gate, x), 2 * dim)):
            q = rotate(rms_norm(both[:dim], query_norm), positions[t])
            source = head * kv_heads // heads
            weights = softmax([dot(q, keys[s][source]) / math.sqrt(dim) for s in visible])
            read = [dot(weights, column) for column in zip(*(values[s][source] for s in visible))]
            attended += [v * sigmoid(gate) for v, gate in zip(read, both[dim:])]
        results.append(apply(output, attended))
    return results


def mixture_of_experts(prefix, sequence, chosen):
    count, width = CONFIG["num_experts"], CONFIG["moe_intermediate_size"]
    shared_width = CONFIG["shared_expert_intermediate_size"]
    router = tensor(f"{prefix}.gate.weight", count, HIDDEN)
    gate_up = tensor(f"{prefix}.experts.gate_up_proj", count, 2 * width, HIDDEN)
    down = tensor(f"{prefix}.experts.down_proj", count, HIDDEN, width)
    shared = [
        tensor(f"{prefix}.shared_expert.{name}_proj.weight", *shape)
        for name, shape in (
            ("gate", (shared_width, HIDDEN)),
            ("up", (shared_width, HIDDEN)),
            ("down", (HIDDEN, shared_width)),
        )
    ]
    shared_gate = tensor(f"{prefix}.shared_expert_gate.weight", 1, HIDDEN)

    def feed_forward(gate, up, down, x):
        return apply(down, [silu(g) * u for g, u in zip(apply(gate, x), apply(up, x))])

    results = []
    for x in sequence:
        probabilities = softmax(apply(router, x))
        experts = top(probabilities, CONFIG["num_experts_per_tok"])
        chosen.append(experts)
        total = math.fsum(probabilities[expert] for expert in experts)
        parts = [(sigmoid(apply(shared_gate, x)[0]), feed_forward(*shared, x))]
        for expert in experts:
            gate, up = split(gate_up[expert], width)
            parts.append(
                (probabilities[expert] / total, feed_forward(gate, up, down[expert], x))
            )
        results.append(
            [math.fsum(scale * part[i] for scale, part in parts) for i in range(HIDDEN)]
        )
    return results


def is_prime(value):
    return value > 1 and all(value % divisor for divisor in range(2, math.isqrt(value) + 1))


def ngram_rows(tokens):
    """The table rows each token reads. A separator hides the tokens before it from later ones."""
    longest, per_length = CONFIG["ngram_size"], CONFIG["heads_per_ngram"]
    separator = CONFIG["eos_token_id"][0]
    half = ((1 << 63) - 1) // CONFIG["vocab_size"] // 2
    seed = CONFIG.get("seed", 1234)
    multipliers = [
        2 * (splitmix64((seed + GAMMA * (i + 1)) & MASK) % half) + 1 for i in range(longest)
    ]
    sizes, candidate = [], CONFIG["ngram_vocab_size_base"]
    while len(sizes) < (longest - 1) * per_length:
        if is_prime(candidate):
            sizes.append(candidate)
        candidate += 1
    history = [separator] * longest + tokens
    rows = []
    for now in range(longest, len(history)):
        last_separator = max(i for i in range(now) if history[i] == separator)
        seen = [history[now]] + [
            history[now - age] if now - age > last_separator else separator
            for age in range(1, longest)
        ]
        rows.append([])
        for length in range(2, longest + 1):
            mixed = 0
            for token, multiplier in zip(seen[:length], multipliers):
                mixed ^= token * multiplier
            for head in range((length - 2) * per_length, (length - 1) * per_length):
                rows[-1].append(mixed % sizes[head] + sum(sizes[:head]))
    multiple = CONFIG["make_ngram_vocab_size_divisible_by"]
    return rows, math.ceil(sum(sizes) / multiple) * multiple


def ngram_layer(prefix, sequence, tokens):
    width, embed, shards = STREAMS * HIDDEN, CONFIG["ple_embed_dim"], CONFIG["split_ngram_parts"]
    rows, table_rows = ngram_rows(tokens)
    table = []
    for shard in range(shards):
        name = f"{prefix}.ple_embedding.ngram_embedding.shard_{shard}.weight"
        table += tensor(name, table_rows // shards, embed // len(rows[0]))
    key = tensor(f"{prefix}.key_proj.weight", width, embed)
    value = tensor(f"{prefix}.value_proj.weight", HIDDEN, embed)
    key_norm, query_norm, conv_norm = (
        tensor(f"{prefix}.norm_{name}.weight", width) for name in ("key", "query", "conv")
    )
    filters = tensor(f"{prefix}.conv1d.weight", width, 1, CONFIG["ple_conv_kernel_size"])
    gated = []
    for streams, read in zip(sequence, rows):
        embedding = [v for row in read for v in table[row]]
        keys = split(stream_norm(apply(key, embedding), key_norm), HIDDEN)
        queries = split(stream_norm(streams, query_norm), HIDDEN)
        values = apply(value, embedding)
        gated.append([])
        for k, q in zip(keys, queries):
            score = dot(k, q) / math.sqrt(HIDDEN)
            root = math.copysign(math.sqrt(max(abs(score), 1e-6)), score) if score else 0.0
            gated[-1] += [sigmoid(root) * v for v in values]
    normalized = [stream_norm(values, conv_norm) for values in gated]
    filtered = causal_convolution(normalized, filters, CONFIG["ngram_size"])
    return [[sum(parts) for parts in zip(*rows)] for rows in zip(sequence, gated, filtered)]


def main():
    vocabulary = CONFIG["vocab_size"]
    positions = [position(token) for token in range(len(TOKENS))]
    embedding = tensor(f"{DECODER}.embed_tokens.weight", vocabulary, HIDDEN)
    sequence = [embedding[token] * STREAMS for token in TOKENS]
    groups, experts = [], []
    for index, kind in enumerate(CONFIG["layer_types"]):
        prefix = f"{DECODER}.layers.{index}"
        if index + 1 in CONFIG["ple_layer_ids"]:
            sequence = ngram_layer(f"{prefix}.ple", sequence, TOKENS)
        if kind == "linear_attention":
            attention = lambda x: linear_attention(f"{prefix}.linear_attn", x)
        else:
            attention = lambda x: sparse_attention(f"{prefix}.self_attn", x, positions, groups)
        sequence = residual_block(f"{prefix}.attn_hyper_connection", sequence, attention)
        experts.append([])
        sequence = residual_block(
            f"{prefix}.mlp_hyper_connection",
            sequence,
            lambda x: mixture_of_experts(f"{prefix}.mlp", x, experts[-1]),
        )
    mixed, _ = mix(f"{DECODER}.hyper_connection_mixer", sequence, inject=False)
    head = tensor("lm_head.weight", vocabulary, HIDDEN)
    logits = [apply(head, x) for x in mixed]
    expected = {
        "tokens": TOKENS,
        "positions": positions,
        "groups": groups,
        "experts": experts,
        "next": [top(scores, 1)[0] for scores in logits],
        "logits": [[round(value, 7) for value in scores[:RECORDED_LOGITS]] for scores in logits],
    }
    lines = ",\n".join(f'  "{name}": {json.dumps(value)}' for name, value in expected.items())
    (HERE / "expected.json").write_text(f"{{\n{lines}\n}}\n")


if __name__ == "__main__":
    main()
