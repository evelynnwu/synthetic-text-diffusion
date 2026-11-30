"""Memory-bounded version of dfm.joint_sampling.

Two changes, both described in the DFM pool memory fix plan:

1. CompactPrefixDistribution stores the model's float32 probabilities as they arrive and only the
   restricted weights, instead of three float64 arrays. Weights and the cumulative sum are rebuilt
   in float64 when needed, so every draw and every mass matches PrefixDistribution exactly.
2. capped_completions stops adding prefixes to a round's cache once it holds cache_cap of them.
   Proposals keep starting from the frozen cache, so each valid completion is still accepted with
   probability proportional to its joint probability. Below the cap, draws are identical.
"""

import numpy as np
import torch


class CompactPrefixDistribution:
    def __init__(self, token_ids, probabilities):
        self.token_ids = token_ids
        # The model's probabilities are float32, so keeping them as float32 loses nothing.
        self.probabilities = probabilities if probabilities.dtype == np.float32 else probabilities.astype(np.float64)
        self.restricted = {}

    @property
    def weights(self):
        weights = self.probabilities.astype(np.float64)
        for index, weight in self.restricted.items():
            weights[index] = weight
        return weights

    def sample(self, rng, *, unconditional=False):
        cumulative = self.weights.cumsum()
        mass = cumulative[-1]
        draw = rng.random()
        if unconditional:
            if draw >= mass:
                return None
        else:
            if mass <= 0:
                raise ValueError("A masked word has no probability mass satisfying its boundary classes.")
            draw *= mass
        return int(self.token_ids[cumulative.searchsorted(draw, side="right")])

    def restrict(self, token, mass):
        index = int(self.token_ids.searchsorted(token))
        self.restricted[index] = np.float64(self.probabilities[index]) * mass
        return self.weights.sum()


def capped_completions(roots, lengths, evaluate, rng, batch_size, *, cache_cap, stats):
    """dfm.joint_sampling.conditioned_completions with at most cache_cap learned prefixes cached."""
    cache = {(lane,): root for lane, root in enumerate(roots)}
    learned_cached = 0
    completed = {}
    while len(completed) < len(roots):
        remaining = [lane for lane in range(len(roots)) if lane not in completed]
        copies = min(16, max(1, batch_size // len(remaining)))
        queue = []
        for lane in remaining:
            for copy in range(copies if lengths[lane] > 1 else 1):
                key = (lane,)
                while key in cache:
                    key += (cache[key].sample(rng),)
                queue.append((copy, key))

        learned = {}
        successes = {}
        while queue:
            unfinished = []
            for copy, key in queue:
                lane = key[0]
                if lane in successes and copy >= successes[lane][0]:
                    continue
                if len(key) == lengths[lane] + 1:
                    successes[lane] = (copy, key[1:])
                else:
                    unfinished.append((copy, key))
            prefixes = list(dict.fromkeys(key for _, key in unfinished if key not in learned))
            if prefixes:
                learned.update(zip(prefixes, evaluate(prefixes), strict=True))
            queue = []
            for copy, key in unfinished:
                if key[0] not in successes or copy < successes[key[0]][0]:
                    token = learned[key].sample(rng, unconditional=True)
                    if token is not None:
                        queue.append((copy, (*key, token)))

        completed.update({lane: tokens for lane, (_, tokens) in successes.items()})
        for key in sorted(learned, key=len):
            if key[0] in completed:
                continue
            # A frozen cache keeps every cached weight equal to its token's probability times the
            # mass below it, so proposals stay exact; only the frontier stops growing.
            if learned_cached >= cache_cap or key[:-1] not in cache:
                stats["capped"] = True
                continue
            distribution = learned[key]
            cache[key] = distribution
            learned_cached += 1
            mass = distribution.weights.sum()
            prefix = key
            while len(prefix) > 1:
                mass = cache[prefix[:-1]].restrict(prefix[-1], mass)
                prefix = prefix[:-1]
            if mass <= 0:
                raise ValueError("A masked word has no probability mass satisfying its boundary classes.")
        stats["peak_cached"] = max(stats.get("peak_cached", 0), learned_cached)
    return [completed[lane] for lane in range(len(roots))]


@torch.inference_mode()
def draw_joint_spans(model, tokens, mask, schedule, *, temperature, mask_id, pad_id, classes, generator,
                     batch_size, cache_cap, stats):
    """dfm.joint_sampling.draw_joint_spans with compact prefixes and a per-round cache cap."""
    device = tokens.device
    allowed = [(classes == lexical_class).nonzero(as_tuple=True)[0] for lexical_class in (0, 1)]
    allowed_cpu = [ids.cpu().numpy() for ids in allowed]
    order_seed = int(torch.randint(2**32, (), generator=generator, device=device))
    order_rng = np.random.default_rng(order_seed)
    rounds = [[] for _ in range(max(map(len, schedule), default=0))]
    for row, words in enumerate(schedule):
        # Permuting all positions keeps the relative order of shared words across mask budgets.
        priority = order_rng.permutation(tokens.shape[1])
        ordered = sorted(words, key=lambda span: priority[span[0]])
        for jobs, (start, size) in zip(rounds, ordered):
            jobs.append((row, start, size))
    seed = int(torch.randint(2**32, (), generator=generator, device=device))
    rng = np.random.default_rng(seed)
    result = tokens.masked_fill(mask, mask_id)
    remaining = mask.sum(dim=1)

    def distributions(context, counts, positions):
        update = positions >= 0
        time = (1 - counts[:, None] / tokens.shape[1]).float()
        logits = model(context, time, update).float()
        logits[:, [mask_id, pad_id]] = -torch.inf
        probabilities = (logits / temperature).softmax(dim=1)
        labels = positions[update].cpu().numpy()
        return zip(labels, probabilities.cpu().numpy(), strict=True)

    for round_spans in rounds:
        rows, starts, lengths = zip(*round_spans, strict=True)
        lane_at = torch.full_like(tokens, -1)
        lane_at[rows, starts] = torch.arange(len(rows), device=device)
        source_classes = classes[tokens[list(rows)]].cpu().numpy()
        roots = [None] * len(rows)
        for row_batch in torch.tensor(rows, device=device).split(batch_size):
            for lane, probabilities in distributions(result[row_batch], remaining[row_batch], lane_at[row_batch]):
                legal = allowed_cpu[source_classes[lane, starts[lane]]]
                roots[lane] = CompactPrefixDistribution(legal, probabilities[legal])

        def evaluate(prefixes):
            scored = [None] * len(prefixes)
            for start in range(0, len(prefixes), batch_size):
                batch = prefixes[start:start + batch_size]
                lanes = [key[0] for key in batch]
                offsets = [len(key) - 1 for key in batch]
                positions = [starts[lane] + offset for lane, offset in zip(lanes, offsets, strict=True)]
                context_rows = [rows[lane] for lane in lanes]
                context = result[context_rows]
                prefix_cols, prefix_rows, prefix_tokens = [], [], []
                for index, (key, position) in enumerate(zip(batch, positions, strict=True)):
                    prefix_cols.extend(range(starts[key[0]], position))
                    prefix_rows.extend([index] * (len(key) - 1))
                    prefix_tokens.extend(key[1:])
                context[prefix_rows, prefix_cols] = torch.tensor(prefix_tokens, device=device)
                scored_at = torch.full_like(context, -1)
                scored_at[range(len(batch)), positions] = torch.arange(len(batch), device=device)
                counts = remaining[context_rows] - torch.tensor(offsets, device=device)
                for index, probabilities in distributions(context, counts, scored_at):
                    legal = allowed_cpu[source_classes[lanes[index], positions[index]]]
                    scored[start + index] = CompactPrefixDistribution(legal, probabilities[legal])
            return scored

        round_stats = {}
        completions = capped_completions(
            roots, lengths, evaluate, rng, batch_size, cache_cap=cache_cap, stats=round_stats,
        )
        stats["capped_rounds"] = stats.get("capped_rounds", 0) + bool(round_stats.get("capped"))
        stats["peak_cached"] = max(stats.get("peak_cached", 0), round_stats.get("peak_cached", 0))
        commit_rows, commit_positions, commit_tokens = [], [], []
        for (row, start, size), chosen in zip(round_spans, completions, strict=True):
            commit_rows.extend([row] * size)
            commit_positions.extend(range(start, start + size))
            commit_tokens.extend(chosen)
        row_tensor = torch.tensor(commit_rows, device=device)
        result[row_tensor, commit_positions] = torch.tensor(commit_tokens, device=device)
        remaining.index_add_(0, row_tensor, torch.full_like(row_tensor, -1))
    return result
