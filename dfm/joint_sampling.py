"""Sample the boundary-conditioned joint of a whole word with cached rejection."""

import numpy as np
import torch


class PrefixDistribution:
    def __init__(self, token_ids, probabilities):
        self.token_ids = token_ids
        self.probabilities = probabilities.astype(np.float64)
        self.weights = self.probabilities.copy()
        self.cumulative = None

    def sample(self, rng, *, unconditional=False):
        if self.cumulative is None:
            self.cumulative = self.weights.cumsum()
        mass = self.cumulative[-1]
        draw = rng.random()
        if unconditional:
            if draw >= mass:
                return None
        else:
            if mass <= 0:
                raise ValueError("A masked word has no probability mass satisfying its boundary classes.")
            draw *= mass
        return int(self.token_ids[self.cumulative.searchsorted(draw, side="right")])

    def restrict(self, token, mass):
        index = self.token_ids.searchsorted(token)
        self.weights[index] = self.probabilities[index] * mass
        self.cumulative = None
        return self.weights.sum()


def conditioned_completions(roots, lengths, evaluate, rng, batch_size):
    """Reject invalid suffixes, caching and removing their mass from future proposals."""
    cache = {(lane,): root for lane, root in enumerate(roots)}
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

        # Each proposal starts from the same cached frontier. At every newly encountered
        # prefix it either draws a valid next token or rejects, using the original mass.
        # Thus each valid completion has its original joint weight divided by the same
        # frontier mass. Removing newly discovered invalid mass keeps that invariant.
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
            distribution = learned[key]
            cache[key] = distribution
            mass = distribution.weights.sum()
            prefix = key
            while len(prefix) > 1:
                mass = cache[prefix[:-1]].restrict(prefix[-1], mass)
                prefix = prefix[:-1]
            if mass <= 0:
                raise ValueError("A masked word has no probability mass satisfying its boundary classes.")
    return [completed[lane] for lane in range(len(roots))]


@torch.inference_mode()
def draw_joint_spans(model, tokens, mask, schedule, *, temperature, mask_id, pad_id, classes, generator,
                     batch_size):
    """Draw from the conditioned word joint, committing one word at a time per block."""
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
                roots[lane] = PrefixDistribution(legal, probabilities[legal])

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
                    scored[start + index] = PrefixDistribution(legal, probabilities[legal])
            return scored

        completions = conditioned_completions(roots, lengths, evaluate, rng, batch_size)
        commit_rows, commit_positions, commit_tokens = [], [], []
        for (row, start, size), chosen in zip(round_spans, completions, strict=True):
            commit_rows.extend([row] * size)
            commit_positions.extend(range(start, start + size))
            commit_tokens.extend(chosen)
        row_tensor = torch.tensor(commit_rows, device=device)
        result[row_tensor, commit_positions] = torch.tensor(commit_tokens, device=device)
        remaining.index_add_(0, row_tensor, torch.full_like(row_tensor, -1))
    return result
