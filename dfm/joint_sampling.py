"""Draw boundary-legal pieces in a fixed number of scoring passes."""

import numpy as np
import torch


class CUDAScoreBatches:
    """Lower the scoring batch permanently on a recoverable CUDA allocation failure."""

    def __init__(self, score, batch_size, device, stats=None):
        self.score = score
        self.device = device
        self.stats = stats
        self.capacity = batch_size if stats is None else stats.get("cuda_scoring_rows", batch_size)
        if not isinstance(self.capacity, int) or not 1 <= self.capacity <= batch_size:
            raise ValueError("CUDA scoring capacity must be between one and the requested batch size.")

    def __call__(self, *inputs):
        rows = len(inputs[0])
        outputs = []
        first = 0
        while first < rows:
            stop = min(first + self.capacity, rows)
            chunk = inputs if first == 0 and stop == rows else tuple(value[first:stop] for value in inputs)
            try:
                outputs.append(self.score(*chunk))
            except torch.OutOfMemoryError:
                if stop - first == 1:
                    raise
                self.capacity = (stop - first) // 2
                if self.stats is not None:
                    self.stats["cuda_scoring_rows"] = self.capacity
            else:
                first = stop
                continue
            # A failed forward may leave the asynchronous input upload in flight.
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
        return outputs[0] if len(outputs) == 1 else np.concatenate(outputs)


def span_samples(model, device, *, temperature, mask_id, pad_id, batch_size, token_classes, stats=None):
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Sampling temperature must be finite and positive.")
    score_positions = getattr(model, "score_positions", None)
    classes = token_classes.cpu().numpy().copy()
    classes[[mask_id, pad_id]] = -1
    allowed = [np.flatnonzero(classes == lexical_class) for lexical_class in (0, 1)]
    scratch = np.empty(max(map(len, allowed)), dtype=np.float64)
    staging = None

    def score(context, counts, positions, boundary, uniforms):
        nonlocal staging
        if device.type == "cuda":
            rows, width = context.shape
            end_context = rows * width
            end_counts = end_context + rows
            end = end_counts + rows
            if staging is None or staging.numel() < end:
                staging = torch.empty(end, dtype=torch.long, pin_memory=True)
            host = staging.numpy()
            host[:end_context] = context.reshape(-1)
            host[end_context:end_counts] = counts
            host[end_counts:end] = positions
            packed = staging[:end].to(device, non_blocking=True)
            token_dtype = torch.long if context.dtype == np.int64 else torch.from_numpy(context).dtype
            context = packed[:end_context].view(rows, width).to(token_dtype)
            counts = packed[end_context:end_counts]
            positions = packed[end_counts:]
        else:
            context = torch.from_numpy(context).to(device)
            counts = torch.from_numpy(counts).to(device)
            positions = torch.as_tensor(positions, device=device)

        time = (1 - counts[:, None] / context.shape[1]).float()
        if score_positions is None:
            update = torch.zeros_like(context, dtype=torch.bool).scatter_(1, positions[:, None], True)
            logits = model(context, time, update)
        else:
            logits = score_positions(context, time, positions)
        logits = logits.cpu()
        if logits.dtype == torch.bfloat16:
            logits = logits.float()
        chosen = np.empty(len(context), dtype=np.int64)
        for row, (weights, lexical_class, uniform) in enumerate(zip(logits.numpy(), boundary, uniforms, strict=True)):
            legal = allowed[lexical_class]
            cumulative = scratch[:len(legal)]
            cumulative[:] = weights[legal]
            maximum = cumulative.max(initial=-np.inf)
            if not np.isfinite(maximum):
                raise ValueError("A masked piece has no finite probability mass in its boundary class.")
            # Subtract the legal maximum so even a very unlikely boundary class retains mass.
            cumulative -= maximum
            if temperature != 1:
                cumulative /= temperature
            np.exp(cumulative, out=cumulative)
            cumulative.cumsum(out=cumulative)
            mass = cumulative[-1]
            threshold = min(uniform * mass, np.nextafter(mass, 0))
            chosen[row] = legal[cumulative.searchsorted(threshold, side="right")]
        return chosen

    if device.type == "cuda":
        return CUDAScoreBatches(score, batch_size, device, stats)
    return score


@torch.inference_mode()
def draw_joint_spans(model, tokens, mask, schedule, *, temperature, mask_id, pad_id, classes, generator,
                     batch_size, device=None, scorer=None, stats=None):
    """Condition each piece on its boundary class and all previously revealed pieces."""
    device = tokens.device if device is None else torch.device(device)
    if scorer is None:
        scorer = span_samples(model, device, temperature=temperature, mask_id=mask_id, pad_id=pad_id,
                              batch_size=batch_size, token_classes=classes, stats=stats)
    class_ids = classes.cpu().numpy()
    source = tokens.cpu().numpy()
    masked = mask.cpu().numpy()
    source_classes = class_ids[source]
    width = tokens.shape[1]
    if batch_size < 1 or len(schedule) != len(tokens):
        raise ValueError("Generation requires a positive batch size and one schedule per block.")
    if not np.isin(source_classes[masked], (0, 1)).all():
        raise ValueError("Generation requires a legal boundary class for every masked piece.")

    order_seed, seed = torch.stack([
        torch.randint(2**32, (), generator=generator, device=device) for _ in range(2)
    ]).tolist()
    order_rng = np.random.default_rng(order_seed)
    rng = np.random.default_rng(seed)
    row_orders = []
    for row, words in enumerate(schedule):
        if (len(words) > width or sum(size for _, size in words) > width
                or any(not (0 <= start < start + size <= width) for start, size in words)):
            raise ValueError("Generation requires word spans within the block.")
        # Permute all positions to keep the relative order of shared words across mask budgets.
        priority = order_rng.permutation(width)
        ordered = sorted(words, key=lambda span: priority[span[0]])
        positions = [position for start, size in ordered for position in range(start, start + size)]
        if len(set(positions)) != len(positions) or len(positions) != masked[row].sum() or not masked[row, positions].all():
            raise ValueError("The schedule must cover each masked position once.")
        row_orders.append(positions)

    result = source.copy()
    result[masked] = mask_id
    remaining = masked.sum(axis=1)
    def sample(context, counts, positions, boundary):
        rows = len(context)
        if stats is not None:
            stats["scoring_calls"] = stats.get("scoring_calls", 0) + 1
            stats["scored_rows"] = stats.get("scored_rows", 0) + rows
        return scorer(context, counts, positions, boundary, rng.random(rows))

    active = [(row, iter(positions)) for row, positions in enumerate(row_orders)]
    while active:
        jobs = [(row, pos, order) for row, order in active if (pos := next(order, None)) is not None]
        active = [(row, order) for row, _, order in jobs]
        for start in range(0, len(jobs), batch_size):
            rows, positions, _ = zip(*jobs[start:start + batch_size], strict=True)
            rows = list(rows)
            boundary = source_classes[rows, positions]
            result[rows, positions] = sample(result[rows], remaining[rows], positions, boundary)
            remaining[rows] -= 1
    return torch.from_numpy(result).to(tokens.device)
