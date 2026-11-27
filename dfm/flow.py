"""Meta's linear mask-to-data path with the proposal's masked-only CE loss."""
import torch
import torch.nn.functional as F

# Meta Flow Matching path and scheduler. See the code sources in dfm/README.md.
from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import PolynomialConvexScheduler


def linear_path():
    return MixtureDiscreteProbPath(PolynomialConvexScheduler(n=1.0))


def corrupt(clean, mask_id, t=None):
    if t is None:
        t = torch.rand(clean.shape[0], device=clean.device)
    corrupted = linear_path().sample(
        x_0=torch.full_like(clean, mask_id), x_1=clean, t=t).x_t
    return corrupted, t, corrupted.eq(mask_id)


def masked_cross_entropy(logits, clean, mask):
    """Return summed loss and target count; empty masks have a finite zero loss."""
    count = int(mask.sum().item())
    if not count:
        return logits.sum() * 0, 0
    return F.cross_entropy(logits[mask].float(), clean[mask], reduction='sum'), count
