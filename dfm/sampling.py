"""Context-preserving infills using Meta's discrete Euler solver."""
import torch

# Meta Flow Matching solver and wrapper API. See the code sources in dfm/README.md.
from flow_matching.solver import MixtureDiscreteEulerSolver
from flow_matching.utils import ModelWrapper

from .flow import linear_path


class InfillPosterior(ModelWrapper):
    def __init__(self, model, mask_id, temperature, forbidden_ids=()):
        super().__init__(model)
        self.mask_id, self.temperature = mask_id, temperature
        self.forbidden_ids = tuple({mask_id, *(i for i in forbidden_ids if i is not None)})

    def forward(self, x, t, **_extras):
        logits = self.model(x, t).float() / self.temperature
        logits[..., list(self.forbidden_ids)] = -torch.inf
        probabilities = logits.softmax(-1)
        # Under the absorbing-mask path, visible/revealed tokens are already final.
        visible = x.ne(self.mask_id)
        probabilities.masked_fill_(visible[..., None], 0)
        probabilities.scatter_(-1, x[..., None], torch.where(
            visible, torch.ones_like(x, dtype=probabilities.dtype),
            probabilities.gather(-1, x[..., None]).squeeze(-1))[..., None])
        return probabilities


@torch.no_grad()
def infill(model, clean, mask_id, mask_rate=0.3, steps=16, temperature=1.0,
           seed=42, edit_mask=None, return_intermediates=False, forbidden_ids=()):
    if not 0 < mask_rate < 1 or steps < 1 or temperature <= 0:
        raise ValueError('Need 0 < mask_rate < 1, positive steps and temperature')
    if clean.eq(mask_id).any():
        raise ValueError('Clean source cannot contain [MASK]')
    was_training = model.training
    model.eval()
    try:
        # Upstream solver uses the global RNG. Isolate it from caller/training state.
        devices = list(range(torch.cuda.device_count())) if clean.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(seed)
            if clean.is_cuda:
                torch.cuda.manual_seed_all(seed)
            if edit_mask is None:
                edit_mask = torch.rand(clean.shape, device=clean.device) < mask_rate
            if edit_mask.shape != clean.shape or edit_mask.dtype != torch.bool:
                raise ValueError('edit_mask must be boolean with the same shape as clean')
            edit_mask = edit_mask.to(clean.device)
            x = clean.masked_fill(edit_mask, mask_id)
            solver = MixtureDiscreteEulerSolver(
                model=InfillPosterior(model, mask_id, temperature, forbidden_ids),
                path=linear_path(), vocabulary_size=model.vocab_size)
            result = solver.sample(x_init=x, step_size=None,
                time_grid=torch.linspace(1 - mask_rate, 1, steps + 1, device=clean.device),
                return_intermediates=return_intermediates)
            final = result[-1] if return_intermediates else result
            if final.eq(mask_id).any() or not torch.equal(final[~edit_mask], clean[~edit_mask]):
                raise RuntimeError('Solver violated infill invariants')
            return result, edit_mask
    finally:
        model.train(was_training)
