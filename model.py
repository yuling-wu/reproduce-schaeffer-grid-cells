"""Portable PyTorch implementation of the 128-unit reproduction."""
from pathlib import Path
import argparse
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class SpatialRNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 128), nn.ReLU(),
                                 nn.Linear(128, 128), nn.ReLU(),
                                 nn.Linear(128, 128 * 128))
        self.init = nn.Parameter(torch.rand(128))

    def forward(self, velocity, order=None):
        # During training all columns share a set of steps in different orders.
        batch = velocity.size(1) if order is None else order.size(1)
        h = F.normalize(self.init.relu(), dim=0).expand(batch, -1)
        states = []
        if order is None:
            matrices = (self.net(v).view(batch, 128, 128) for v in velocity)
        else:
            matrices = self.net(velocity).view(-1, 128, 128)[order].unbind()
        for w in matrices:
            h = F.normalize(torch.bmm(w, h.unsqueeze(-1)).squeeze(-1).relu(), dim=1, eps=1e-8)
            states.append(h)
        return torch.stack(states)


def objective(states, positions):
    z = F.normalize(states.flatten(0, 1), dim=1, eps=1e-8)
    xy = positions.flatten(0, 1)
    dist = (2 - 2 * (z @ z.T)).clamp_min(0)
    near = torch.cdist(xy, xy) <= .05
    far = ~near
    near.fill_diagonal_(False)
    separation = (torch.exp(-dist / .32) * far).sum() / far.sum().clamp_min(1)
    invariance = (dist * near).sum() / near.sum().clamp_min(1)
    capacity = 1 - z.mean(0).square().sum()
    return separation + .1 * invariance + .5 * capacity


def train(steps, output, device):
    if output.exists():
        raise FileExistsError(output)
    torch.manual_seed(2)
    model = SpatialRNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, factor=.5, patience=10, min_lr=2e-7)
    window = []
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        total = 0.
        for _ in range(2):
            v = torch.rand(60, 2, device=device) * .30 - .15
            order = torch.rand(60, 130, device=device).argsort(dim=0)
            loss = objective(model(v, order), v[order].cumsum(0)) / 2
            loss.backward()
            total += loss.detach().item()
        nn.utils.clip_grad_norm_(model.parameters(), .1, error_if_nonfinite=True)
        opt.step()
        window.append(total)
        if step % 1000 == 0:
            schedule.step(np.mean(window))
            print(step, np.mean(window), flush=True)
            window.clear()
    np.savez(output, **{k: v.cpu().numpy() for k, v in model.state_dict().items()})


@torch.inference_mode()
def evaluate(weights, output, device, smoke):
    if output.exists():
        raise FileExistsError(output)
    model = SpatialRNN()
    with np.load(weights, allow_pickle=False) as data:
        model.load_state_dict({k: torch.from_numpy(v) for k, v in data.items()})
    model.to(device).eval()
    results = {}
    for name, seed, batches in [('iid', 20261021, 240), ('hold', 20261221, 120)]:
        torch.manual_seed(seed)
        sums = torch.zeros(2, 2500, 128)
        counts = torch.zeros(2, 2500)
        loops = 2 if smoke else batches
        for i in range(loops):
            v = torch.rand(60, 256, 2) * .30 - .15
            x, y = ((v.cumsum(0)[5:].reshape(-1, 2) + 1.1) / 2.2 * 50).floor().long().T
            states = model(v.to(device))[5:].cpu().reshape(-1, 128)
            keep = (x >= 0) & (y >= 0) & (x < 50) & (y < 50)
            index = (50 * y + x)[keep]
            part = i // (loops // 2)
            sums[part].index_add_(0, index, states[keep])
            counts[part].index_add_(0, index, torch.ones_like(index, dtype=torch.float))
        n = counts.sum(0)
        results[name] = (sums.sum(0) / n.clamp_min(1)[:, None]).T.reshape(128, 50, 50).numpy()
        results[name + '_counts'] = n.reshape(50, 50).numpy()
    np.savez_compressed(output, **results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['train', 'evaluate', 'smoke'])
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--steps', type=int, default=2_000_000)
    parser.add_argument('--weights', type=Path, default=Path('data/weights.npz'))
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.suffix != '.npz' or args.steps < 1:
        parser.error('Use a new .npz output and a positive step count')
    torch.set_num_threads(5)
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.mode == 'train':
        train(args.steps, args.output, args.device)
    else:
        evaluate(args.weights, args.output, args.device, args.mode == 'smoke')
