"""Two-layer GCN with local ego residuals, deficit-conditioned EBM and gap aggregation."""

import copy
import math

import torch
import torch.nn.functional as F

from .ebm_generator import ConditionalEBM, train_ebm
from .evigen_fgl import _fairness_loss_v2
from .models import EvidentialGNN, _kl_dirichlet


def prepare(c, ego):
    n = c.num_nodes
    i = torch.arange(n)
    src, dst = torch.cat([c.edge_index, torch.stack([i, i])], 1)
    d = torch.bincount(dst, minlength=n).float().rsqrt()
    val = (1 - ego) * d[src] * d[dst] + ego * (src == dst).float()
    a = torch.sparse_coo_tensor(torch.stack((dst, src)), val, (n, n)).coalesce()
    x = 5 * F.normalize(c.x.float(), dim=1)
    # Multiplication by W before propagation keeps sparse bag-of-words features compact.
    c.features = x.to_sparse().coalesce() if x.count_nonzero() < 0.05 * x.numel() else x
    c.adj = a


class E2GCN(EvidentialGNN):
    def forward(self, c):
        l1, l2 = self.encoder.conv1, self.encoder.conv2
        h = F.relu(
            torch.sparse.mm(c.adj, torch.mm(c.features, l1.lin.weight.T)) + l1.bias
        )
        h = F.dropout(h, p=self.encoder.dropout, training=self.training)
        logits = torch.sparse.mm(c.adj, l2.lin(h)) + l2.bias
        return logits, h

    def head(self, h):
        l2 = self.encoder.conv2
        return l2.lin(h) + l2.bias


def synthesize(model, ebm, opt, client, nc, cap=24, steps=6):
    """Draw one batched chain across classes. No fallback to non-deficit seeds."""
    model.eval()
    m = client.train_mask
    with torch.no_grad():
        _, h = model(client)
        h, y = h[m], client.y[m]
        deficit, w = client.is_deficit[m], client.weakness_score[m]
    keep = torch.randperm(len(h))[:256]
    train_ebm(
        ebm,
        h[keep],
        y[keep],
        deficit[keep],
        opt,
        num_epochs=3,
        langevin_steps=3,
        langevin_lr=0.005,
        langevin_noise=0.003,
    )
    cnt = torch.bincount(y, minlength=nc)
    seeds = []
    for k in torch.unique(y[deficit.bool()]):
        ix = torch.where((y == k) & deficit.bool())[0]
        budget = int(
            cap
            * (
                0.5
                + 0.3 * w[y == k].mean().item()
                + 0.2 * min(math.sqrt(cnt.max() / cnt[k]), 3.0)
            )
        )
        seeds.append(ix[torch.randint(len(ix), (max(1, budget),))])
    if not seeds:
        return None
    ix = torch.cat(seeds)
    target = y[ix]
    d = torch.ones_like(target)
    ebm.eval()
    z = h[ix] + 0.05 * torch.randn_like(h[ix])
    for _ in range(steps):
        z = z.detach().requires_grad_(True)
        energy = ebm(z, target, d).sum()
        guidance = F.cross_entropy(model.head(z), target, reduction="sum")
        (grad,) = torch.autograd.grad(0.005 * energy + 0.025 * guidance, z)
        z = z.detach() - grad + 0.003 * torch.randn_like(z)
    with torch.no_grad():
        alpha = 1 + F.softplus(model.head(z))
        strength = alpha.sum(1)
        label_p = alpha.gather(1, target[:, None]).flatten() / strength
        # Per-client evidence normalization avoids a fixed floor dominating all examples.
        scale = strength.std(unbiased=False).clamp_min(0.1)
        q = label_p * torch.sigmoid((strength - strength.median()) / scale)
        q *= (cnt.max() / cnt[target]).pow(0.25).clamp_max(3)
    return z.detach(), target, q


def real_loss(logits, y, w, nc, step):
    cnt = torch.bincount(y, minlength=nc).float()
    weight = (cnt.max() / cnt[y]).pow(0.25).clamp_max(3.0)
    evi = F.softplus(logits)
    alpha = evi + 1
    oh = F.one_hot(y, nc).float()
    s = alpha.sum(1)
    ce = F.cross_entropy(logits, y, reduction="none")
    wt = weight + 0.3 * (nc / s.detach() + w)
    dig = torch.digamma(s) - torch.digamma(alpha.gather(1, y[:, None]).flatten())
    kl = _kl_dirichlet(1 + (1 - oh) * evi, nc)
    real = (ce * wt).sum() / wt.sum() + 0.12 * (
        dig + 0.02 * min(1.0, step / 25) * kl
    ).mean()
    return real + 0.08 * _fairness_loss_v2(evi, y, w, nc)


@torch.no_grad()
def gap(z, c):
    # Correctness on this client's training rows; no validation or test information.
    m = c.train_mask
    correct = (z[m].argmax(1) == c.y[m]).float()
    flag = c.is_deficit[m].bool()
    if not flag.any() or flag.all():
        return 0.0
    return max(0.0, float(correct[~flag].mean() - correct[flag].mean()))


@torch.no_grad()
def aggregate(global_model, updates, weights, gaps):
    g = torch.tensor(gaps)
    weights = torch.tensor(weights, dtype=torch.float32) * (
        1.0 + 0.5 * g / (g.max() + 1e-6)
    )
    weights /= weights.sum()
    for key, param in global_model.named_parameters():
        param.copy_(sum(float(w) * u[key] for w, u in zip(weights, updates)))


def fit(clients, nc, nf, cfg, rounds=100, progress=None):
    if rounds < 2:
        raise ValueError("At least two communication rounds are required")
    for c in clients:
        prepare(c, cfg["ego"])
    model = E2GCN(nf, nc, cfg["hidden"], cfg["dropout"])
    ebms = [ConditionalEBM(cfg["hidden"], nc, 64, use_deficit=True) for c in clients]
    ebm_opts = [torch.optim.Adam(e.parameters(), lr=0.0005) for e in ebms]
    start = min(5, rounds // 3)
    ranked = []
    diagnostics = {"generated": 0, "gate_sum": 0.0, "ebm_epochs_per_active_round": 3}
    for step in range(rounds):
        updates, sizes, gaps = [], [], []
        lr = cfg["lr"] * (0.25 + 0.75 * (1 + math.cos(math.pi * step / rounds)) / 2)
        for c, e, eo in zip(clients, ebms, ebm_opts):
            local = copy.deepcopy(model)
            opt = torch.optim.Adam(local.parameters(), lr=lr, weight_decay=cfg["wd"])
            m = c.train_mask
            y = c.y[m]
            with torch.no_grad():
                local.eval()
                gaps.append(gap(local(c)[0], c))
            syn = synthesize(local, e, eo, c, nc) if step >= start else None
            if syn is not None:
                z, ty, q = syn
                diagnostics["generated"] += len(q)
                diagnostics["gate_sum"] += q.sum().item()
            local.train()
            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                scores, _ = local(c)
                loss = real_loss(scores[m], y, c.weakness_score[m], nc, step)
                if syn is not None:
                    ce = F.cross_entropy(local.head(z), ty, reduction="none")
                    loss = loss + cfg["syn"] * min(1.0, (step - start + 1) / 10) * (
                        q * ce
                    ).sum() / q.sum().clamp_min(1e-6)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(local.parameters(), 2.0)
                opt.step()
            updates.append(local.state_dict())
            sizes.append(c.num_nodes)
        aggregate(model, updates, sizes, gaps)
        if step < start:
            continue
        model.eval()
        with torch.no_grad():
            logits = [model(c)[0] for c in clients]
            yval = torch.cat([c.y[c.val_mask] for c in clients])
            val = torch.cat([z[c.val_mask] for z, c in zip(logits, clients)])
            score = float(
                (val.argmax(1) == yval).float().mean()
                - 0.02 * F.cross_entropy(val, yval)
            )
        if not math.isfinite(score):
            raise FloatingPointError("Non-finite validation score")
        ranked.append((score, step + 1, logits))
        ranked.sort(key=lambda r: -r[0])
        del ranked[10:]
        if progress and (step + 1) % 10 == 0:
            progress(step + 1, ranked[0][0])
    diagnostics["selected_rounds"] = [r[1] for r in ranked]
    diagnostics["validation_objective"] = ranked[0][0]
    if not diagnostics["generated"] or not diagnostics["gate_sum"] > 0:
        raise RuntimeError(
            "No positive evidence weights. Check training labels and deficit groups."
        )
    return [
        torch.stack([r[2][i] for r in ranked]).mean(0) for i in range(len(clients))
    ], diagnostics
