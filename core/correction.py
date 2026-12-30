"""Local evidence correction. All label-bearing anchors come from client training rows."""

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F


def extend(z, y, train, graph, strength=0.8):
    # Diffuse training errors, not labels of validation or test nodes.
    prob = z.softmax(1)
    anchor = torch.zeros_like(prob)
    anchor[train] = F.one_hot(y[train], z.size(1)).float() - prob[train]
    diff = anchor.clone()
    mass = train.float()[:, None]
    confidence = mass.clone()
    for _ in range(10):
        diff = strength * torch.sparse.mm(graph, diff)
        confidence = strength * torch.sparse.mm(graph, confidence)
        diff[train] = anchor[train]
        confidence[train] = mass[train]
    return diff / (0.1 + confidence).clamp_min(0.25)


def neighbor_vote(kernel, yhot, prior, power=2, k=12):
    """Sparse train-anchor similarities. Downweight distant or isolated matches."""
    kernel = kernel.tocsr()
    kernel.data = np.clip(kernel.data, 0.0, 1.0)
    if kernel.shape[1] > k:
        for i in range(kernel.shape[0]):
            first, last = kernel.indptr[i : i + 2]
            if last - first > k:
                vals = kernel.data[first:last]
                cutoff = np.partition(vals, -k)[-k]
                vals[vals < cutoff] = 0
        kernel.eliminate_zeros()
    kernel.data **= power
    votes = torch.from_numpy(kernel @ yhot.numpy())
    count = votes.sum(1, keepdim=True)
    return (votes + 0.25 * prior) / (count + 0.25), count / (count + 0.25)


def similarity_votes(x, m, hot, prior, power):
    x = sp.csr_matrix(x, dtype=np.float32)
    length = np.sqrt(x.multiply(x).sum(axis=1).A1).clip(min=1e-7)
    x = (sp.diags(1 / length) @ x).tocsr()
    k = x @ x[m.numpy()].T
    return neighbor_vote(k, hot, prior, power)


def local_views(c, z, nc):
    if not (c.y[c.test_mask] == -1).all():
        raise ValueError("Expected a client with masked test labels")
    m = c.train_mask
    hot = F.one_hot(c.y[m], nc).float()
    counts = hot.sum(0)
    # Shrink away from zero for rare classes and small labeled sets.
    prior = (counts + 1) / (counts.sum() + nc)
    src, dst = c.edge_index
    n = c.num_nodes
    deg = torch.bincount(dst, minlength=n).float().clamp_min(1.0)
    graph = torch.sparse_coo_tensor(
        torch.stack((dst, src)), 1 / deg[dst], (n, n)
    ).coalesce()
    a = sp.csr_matrix(
        (np.ones(len(src), dtype=np.float32), (dst.numpy(), src.numpy())), shape=(n, n)
    )
    # Structural twins can share neighbors even in a highly heterophilous graph.
    ps, cs = similarity_votes(a, m, hot, prior, 4)
    px, cx = similarity_votes(c.x.numpy(), m, hot, prior, 2)
    z = z.float()
    scale = z.std(1).median().clamp_min(0.15)
    u = nc / (F.softplus(z) + 1).sum(1, keepdim=True)
    z = (z - z.mean(1, keepdim=True)) / scale
    residual = extend(z, c.y, m, graph)
    sim = (ps.clamp_min(1e-4).log() - prior.log()) * cs
    attr = (px.clamp_min(1e-4).log() - prior.log()) * cx
    correction = (u + 0.4).clamp(0.55, 1.25)
    return z, sim * correction, attr * correction, residual * correction, prior


def adjust(views, coeff):
    z, structure, feature, err, prior = views
    a, b, c, rho = coeff
    z = z + a * structure + b * feature + c * err
    if rho:
        # Estimate a class intercept from training priors and unlabeled graph predictions.
        # The same transformation is applied to every row of the local graph.
        offset = torch.zeros_like(prior)
        for _ in range(15):
            p = ((z + offset) * 2).softmax(1).mean(0)
            offset += 0.5 * (prior.log() - p.clamp_min(1e-6).log())
        z = z + rho * offset
    return z


def exact_matches(client):
    """Mark nodes sharing a nonempty neighbor set with any training anchor."""
    src, dst = client.edge_index.numpy()
    n = client.num_nodes
    adj = sp.csr_matrix((np.ones(len(src)), (dst, src)), shape=(n, n))
    adj.sort_indices()

    def signature(i):
        return tuple(adj.indices[adj.indptr[i] : adj.indptr[i + 1]])

    anchors = {signature(i) for i in torch.where(client.train_mask)[0].tolist()}
    anchors.discard(())
    return torch.tensor([signature(i) in anchors for i in range(n)])


def correct(client, logits, nc, coeff, structure="full"):
    views = local_views(client, logits, nc)
    if structure == "ignore-exact":
        views[1][exact_matches(client)] = 0
    elif structure == "off":
        coeff = [0, *coeff[1:]]
    elif structure != "full":
        raise ValueError(f"Unknown structure mode: {structure}")
    return adjust(views, coeff)
