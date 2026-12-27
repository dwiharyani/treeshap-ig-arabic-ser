"""Integrated Gradients and Shapley values for tree ensembles and neural networks, with the same reference recordings.

Trees (symmetric CatBoost trees) are explained exactly:
  IG       every prediction jump on the straight path from reference to recording goes to the descriptor whose split is crossed;
  Shapley  all subsets of the descriptors of a tree are enumerated (absent descriptors take the reference value).
Networks: IG by the midpoint rule, Shapley values by antithetic permutations.
"""

import json, math, os, tempfile
import numpy as np, torch


class Trees:
    def __init__(s, model, dev, scale=None, center=False):
        f = tempfile.mktemp(suffix=".json")
        model.save_model(f, format="json")
        J = json.load(open(f))
        os.remove(f)
        flat = {z["feature_index"]: z["flat_feature_index"] for z in J["features_info"]["float_features"]}
        k = float(J.get("scale_and_bias", [1, [0]])[0])
        by = {}
        for t in J["oblivious_trees"]:
            sp = t["splits"]
            d = len(sp)
            if d:
                by.setdefault(d, []).append(
                    ([flat[z["float_feature_index"]] for z in sp], [z["border"] for z in sp], np.reshape(t["leaf_values"], (2**d, -1)) * k)
                )
        s.dev, s.g = dev, []
        for d, v in by.items():
            L = np.array([x[2] for x in v])
            if scale is not None:
                L = L * scale
            if center:
                L = L - L.mean(2, keepdims=True)
            F = np.array([x[0] for x in v])
            own = np.array([[list(r).index(x) for x in r] for r in F])  # splits on one descriptor act together
            w = np.zeros((d, 2**d))
            for p in range(d):
                for S in range(2**d):
                    n = bin(S).count("1")
                    w[p, S] = (
                        math.factorial(n - 1) * math.factorial(d - n) / math.factorial(d)
                        if S >> p & 1
                        else -math.factorial(n) * math.factorial(d - n - 1) / math.factorial(d)
                    )
            s.g.append(tuple(torch.as_tensor(a, device=dev) for a in (F, np.array([x[1] for x in v], np.float32), L, own, w)))

    def explain(s, X, R, y, chunk=2**22):
        """Mean over reference recordings R of IG and Shapley values of the true-class output. n x 88 each."""
        X, R = (torch.as_tensor(np.asarray(v, np.float32), device=s.dev) for v in (X, R))
        y = torch.as_tensor(y, device=s.dev)
        n = len(X)
        A = torch.zeros((n, X.shape[1]), dtype=torch.float64, device=s.dev)
        H = A.clone()
        for F, B, L, own, w in s.g:
            T, d = F.shape
            bit = 1 << torch.arange(d, device=s.dev)
            st = max(1, chunk // (T * 2**d))
            sub = (torch.arange(2**d, device=s.dev)[:, None] >> torch.arange(d, device=s.dev)) & 1  # subsets x players
            inS = sub[:, own].permute(1, 0, 2).bool()
            tt = torch.arange(T, device=s.dev)  # trees x subsets x splits
            for i in range(0, n, st):
                x = X[i : i + st][:, F]
                sx = x > B
                m = len(x)
                ly = L[:, :, y[i : i + st]].permute(2, 0, 1)  # recordings x trees x leaves
                for r in R:
                    rf = r[F]
                    sr = rf > B
                    leaf = (torch.where(inS[None], sx[:, :, None], sr[None, :, None]) * bit).sum(-1)
                    V = torch.gather(ly, 2, leaf)
                    ph = V @ w.T
                    H[i : i + m].scatter_add_(1, F[None].expand(m, T, d).reshape(m, -1), ph.reshape(m, -1))
                    cr = sx != sr
                    t = torch.where(cr, (B - rf) / torch.where(x == rf, torch.ones_like(x), x - rf), torch.full_like(x, float("inf")))
                    o = t.argsort(-1)
                    cur = (sr * bit).sum(-1).expand(m, T).clone()
                    a = torch.gather(ly, 2, cur[..., None])[..., 0]
                    for q in range(d):
                        j = o[..., q]
                        c = torch.gather(cr, 2, j[..., None])[..., 0]
                        cur = torch.where(c, cur ^ bit[j], cur)
                        b = torch.gather(ly, 2, cur[..., None])[..., 0]
                        A[i : i + m].scatter_add_(1, F[tt[None], j], b - a)
                        a = b
        return (A / len(R)).cpu().numpy(), (H / len(R)).cpu().numpy()


def net_ig(f, x, R, y, steps=64, batch=65536):
    """Mean over references of IG for the true-class output, and the median relative completeness error."""
    n, p = x.shape
    al = (torch.arange(steps, device=x.device) + 0.5) / steps
    out = torch.zeros_like(x)
    k = max(1, batch // steps)
    r_ = torch.arange(n, device=x.device)
    err = []
    for r in R:
        g = torch.zeros_like(x)
        for i in range(0, n, k):
            d = x[i : i + k] - r
            z = (r + al[:, None, None] * d).reshape(-1, p).requires_grad_(True)
            yy = y[i : i + k].repeat(steps)
            g[i : i + k] = (
                torch.autograd.grad(f(z)[torch.arange(len(z), device=x.device), yy].sum(), z)[0].reshape(steps, -1, p).mean(0) * d
            )
        with torch.no_grad():
            gap = f(x)[r_, y] - f(r[None])[0][y]
        err.append(((g.sum(1) - gap).abs().median() / gap.abs().median().clamp_min(1e-6)).item())
        out += g / len(R)
    return out, float(np.median(err))


@torch.no_grad()
def net_shapley(f, x, R, y, perms=64, seed=0, batch=65536):
    """Permutation Shapley values. Each pair (order, reversed order) uses one reference; both returned halves use all references."""
    n, p = x.shape
    G = np.random.default_rng(seed)
    k = max(1, batch // (p + 1))
    H = [torch.zeros_like(x), torch.zeros_like(x)]
    for q in range(perms // 2):
        r = R[q // 2 % len(R)]
        o = G.permutation(p)
        for pm in (o, o[::-1].copy()):
            pm = torch.as_tensor(pm, device=x.device)
            rank = torch.empty(p, dtype=torch.long, device=x.device)
            rank[pm] = torch.arange(p, device=x.device)
            M = rank[None] < torch.arange(p + 1, device=x.device)[:, None]
            for i in range(0, n, k):
                xb = x[i : i + k]
                v = f(torch.where(M[None], xb[:, None], r).reshape(-1, p)).reshape(len(xb), p + 1, -1)[
                    torch.arange(len(xb), device=x.device), :, y[i : i + k]
                ]
                H[q % 2][i : i + k, pm] += v[:, 1:] - v[:, :-1]
    return [h / (perms // 2) for h in H]
