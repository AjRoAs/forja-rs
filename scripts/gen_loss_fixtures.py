"""Writes tests/data/torch_loss.safetensors: loss functions computed by PyTorch and torchaudio, with
their gradients, for tests/losses.rs.

Usage: python scripts/gen_loss_fixtures.py   (needs torch, torchaudio and safetensors)

Every case is stored in float64 and the test rounds it to float32 for the devices that compute in
it. Targets that are classes or signs are formulas that tests/cases/loss.rs repeats.
"""
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torchaudio.functional import rnnt_loss

torch.manual_seed(0)
torch.set_default_dtype(torch.float64)
out = {}
r = torch.randn


def case(name, f, *inputs):
    """Stores inputs, f(inputs), and gradients of sum(f * weights)."""
    xs = [x.clone().requires_grad_() for x in inputs]
    y = f(*xs)
    w = torch.randn_like(y)
    (y * w).sum().backward()
    assert y.isfinite().all(), name
    out[f"{name}.y"] = y.detach()
    out[f"{name}.w"] = w
    for i, x in enumerate(xs):
        out[f"{name}.x{i}"] = x.detach()
        out[f"{name}.g{i}"] = x.grad if x.grad is not None else torch.zeros_like(x)


def uniform(lo, hi, *s):
    return torch.rand(*s) * (hi - lo) + lo


def classes(n, c):
    return torch.arange(n) * 5 % c


signs = (torch.arange(20) * 3 % 5 < 2) * 2.0 - 1

# ---- regression ----
# Some errors are 0, and others are large.
x = r(4, 5) * 2
y = r(4, 5) * 2
y[1, 2], y[3, 0] = x[1, 2], x[3, 0]
none = dict(reduction="none")
case("l1", lambda x, y: F.l1_loss(x, y, **none), x, y)
case("mse", lambda x, y: F.mse_loss(x, y, **none), x, y)
case("mse_mean", F.mse_loss, x, y)
case("mse_sum", lambda x, y: F.mse_loss(x, y, reduction="sum"), x, y)
case("l3", lambda x, y: (x - y).abs() ** 3, x, y)
case("l1_5", lambda x, y: (x - y).abs() ** 1.5, r(4, 5), r(4, 5))
case("huber", lambda x, y: F.huber_loss(x, y, delta=0.75, **none), x, y)
case("smooth_l1", lambda x, y: F.smooth_l1_loss(x, y, beta=0.5, **none), x, y)
case("smooth_l1_zero", lambda x, y: F.smooth_l1_loss(x, y, beta=0.0, **none), x, y)
var = uniform(0.1, 3, 4, 5)
var[0, 1] = var[2, 2] = 0.01
case("gaussian_nll", lambda x, y, v: F.gaussian_nll_loss(x, y, v, eps=0.0625, **none), x, y, var)
case("gaussian_nll_full", lambda x, y, v: F.gaussian_nll_loss(x, y, v, full=True, eps=0.0625), x, y, var)
# The counts are positive so that their own gradient, which PyTorch gives too, is finite.
counts = torch.randint(1, 9, (4, 5)).double()
case("poisson_nll", lambda x, y: F.poisson_nll_loss(x, y, **none), r(4, 5), counts)
case("poisson_nll_full", lambda x, y: F.poisson_nll_loss(x, y.detach(), full=True, **none), r(4, 5), counts)
case("poisson_nll_rate", lambda x, y: F.poisson_nll_loss(x, y, log_input=False, eps=0.125, **none), uniform(0, 5, 4, 5), counts)

# ---- probabilities ----
p, q = uniform(0.02, 0.98, 4, 5), uniform(0, 1, 4, 5)
q[0], q[1] = 0, 1
case("bce", lambda p, q: F.binary_cross_entropy(p, q, **none), p, q)
weight = r(5).abs() + 0.1
case("bce_weight", lambda p, q, w: F.binary_cross_entropy(p, q, weight=w.detach()), p, q, weight)
wide = r(4, 5) * 6
case("bce_logits", lambda x, q: F.binary_cross_entropy_with_logits(x, q, **none), wide, q)
case("bce_logits_weights", lambda x, q, w, v: F.binary_cross_entropy_with_logits(
    x, q, weight=w.detach(), pos_weight=v.detach(), **none), wide, q, weight, r(5).abs() + 0.5)
case("bce_smooth", lambda x, q: F.binary_cross_entropy_with_logits(x, q * 0.75 + 0.125), wide, q.round())
a, b = r(3, 6), r(3, 6)
case("kl_div", lambda a, b: F.kl_div(a.log_softmax(1), b.softmax(1), **none), a, b)
zeros = b.softmax(1)
zeros[0, 2] = zeros[2, 5] = 0
case("kl_div_zeros", lambda a, b: F.kl_div(a.log_softmax(1), b.detach(), reduction="batchmean"), a, zeros)
case("kl_div_log", lambda a, b: F.kl_div(a.log_softmax(1), b.log_softmax(1), log_target=True, **none), a, b)

x, t, w = r(7, 4) * 2, classes(7, 4), r(4).abs() + 0.1
skip = torch.where(torch.arange(7) % 3 == 1, -100, t)
case("ce", lambda x: F.cross_entropy(x, t, **none), x)
case("ce_mean", lambda x: F.cross_entropy(x, t), x)
case("ce_weight", lambda x, w: F.cross_entropy(x, t, w.detach()), x, w)
case("ce_smooth", lambda x: F.cross_entropy(x, t, label_smoothing=0.25, **none), x)
case("ce_ignore", lambda x: F.cross_entropy(x, skip), x)
case("ce_ignore_class", lambda x: F.cross_entropy(x, t, ignore_index=1, **none), x)
case("ce_all", lambda x, w: F.cross_entropy(x, skip, w.detach(), label_smoothing=0.25), x, w)
case("ce_all_none", lambda x, w: F.cross_entropy(x, skip, w.detach(), label_smoothing=0.25, **none), x, w)
image = classes(2 * 3 * 2, 4).reshape(2, 3, 2)
case("ce_image", lambda x, w: F.cross_entropy(x, image, w.detach(), label_smoothing=0.25), r(2, 4, 3, 2), w)
case("ce_image_none", lambda x, w: F.cross_entropy(x, image, w.detach(), **none), r(2, 4, 3, 2), w)
case("nll", lambda x: F.nll_loss(x, t, reduction="sum"), x)
case("ce_soft", lambda x, y: F.cross_entropy(x, y.softmax(1), **none), x, r(7, 4))
case("ce_soft_all", lambda x, y, w: F.cross_entropy(x, y.softmax(1), w.detach(), label_smoothing=0.25), x, r(7, 4), w)
case("ce_soft_image", lambda x, y: F.cross_entropy(x, y.softmax(1)), r(2, 4, 3), r(2, 4, 3))

# ---- margins ----
s = signs.reshape(4, 5)
x, y = r(4, 5) * 2, r(4, 5) * 2
case("hinge_embedding", lambda x: F.hinge_embedding_loss(x, s, margin=0.75, **none), x)
case("margin_ranking", lambda x, y: F.margin_ranking_loss(x, y, s, margin=0.25, **none), x, y)
case("soft_margin", lambda x: F.soft_margin_loss(x, s, **none), x * 5)
x = r(7, 4)
case("multi_margin", lambda x: F.multi_margin_loss(x, t, margin=0.75, **none), x)
case("multi_margin_2", lambda x, w: F.multi_margin_loss(x, t, p=2, weight=w.detach()), x, w)
abc = r(6, 4), r(6, 4), r(6, 4)
case("triplet", lambda a, b, c: F.triplet_margin_loss(a, b, c, **none), *abc)
case("triplet_1", lambda a, b, c: F.triplet_margin_loss(a, b, c, margin=0.5, p=1, **none), *abc)
case("triplet_3_swap", lambda a, b, c: F.triplet_margin_loss(a, b, c, p=3, swap=True, **none), *abc)
same = abc[0].clone()
case("triplet_same", lambda a, b, c: F.triplet_margin_loss(a, b, c), abc[0], same, abc[2])
case("cosine", lambda a, b: F.cosine_embedding_loss(a, b, signs[:6], margin=0.125, **none), r(6, 4), r(6, 4))


# ---- style ----
def gram(x):
    return torch.einsum("ncp,nkp->nck", x.flatten(2), x.flatten(2))


case("gram", gram, r(2, 3, 4, 2))
case("gram_matrix", lambda x, y: ((gram(x) - gram(y)) ** 2).sum((1, 2)) / (4 * 3**2 * 8**2), r(2, 3, 4, 2), r(2, 3, 4, 2))

# ---- alignments ----
# Repeated labels, one label, none, and as many steps as the labels need at least.
labels = [[1, 2, 2, 4], [3, 3, 3], [], [4], [1, 2, 3, 1, 2]]
lengths = torch.tensor([9, 5, 6, 1, 7])
flat = torch.tensor([v for row in labels for v in row])
sizes = torch.tensor([len(row) for row in labels])
x = r(9, 5, 5) * 2


def ctc(x, **options):
    return F.ctc_loss(x.log_softmax(2), flat, lengths, sizes, **options)


case("ctc", lambda x: ctc(x, **none), x)
case("ctc_mean", ctc, x)
case("ctc_sum", lambda x: ctc(x, reduction="sum"), x)
case("ctc_blank", lambda x: F.ctc_loss(x.log_softmax(2), flat - 1, lengths, sizes, blank=4, **none), x)
short = torch.tensor([9, 4, 6, 0, 7])
case("ctc_infinite", lambda x: F.ctc_loss(x.log_softmax(2), flat, short, sizes, zero_infinity=True, **none), x)


def ctc_steps(x):
    """The recurrence step by step. The gradient that F.ctc_loss gives its input already counts the
    softmax that should come before, so it is not the derivative that finite differences find."""
    losses = []
    for i, row in enumerate(labels):
        states = [0] + [c for l in row for c in (l, 0)]
        alpha = {s: x[0, i, c] for s, c in enumerate(states[:2])}
        for t in range(1, lengths[i]):
            line = {}
            for s, c in enumerate(states):
                back = [s, s - 1] + ([s - 2] if c and s > 1 and states[s - 2] != c else [])
                ways = [alpha[b] for b in back if b in alpha]
                if ways:
                    line[s] = torch.logsumexp(torch.stack(ways), 0) + x[t, i, c]
            alpha = line
        ends = [alpha[s] for s in {len(states) - 1, len(states) - 2} if s in alpha]
        losses.append(-torch.logsumexp(torch.stack(ends), 0))
    return torch.stack(losses)


torch.testing.assert_close(ctc_steps(x), F.ctc_loss(x, flat, lengths, sizes, **none))
# Not normalized, so that the gradient is of the input itself.
case("ctc_raw", ctc_steps, x)

labels = [[1, 2, 2], [3], [], [4, 4, 1]]
padded = torch.tensor([row + [0] * (3 - len(row)) for row in labels], dtype=torch.int32)
lengths = torch.tensor([5, 2, 4, 1], dtype=torch.int32)
sizes = torch.tensor([len(row) for row in labels], dtype=torch.int32)


def transducer(x, blank=0, logits=True):
    """The recurrence step by step: torchaudio only computes in float32, and checks it below."""
    x = x.log_softmax(3) if logits else x
    losses = []
    for i, row in enumerate(labels):
        row = [(l - 1) % 5 for l in row] if blank == 4 else row
        alpha = None
        for t in range(lengths[i]):
            line = []
            for u in range(len(row) + 1):
                ways = [] if t or u else [x.new_zeros(())]
                if t:
                    ways.append(alpha[u] + x[i, t - 1, u, blank])
                if u:
                    ways.append(line[u - 1] + x[i, t, u - 1, row[u - 1]])
                line.append(torch.logsumexp(torch.stack(ways), 0))
            alpha = line
        losses.append(-(alpha[-1] + x[i, lengths[i] - 1, len(row), blank]))
    return torch.stack(losses)


x = r(4, 5, 4, 5) * 2
case("rnnt", transducer, x)
case("rnnt_mean", lambda x: transducer(x).mean(), x)
case("rnnt_blank", lambda x: transducer(x, blank=4), x)
case("rnnt_raw", lambda x: transducer(x, logits=False), x)
for name, blank in [("rnnt", 0), ("rnnt_blank", 4)]:
    z = x.float().requires_grad_()
    y = rnnt_loss(z, (padded - 1) % 5 if blank else padded, lengths, sizes, blank=blank, reduction="none")
    (y * out[f"{name}.w"].float()).sum().backward()
    torch.testing.assert_close(y.double(), out[f"{name}.y"], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(z.grad.double(), out[f"{name}.g0"], rtol=0, atol=1e-5)

path = Path(__file__).parent.parent / "tests/data/torch_loss.safetensors"
save_file({k: t.contiguous().clone() for k, t in out.items()}, path)
print(f"{len(out)} tensors, {path.stat().st_size} bytes")
