"""The families of `examples/ops/more.rs` in PyTorch, called by `bench_every_op.py`: same names, shapes and order.

A family makes its tensors only when the filter wants one of its rows. torchvision has the reference of the rows that
start with `sample roi_align`, `sample nms` and `conv2d deformable`; without it they are left out.
"""
import torch
import torch.nn.functional as F

try:
    import torchvision.ops as vision
except ImportError:
    vision = None

BIG = (16, 1024, 1024)


def main(dev, only, run, ids):
    def family(*names):
        return not only or any(f.startswith(n) or n.startswith(f) for f in only for n in names)

    def rows(table, grad=False):
        for name, f in table.items():
            run(name, f, grad)

    r = lambda *s, **k: torch.randn(*s, device=dev, **k)
    for part in (elementwise, integers, other_types, reductions, indices, layers, images, products, losses, optimizers, small):
        part(dev, family, rows, r, ids)


def elementwise(dev, family, rows, r, ids):
    if not family("trig", "math", "logic", "act"):
        return
    x, y = r(*BIG), r(*BIG)
    pos, unit = x.abs() + 0.1, x.tanh() * 0.99
    over, mask, part, slope = pos + 1, x > -9, y > 0, r(1024)
    rows({
        "trig cos": lambda: x.cos(),
        "trig tan": lambda: x.tan(),
        "trig asin": lambda: unit.asin(),
        "trig acos": lambda: unit.acos(),
        "trig atan": lambda: x.atan(),
        "trig atan2": lambda: x.atan2(y),
        "trig sinh": lambda: x.sinh(),
        "trig cosh": lambda: x.cosh(),
        "trig asinh": lambda: x.asinh(),
        "trig acosh": lambda: over.acosh(),
        "trig atanh": lambda: unit.atanh(),
        "trig hypot": lambda: x.hypot(y),
        "math sub": lambda: x - y,
        "math neg": lambda: -x,
        "math abs": lambda: x.abs(),
        "math sign": lambda: x.sign(),
        "math square": lambda: x.square(),
        "math erfc": lambda: x.erfc(),
        "math log1p": lambda: pos.log1p(),
        "math expm1": lambda: x.expm1(),
        "math floor": lambda: x.floor(),
        "math ceil": lambda: x.ceil(),
        "math round": lambda: x.round(),
        "math trunc": lambda: x.trunc(),
        "math minimum": lambda: torch.minimum(x, y),
        "math fmod": lambda: x.fmod(pos),
        "math remainder": lambda: x.remainder(pos),
        "math div_trunc": lambda: x.div(pos, rounding_mode="trunc"),
        "math logaddexp": lambda: torch.logaddexp(x, y),
        "logic equal": lambda: x == y,
        "logic less or equal scalar": lambda: x <= 0.5,
        "logic is_nan": lambda: x.isnan(),
        "logic is_finite": lambda: x.isfinite(),
        "logic is_close": lambda: x.isclose(y),
        "logic any": lambda: mask.any(),
        "logic all": lambda: mask.all(),
        "logic all last axis": lambda: mask.all(-1),
        "logic and": lambda: mask & part,
        "logic not": lambda: ~mask,
        "act celu": lambda: F.celu(x, 1.5),
        "act selu": lambda: F.selu(x),
        "act prelu": lambda: F.prelu(x, slope),
        "act hard_shrink": lambda: F.hardshrink(x, 0.5),
        "act soft_shrink": lambda: F.softshrink(x, 0.5),
        "act softsign": lambda: F.softsign(x),
        "act log_sigmoid": lambda: F.logsigmoid(x),
        "act hard_sigmoid": lambda: F.hardsigmoid(x),
        "act tanhshrink": lambda: F.tanhshrink(x),
        "act threshold": lambda: F.threshold(x, 0.1, 2.0),
        "act glu": lambda: F.glu(x, -1),
        "act softmin": lambda: F.softmin(x, -1),
        "act swiglu": lambda: F.silu(x) * y,
    })


def integers(dev, family, rows, r, ids):
    if not family("int"):
        return
    # 32 bits, as in forja.
    x, y, by = ids(1 << 24, 1_000_003, *BIG).int(), ids(1 << 24, 1021, *BIG).int() + 1, ids(1 << 24, 13, *BIG).int()
    rows({
        "int add": lambda: x + y,
        "int mul": lambda: x * y,
        "int add scalar": lambda: x + 3,
        "int div_trunc": lambda: x.div(y, rounding_mode="trunc"),
        "int remainder": lambda: x.remainder(y),
        "int maximum": lambda: torch.maximum(x, y),
        "int greater": lambda: x > y,
        "int and": lambda: x & y,
        "int or": lambda: x | y,
        "int xor": lambda: x ^ y,
        "int not": lambda: ~x,
        "int shift left": lambda: x << by,
        "int shift right": lambda: x >> by,
        "int to f32": lambda: x.float(),
        "int to u8": lambda: x.to(torch.uint8),
        "int sum last axis": lambda: y.sum(-1, dtype=torch.int32),
        "int max last axis": lambda: x.amax(-1),
        "int cumsum last axis": lambda: y.cumsum(-1, dtype=torch.int32),
        "int sort last axis": lambda: x.sort(-1)[0],
    })


def other_types(dev, family, rows, r, ids):
    for name, ty in ("f16", torch.float16), ("bf16", torch.bfloat16), ("f64", torch.float64):
        if not family(name) or (name == "f64" and dev != "cpu"):
            continue
        n = lambda *s: r(*s).to(ty)
        x, y, w, s = n(*BIG), n(*BIG), n(1024), n(1024)
        wide = x.float()
        table = {
            "add": lambda: x + y,
            "mul": lambda: x * y,
            "add scalar": lambda: x + 1.5,
            "exp": lambda: x.exp(),
            "gelu": lambda: F.gelu(x),
            "silu": lambda: F.silu(x),
            "sum last axis": lambda: x.sum(-1),
            "softmax": lambda: x.softmax(-1),
            "layer_norm": lambda: F.layer_norm(x, (1024,), w, s),
            "rms_norm": lambda: F.rms_norm(x, (1024,), w, 1e-6),
            "transpose": lambda: x.transpose(1, 2).contiguous() + 0.0,
            "concat": lambda: torch.cat([x, y], 1),
            "to f32": lambda: x.float(),
            "from f32": lambda: wide.to(ty),
        }
        if name != "f16":
            p, q, p2, q2 = n(1024, 1024), n(1024, 1024), n(2048, 2048), n(2048, 2048)
            cx, cw = n(2, 320, 64, 64), n(320, 320, 3, 3)
            table |= {
                "matmul 1024": lambda: p @ q,
                "matmul 2048": lambda: p2 @ q2,
                "conv2d 3x3 2x320x64x64": lambda: F.conv2d(cx, cw, padding=1),
            }
        rows({f"{name} {what}": f for what, f in table.items()})


def reductions(dev, family, rows, r, ids):
    if not family("reduce", "scan", "sort", "norm"):
        return
    x = r(*BIG)
    near, whole, flat = x * 1e-3 + 1, ids(4_000_000, 100_003, 4_000_000).int(), x.reshape(1 << 14, 1024)
    rows({
        "reduce max all": lambda: x.max(),
        "reduce mean all": lambda: x.mean(),
        "reduce min first axis": lambda: x.amin(0),
        "reduce argmin middle axis": lambda: x.argmin(1),
        "reduce sum two axes": lambda: x.sum((1, 2)),
        "reduce max with indices": lambda: x.max(-1)[1],
        "reduce nan_max": lambda: torch.where(x.isnan(), -torch.inf, x).max(),
        "reduce norm L1 last axis": lambda: torch.linalg.vector_norm(x, 1, -1),
        "reduce norm L3 last axis": lambda: torch.linalg.vector_norm(x, 3, -1),
        "reduce median last axis": lambda: x.median(-1)[0],
        "reduce logsumexp first axis": lambda: x.logsumexp(0),
        "scan cumsum middle axis": lambda: x.cumsum(1),
        "scan cumprod last axis": lambda: near.cumprod(-1),
        "scan cummax last axis": lambda: x.cummax(-1)[0],
        "scan cummin first axis": lambda: x.cummin(0)[0],
        "scan logcumsumexp last axis": lambda: x.logcumsumexp(-1),
        "sort argsort last axis": lambda: x.argsort(-1),
        "sort sort descending middle axis": lambda: x.sort(1, descending=True)[0],
        "sort topk 5": lambda: x.topk(5, -1)[0],
        "sort unique 4M": lambda: torch.unique(whole, return_inverse=True, return_counts=True)[0],
        "norm softmax middle axis": lambda: x.softmax(1),
        "norm normalize L2": lambda: F.normalize(x, dim=-1),
        "reduce covariance": lambda: flat.T.cov(),
    })


def indices(dev, family, rows, r, ids):
    if not family("index", "move", "make", "random"):
        return
    x, y = r(*BIG), r(*BIG)
    few, half, mask = ids(512, 1024, 512), y[:, :512].clone(), x > 0
    at = ids(1 << 24, 1024, *BIG)
    any_row = torch.randint(0, 1024, BIG, device=dev)
    i, j = ids(1 << 20, 16, 1 << 20), ids(1 << 20, 1024, 1 << 20)
    classes, part = ids(1 << 16, 256, 1 << 16), y[:, :512, :512].clone()
    grid = torch.arange(4096, device=dev, dtype=torch.int32)
    weights = x[:4].abs().reshape(4096, 1024)

    def assign():
        out = x.clone()
        out[:, 256:768, 256:768] = part
        return out

    def meshgrid():
        a, b = torch.meshgrid(grid, grid, indexing="ij")
        return a + b

    def split():
        parts = x.split(256, 2)
        return parts[0] + parts[3]

    rows({
        "index select middle axis": lambda: x.index_select(1, few),
        "index select last axis": lambda: x.index_select(2, few),
        "index copy middle axis": lambda: x.index_copy(1, few, half),
        "index add middle axis": lambda: x.index_add(1, few, half),
        "index scatter replace": lambda: x.scatter(1, at, y),
        # In the rows above all the values of a column go to one row, which caches like.
        "index gather random": lambda: x.gather(1, any_row),
        "index scatter_add random": lambda: x.scatter_add(1, any_row, y),
        "index scatter amax random": lambda: x.scatter_reduce(1, any_row, y, "amax"),
        "index scatter replace random": lambda: x.scatter(1, any_row, y),
        "index mask_select": lambda: x.masked_select(mask),
        "index mask_scatter": lambda: x.masked_scatter(mask, y),
        "index gather_nd": lambda: x[i, j],
        "index one_hot": lambda: F.one_hot(classes, 256).float(),
        "index slice step 2": lambda: x[:, ::2, ::2] + 0.0,
        "index slice_assign": assign,
        "move narrow": lambda: x[:, :, 100:900] + 0.0,
        "move expand": lambda: x[:1].expand(BIG) + 0.0,
        "move stack": lambda: torch.stack([x, y], 1),
        "move concat last axis": lambda: torch.cat([x, y], -1),
        "move split": split,
        "move tril": lambda: x.tril(),
        "move diagonal": lambda: x.diagonal(dim1=-2, dim2=-1) + 0.0,
        "move flip last axis": lambda: x.flip(2),
        "move pad reflect": lambda: F.pad(x, (8, 8, 8, 8), "reflect"),
        "move pad edge": lambda: F.pad(x, (8, 8, 8, 8), "replicate"),
        "move pad circular": lambda: F.pad(x, (8, 8, 8, 8), "circular"),
        "make zeros": lambda: torch.zeros(BIG, device=dev) + 0.0,
        "make full": lambda: torch.full(BIG, 1.5, device=dev) + 0.0,
        "make arange 16.8M": lambda: torch.arange(1 << 24, device=dev, dtype=torch.int32),
        "make eye 4096": lambda: torch.eye(4096, device=dev),
        "make tril_mask 4096": lambda: torch.ones(4096, 4096, device=dev, dtype=torch.bool).tril(),
        "make meshgrid 4096": meshgrid,
        "make from host memory": lambda: torch.full(BIG, 1.0).to(dev),
        "random dropout": lambda: F.dropout(x, 0.1, training=True),
        "random categorical 4096x1024": lambda: weights.multinomial(1),
    })


def layers(dev, family, rows, r, ids):
    if family("norm", "resize", "pool", "move"):
        x = r(16, 64, 224, 224)
        norm = torch.nn.BatchNorm2d(64).to(dev)
        still = torch.nn.BatchNorm2d(64).to(dev).eval()
        w, s = r(64), r(64)
        top, at = F.max_pool2d(x, 2, return_indices=True)
        line, part = x.reshape(16, 64, 224 * 224), x[:4].clone()
        columns = F.unfold(part, 3, padding=1)
        half = lambda **k: F.interpolate(x, scale_factor=0.5, mode="bilinear", **k)
        rows({
            "norm batch_norm training": lambda: norm(x),
            "norm batch_norm inference": lambda: still(x),
            "norm instance_norm": lambda: F.instance_norm(x, weight=w, bias=s),
            "norm local_response 5": lambda: F.local_response_norm(x, 5),
            "pool max with indices 2x2": lambda: F.max_pool2d(x, 2, return_indices=True)[1],
            "pool max_unpool 2x2": lambda: F.max_unpool2d(top, at, 2),
            "pool avg 3x3 stride 1": lambda: F.avg_pool2d(x, 3, 1, 1),
            "pool max 5x5 stride 1": lambda: F.max_pool2d(x, 5, 1, 2),
            "pool adaptive avg 7x7": lambda: F.adaptive_avg_pool2d(x, 7),
            "pool L2 2x2": lambda: F.lp_pool2d(x, 2.0, 2),
            "pool max 1d 2": lambda: F.max_pool1d(line, 2),
            "move pixel_unshuffle": lambda: F.pixel_unshuffle(x, 2) + 0.0,
            "move unfold 3x3": lambda: F.unfold(part, 3, padding=1),
            "move fold 3x3": lambda: F.fold(columns, 224, 3, padding=1),
            "resize bilinear half": lambda: half(),
            "resize bilinear antialias half": lambda: half(antialias=True),
        })
    if family("recurrent"):
        x, short = r(16, 256, 512), r(1, 100, 80)
        net = lambda kind, *a, **k: kind(*a, batch_first=True, **k).to(dev)
        gru = net(torch.nn.GRU, 512, 512, 2, bidirectional=True)
        rnn = net(torch.nn.RNN, 512, 512, 2, bidirectional=True)
        lstm = net(torch.nn.LSTM, 80, 128, 1)
        rows({
            "recurrent GRU 2x512 bidirectional": lambda: gru(x)[0],
            "recurrent RNN 2x512 bidirectional": lambda: rnn(x)[0],
            "recurrent LSTM 1x128 batch 1": lambda: lstm(short)[0],
        })
        wide = r(16, 256, 1024)
        for kind in (torch.nn.GRU, torch.nn.LSTM):
            layer = net(kind, 1024, 1024, 2, bidirectional=True)
            rows({f"recurrent {kind.__name__} 2x1024 bidirectional": lambda: layer(wide)[0]})
    if family("conv"):
        table = {}
        for name, conv, xs, ws, o in [
            ("conv2d groups 32 3x3 16x256x56x56", F.conv2d, (16, 256, 56, 56), (256, 8, 3, 3), dict(padding=1, groups=32)),
            ("conv2d 5x5 8x64x128x128", F.conv2d, (8, 64, 128, 128), (64, 64, 5, 5), dict(padding=2)),
            ("conv2d small 3x3 1x1x28x28", F.conv2d, (1, 1, 28, 28), (16, 1, 3, 3), {}),
            ("conv1d depthwise 31 8x512x3000", F.conv1d, (8, 512, 3000), (512, 1, 31), dict(padding=15, groups=512)),
            ("conv1d transposed 16 stride 8", F.conv_transpose1d, (8, 256, 1500), (256, 128, 16), dict(padding=4, stride=8)),
        ]:
            table[name] = lambda conv=conv, x=r(*xs), w=r(*ws), o=o: conv(x, w, **o)
        if vision:
            x, w = r(4, 64, 64, 64), r(64, 64, 3, 3)
            offset, mask = r(4, 18, 64, 64), r(4, 9, 64, 64).sigmoid()
            table["conv2d deformable 3x3 4x64x64x64"] = lambda: vision.deform_conv2d(x, offset, w, padding=1, mask=mask)
        rows(table)


def images(dev, family, rows, r, ids):
    if family("sample"):
        x, grid = r(8, 32, 256, 256), torch.rand(8, 256, 256, 2, device=dev) * 2.2 - 1.1
        theta = r(8, 2, 3)
        sample = lambda mode, pad: F.grid_sample(x, grid, mode, pad, align_corners=False)
        corner = torch.rand(1000, 2, device=dev) * 150
        boxes = torch.cat([corner, corner + 20 + torch.rand(1000, 2, device=dev) * 80], 1)
        batch = torch.arange(1000, device=dev) * 8 // 1000
        rois, scores = torch.cat([batch[:, None].float(), boxes], 1), torch.rand(1000, device=dev)
        rows({
            "sample grid bilinear": lambda: sample("bilinear", "zeros"),
            "sample grid nearest": lambda: sample("nearest", "border"),
            "sample grid bicubic": lambda: sample("bicubic", "reflection"),
            "sample affine_grid 8x256x256": lambda: F.affine_grid(theta, (8, 32, 256, 256), align_corners=False),
        })
        if vision:
            rows({
                "sample roi_align 1000 boxes": lambda: vision.roi_align(x, rois, 7, sampling_ratio=2, aligned=True),
                "sample nms 1000 boxes": lambda: vision.nms(boxes, scores, 0.5),
            })
    if family("fft"):
        pairs = lambda *s: torch.view_as_complex(r(*s, 2))
        z, x, k, prime, long = pairs(4096, 1024), r(4096, 1024), pairs(1024, 1000), pairs(64, 1021), pairs(1, 1 << 20)
        window = torch.hann_window(400, device=dev)
        spectrum = torch.stft(r(8, 480_000), 400, 160, window=window, return_complex=True)
        real, half = torch.view_as_real, torch.fft.rfft(x)
        rows({
            "fft inverse 4096x1024": lambda: real(torch.fft.ifft(z)),
            "fft real 4096x1024": lambda: real(torch.fft.rfft(x)),
            "fft real inverse 4096x1024": lambda: torch.fft.irfft(half, n=1024),
            "fft complex 1024x1000": lambda: real(torch.fft.fft(k)),
            "fft complex prime 64x1021": lambda: real(torch.fft.fft(prime)),
            "fft complex 1M points": lambda: real(torch.fft.fft(long)),
            "fft inverse STFT 8x30 s": lambda: torch.istft(spectrum, 400, 160, window=window),
        })


def products(dev, family, rows, r, ids):
    if family("einsum"):
        x, y = r(64, 256, 256), r(64, 256, 256)
        q, k, u, v = r(8, 512, 8, 64), r(8, 512, 8, 64), r(4096), r(4096)
        rows({
            f"einsum {e}": lambda e=e, t=t: torch.einsum(e, *t)
            for e, t in {
                "bij,bjk->bik": (x, y), "bij,bij->b": (x, y), "bii->b": (x,), "bqhd,bkhd->bhqk": (q, k), "i,j->ij": (u, v),
            }.items()
        })
    if family("linalg", "distance"):
        a, v = r(256, 32, 32), r(256, 32, 1)
        spd = a @ a.mT + 32 * torch.eye(32, device=dev)
        x, y, p, q = r(*BIG), r(*BIG), r(1 << 22, 3), r(1 << 22, 3)
        rows({
            "linalg cholesky 256 of 32": lambda: torch.linalg.cholesky(spd),
            "linalg solve 256 of 32": lambda: torch.linalg.solve(spd, v),
            "linalg det 256 of 32": lambda: torch.linalg.det(a),
            "linalg qr 256 of 32": lambda: torch.linalg.qr(a)[0],
            "linalg svd 256 of 32": lambda: torch.linalg.svd(a, full_matrices=False)[1],
            "linalg trace": lambda: x.diagonal(dim1=-2, dim2=-1).sum(-1),
            "linalg cross 4M": lambda: torch.linalg.cross(p, q, dim=1),
            "distance cosine_similarity": lambda: F.cosine_similarity(x, y, -1),
            "distance pairwise L2": lambda: F.pairwise_distance(x, y),
        })
    if family("attention", "matmul"):
        q, one, past = r(8, 16, 1024, 64), r(1, 16, 1, 64), r(1, 16, 2048, 64)
        keep = torch.ones(1024, 1024, device=dev, dtype=torch.bool).tril()
        attend = F.scaled_dot_product_attention
        x, w, thin, flat, long, tall = r(1, 4096), r(4096, 4096), r(4096, 32), r(32, 4096), r(32, 65536), r(65536, 32)
        whole = ids(1 << 20, 100, 1024, 1024).int()
        rows({
            "attention masked 8x16 heads, 1024": lambda: attend(q, q, q, attn_mask=keep),
            "attention 1 token against 2048": lambda: attend(one, past, past),
            "matmul vector by matrix 4096": lambda: x @ w,
            "matmul thin 4096x32x4096": lambda: thin @ flat,
            "matmul long inner 32x65536x32": lambda: long @ tall,
            "matmul i32 1024": lambda: whole @ whole,
        })


def losses(dev, family, rows, r, ids):
    if not family("loss", "grad"):
        return
    x, y, z = (r(4096, 1024) for _ in range(3))
    p, q, var = x.sigmoid(), y.sigmoid(), z.abs() + 0.1
    log_p, target_p = x.log_softmax(-1), y.softmax(-1)
    sign, group = (y > 0).float() * 2 - 1, ids(4096, 1024, 4096)
    side, near, far = sign[:, 0].clone(), x[:, 0].clone(), y[:, 0].clone()
    steps = r(500, 16, 64)
    labels = ((torch.arange(800) * 7919) % 63 + 1).reshape(16, 50).to(dev)
    lengths, sizes = torch.full((16,), 500), torch.full((16,), 50)
    # Lengths on the CPU let PyTorch use cuDNN's CTC where it can.
    table = {
        "mse": (x, lambda x: F.mse_loss(x, y)),
        "l1": (x, lambda x: F.l1_loss(x, y)),
        "huber": (x, lambda x: F.huber_loss(x, y)),
        "smooth_l1": (x, lambda x: F.smooth_l1_loss(x, y, beta=0.5)),
        "gaussian_nll": (x, lambda x: F.gaussian_nll_loss(x, y, var)),
        "poisson_nll": (x, lambda x: F.poisson_nll_loss(x, var)),
        "bce": (p, lambda p: F.binary_cross_entropy(p, q)),
        "bce_with_logits": (x, lambda x: F.binary_cross_entropy_with_logits(x, q)),
        "kl_div": (log_p, lambda l: F.kl_div(l, target_p, reduction="batchmean")),
        "cross_entropy": (x, lambda x: F.cross_entropy(x, group)),
        "cross_entropy smoothed": (x, lambda x: F.cross_entropy(x, group, label_smoothing=0.1)),
        "cross_entropy soft targets": (x, lambda x: F.cross_entropy(x, target_p)),
        "nll": (log_p, lambda l: F.nll_loss(l, group)),
        "hinge_embedding": (x, lambda x: F.hinge_embedding_loss(x, sign)),
        "soft_margin": (x, lambda x: F.soft_margin_loss(x, sign)),
        "margin_ranking": (near, lambda a: F.margin_ranking_loss(a, far, side, 0.1)),
        "multi_margin": (x, lambda x: F.multi_margin_loss(x, group)),
        "triplet_margin": (x, lambda x: F.triplet_margin_loss(x, y, z)),
        "cosine_embedding": (x, lambda x: F.cosine_embedding_loss(x, y, side, 0.1)),
        "CTC 16x500, 50 labels": (steps, lambda s: F.ctc_loss(s.log_softmax(-1), labels, lengths, sizes)),
    }
    slopes = lambda y, x: torch.autograd.grad(y.sum(), x)[0]
    rows({f"loss {name}": lambda x=x, f=f: f(x) for name, (x, f) in table.items()})
    leaf = lambda x: x.detach().clone().requires_grad_()
    rows({f"grad loss {name}": lambda x=leaf(x), f=f: slopes(f(x), x) for name, (x, f) in table.items()}, True)

    for op, batch, steps, classes, count in [
        ("CTC", 16, 500, 32, 100),
        ("CTC", 1, 1500, 32, 200),
        ("CTC", 16, 250, 5000, 50),
        ("RNN-T", 8, 200, 512, 40),
        ("RNN-T", 4, 100, 4096, 20),
    ]:
        name = f"grad loss {op} {batch}x{steps}x{classes}, {count} labels"
        if not family(name):
            continue
        y = 1 + ids(batch * count, classes - 1, batch, count)
        if op == "CTC":
            n, m = torch.full((batch,), steps), torch.full((batch,), count)
            u = leaf(r(steps, batch, classes))
            rows({name: lambda: slopes(F.ctc_loss(u.log_softmax(2), y, n, m), u)}, True)
        else:
            from torchaudio.functional import rnnt_loss
            n, m = ([v] * batch for v in (steps, count))
            y, n, m = (torch.as_tensor(v, dtype=torch.int32, device=dev) for v in (y, n, m))
            u = leaf(r(batch, steps, count + 1, classes))
            rows({name: lambda: slopes(rnnt_loss(u, y, n, m, blank=0), u)}, True)

    img, w = leaf(r(4, 64, 64, 64)), leaf(r(64, 32, 4, 4))
    norm = torch.nn.BatchNorm2d(64).to(dev)
    grid = torch.rand(4, 64, 64, 2, device=dev) * 2 - 1
    heads, table, tokens = leaf(r(4, 8, 512, 64)), leaf(r(32000, 512)), ids(4096, 32000, 8, 512)
    lstm = torch.nn.LSTM(128, 128, batch_first=True).to(dev)
    gru = torch.nn.GRU(128, 128, batch_first=True).to(dev)
    seq = leaf(r(16, 64, 128))
    rows({
        "grad batch_norm": lambda: slopes(norm(img).square(), img),
        "grad avg_pool 2x2": lambda: slopes(F.avg_pool2d(img, 2), img),
        "grad conv2d transposed 4x4 stride 2": lambda: slopes(F.conv_transpose2d(img, w, stride=2, padding=1), w),
        "grad grid_sample": lambda: slopes(F.grid_sample(img, grid, align_corners=False), img),
        "grad attention 4x8 heads, 512": lambda: slopes(F.scaled_dot_product_attention(heads, heads, heads), heads),
        "grad embedding": lambda: slopes(F.embedding(tokens, table), table),
        "grad LSTM 1x128, 16x64": lambda: slopes(lstm(seq)[0], seq),
        "grad GRU 1x128, 16x64": lambda: slopes(gru(seq)[0], seq),
    }, True)


def optimizers(dev, family, rows, r, ids):
    if not family("optim"):
        return
    o = torch.optim
    # The fused versions are PyTorch's fastest; those without one use its lists of tensors.
    kinds = {
        "SGD momentum": lambda p: o.SGD(p, 1e-3, 0.9, fused=True),
        "Adam": lambda p: o.Adam(p, 1e-3, fused=True),
        "AdamW": lambda p: o.AdamW(p, 1e-3, weight_decay=0.01, fused=True),
        "AdaGrad": lambda p: o.Adagrad(p, 1e-3, fused=dev == "cpu"),
        "RMSprop": lambda p: o.RMSprop(p, 1e-3),
        "Adafactor": lambda p: o.Adafactor(p, 1e-3),
        "Muon": lambda p: o.Muon(p, 1e-3),
    }
    for size, count, side in ("16.8M", 1, 4096), ("100 of 256x256", 100, 256):
        for name, make in kinds.items():
            row = f"optim {name} {size}"
            if not family(row) or row == "optim Muon 16.8M":
                continue
            params = [r(side, side).requires_grad_() for _ in range(count)]
            for p in params:
                p.grad = r(side, side)
            optimizer = make(params)

            def step():
                optimizer.step()
                return params[-1].detach()

            rows({row: step})


def small(dev, family, rows, r, ids):
    if not family("small"):
        return
    for size, (m, n) in ("128x10", (128, 10)), ("64x256", (64, 256)):
        x, w = r(m, n), r(n, n) / n**0.5
        scale, shift, mask, at = torch.ones(n, device=dev), torch.zeros(n, device=dev), x > 0, ids(m, m, m)

        def chain(f):
            def go():
                y = x
                for _ in range(100):
                    y = f(y)
                return y
            return go

        rows({f"small 100 {name} {size}": chain(f) for name, f in {
            "add": lambda y: y + x,
            "mul scalar": lambda y: y * 0.99,
            "tanh": lambda y: y.tanh(),
            "gelu": lambda y: F.gelu(y),
            "where": lambda y: torch.where(mask, y, x),
            "softmax": lambda y: y.softmax(-1),
            "log_softmax": lambda y: y.log_softmax(-1),
            "layer_norm": lambda y: F.layer_norm(y, (n,), scale, shift),
            "sum and add": lambda y: x + y.sum(-1, keepdim=True),
            "sum all and add": lambda y: x + y.sum(),
            "max and add": lambda y: x + y.amax(-1, keepdim=True),
            "matmul": lambda y: y @ w,
            "index select": lambda y: y.index_select(0, at),
            "concat and narrow": lambda y: torch.cat([y, x], 0)[5 : 5 + m],
        }.items()})
        leaf, group, weight = x.clone().requires_grad_(), ids(m, n, m), w.clone().requires_grad_()
        slopes = lambda y, x: torch.autograd.grad(y.sum(), x)[0]
        rows({
            f"small grad cross_entropy {size}": lambda: slopes(F.cross_entropy(leaf, group), leaf),
            f"small grad linear and gelu {size}": lambda: slopes(F.gelu(x @ weight), weight),
        }, True)
        param = x.clone().requires_grad_()
        param.grad = x * 0.1
        adam = torch.optim.Adam([param], 1e-3, fused=True)

        def steps():
            for _ in range(100):
                adam.step()
            return param.detach()

        rows({f"small 100 Adam steps {size}": steps})
