"""PyTorch oracle for tests/second.rs. Run with torch and safetensors on the CPU."""
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file


torch.set_num_threads(1)
torch.manual_seed(72)
out = {}
names = set()


def case(name, f, *data):
    """Project each input gradient separately: even opposite mixed terms cannot cancel."""
    assert name not in names
    names.add(name)
    for dtype, tag in [(torch.float64, '64'), (torch.float32, '32')]:
        xs = tuple(torch.tensor(a, dtype=dtype, requires_grad=True) for a in data)
        y = f(*xs)
        g = torch.linspace(-0.73, 1.13, y.numel(), dtype=dtype).reshape(y.shape).requires_grad_()
        if dtype == torch.float64:
            if not torch.autograd.gradgradcheck(f, xs, (g,)):
                raise ValueError(name)
        first = torch.autograd.grad(y, xs, g, create_graph=True)

        def save(key, t):
            out[f'{name}.{tag}.{key}'] = t.detach().contiguous().clone()

        save('g', g)
        save('y', y)
        for i, (x, dx) in enumerate(zip(xs, first)):
            v = torch.linspace(0.83, -0.49, x.numel(), dtype=dtype).reshape(x.shape)
            save(f'x{i}', x)
            save(f'v{i}', v)
            save(f'd{i}', dx)
            inputs = (*xs, g)
            second = (torch.autograd.grad(dx, inputs, v, retain_graph=True, allow_unused=True)
                      if dx.requires_grad else [None] * len(inputs))
            for j, (z, h) in enumerate(zip(inputs, second)):
                save(f'h{i}{j}', torch.zeros_like(z) if h is None else h)


x = [[0.21, 0.54, 0.82], [0.91, 0.32, 0.64]]
signed = [[-1.21, 0.54, -0.82], [0.91, -0.32, 1.64]]
a, b = [[0.52], [1.32]], [[0.37, 0.97, 1.53]]
for name in ['neg', 'exp', 'log', 'sqrt', 'square', 'reciprocal', 'sin', 'cos', 'erf', 'erfc',
             'tan', 'asin', 'acos', 'atan', 'sinh', 'cosh', 'asinh', 'atanh', 'expm1', 'log1p']:
    case(name, getattr(torch, name), x)
case('acosh', torch.acosh, [[1.28, 1.76, 3.01]])
for name in ['abs', 'floor', 'round', 'trunc', 'ceil']:
    case(name, getattr(torch, name), signed)
case('scalar', lambda x: (x + 1.25) * -0.75, x)
case('powf', lambda x: x.pow(2.5), x)
case('repeat_mul', lambda x: x * x, x)
case('branch', lambda x: (x.exp() * x).sum() + (x * x).mean(), x)
for name in ['add', 'sub', 'mul', 'div', 'pow', 'maximum', 'minimum', 'atan2', 'hypot',
             'remainder', 'fmod', 'logaddexp']:
    case(name, getattr(torch, name), a, b)
case('where', lambda a, b: torch.where(a > b, a, b), a, b)
case('where_same', lambda a, b: torch.where(a > b, a, b), x, [[-1., 2., 0.], [1., -2., 1.]])
case('keep', lambda x: torch.where(x > 0, x, 0.), signed)
case('sum', torch.sum, x)
case('mean', torch.mean, x)
for name in ['sum', 'mean', 'amax', 'amin', 'prod', 'var', 'logsumexp']:
    case(name + '_axis', lambda x: getattr(torch, name)(x, dim=1, keepdim=True), x)
case('prod_zero', lambda x: x.prod(dim=1, keepdim=True), [[0., 1., 2.], [0., 0., 3.]])
case('logsumexp_tie', lambda x: x.logsumexp(1, keepdim=True), [[2., 2., -1.]])
# torch.pow backward masks b == 0: its own gradgradcheck fails (mixed 0 vs 1/a).
# For positive a, use the equivalent smooth expression at this point.
case('pow_zero', lambda a, b: (a.log() * b).exp(), a, [[0., 1., 2.]])
case('sort', lambda x: x.sort(1).values, x)
case('take_axis', lambda x: x.index_select(1, torch.tensor([2, 1, 1])), x)
case('assign', lambda x, b: torch.stack([b[:, 0], x[:, 1], b[:, 0]], 1), x, a)
case('mask_select', lambda x: x.masked_select(x > 0), signed)
case('mask_scatter', lambda x, s: x.masked_scatter(x > 0, s), signed, b)
cols = torch.tensor([[2, 0, 2], [1, 1, 0]])
case('scatter_max', lambda x, s: x.scatter_reduce(1, cols, s, 'amax'), x, [[0.3, 0.61, 0.99], [0.73, 0.97, 0.28]])
case('scatter_min', lambda x, s: x.scatter_reduce(1, cols, s, 'amin'), x, [[0.3, 0.61, 0.99], [0.73, 0.97, 0.28]])
case('scatter_prod', lambda x, s: x.scatter_reduce(1, cols, s, 'prod'), x, signed)
case('scatter_mean', lambda x, s: x.scatter_reduce(1, cols, s, 'mean'), x, signed)
# A polynomial oracle also at two zeros, where division by a factor is invalid.
case('scatter_zeros', lambda x, s: torch.stack((x[0] * s[1], x[1] * s[0] * s[2] * s[3], x[2])),
     [0.2, 0.7, -0.3], [0., 2., 0., 3.])
for name in ['max', 'min']:
    case(name + '_indices', lambda x: getattr(torch, name)(x, 1, keepdim=True).values, x)
    case('nan_' + name, lambda x: getattr(torch, name)(x.nan_to_num(), 1, keepdim=True).values, x)
for mode in ['reflect', 'replicate', 'circular']:
    case(mode, lambda x: F.pad(x, (1, 2), mode), x)
case('tril', lambda x: x.tril(-1), x)
case('triu', lambda x: x.triu(1), x)
case('cumsum', lambda x: x.cumsum(1), x)
case('cumprod', lambda x: x.cumprod(1), x)
case('reshape', lambda x: x.reshape(3, 2), x)
case('transpose', lambda x: x.t(), x)
case('expand', lambda x: x.expand(2, 2, 3), a)
case('strided', lambda x: x.as_strided((3, 2), (1, 1), 1), x)
case('slice', lambda x: x[:, ::2].flip(1), x)
case('narrow', lambda x: x.narrow(1, 1, 2), x)
case('pad', lambda x: F.pad(x, (1, 2, 0, 1)), x)
case('flip', lambda x: x.flip(0), x)
case('roll', lambda x: x.roll(1, 1), x)
case('cat', lambda a, b: torch.cat([a, b], 1), a, x)
case('cat_many', lambda a, b: torch.cat([a, b, a, b, a], 1), a, x)
case('select', lambda x: x[[1, 0, 1]], x)
idx = torch.tensor([2, 0, 2])
case('index', lambda x: x.index_select(1, idx), x)
case('take', lambda x: x.gather(1, cols), x)
case('add_index', lambda x, s: x.index_add(1, idx, s), x, signed)
case('copy_index', lambda x, s: x.index_copy(1, idx[:2], s), x, [[1., 2.], [3., 4.]])
case('scatter', lambda x, s: x.scatter_add(1, cols, s), x, signed)
case('put', lambda x, s: x.scatter(1, torch.tensor([[1, 2, 0], [0, 2, 1]]), s), x, signed)
case('movement', lambda x: (x[:, ::2].t() ** 2).sum(), x)
case('mm', torch.matmul, x, list(zip(*signed)))
case('mm_t', lambda x, w: x @ w.t(), x, signed)
case('mm_shared', lambda x: x @ x.t(), x)
case('mm_broadcast', torch.matmul, [[x], [signed]], [[list(zip(*signed)), list(zip(*x))]])
case('mm_flat', torch.matmul, [x, signed], list(zip(*x)))
for ta, tb in [(True, False), (True, True), (False, True)]:
    case(f'mm_{int(ta)}{int(tb)}', lambda x, y: (x.t() if ta else x) @ (y.t() if tb else y),
         list(zip(*x)) if ta else x, signed if tb else list(zip(*signed)))

for name in ['relu', 'silu', 'mish', 'softsign', 'logsigmoid', 'tanhshrink', 'selu',
             'gelu', 'softplus', 'hardswish', 'hardshrink', 'softshrink']:
    case(name, getattr(F, name), signed)
case('tanh', torch.tanh, signed)
case('sigmoid', torch.sigmoid, signed)
case('gelu_tanh', lambda x: F.gelu(x, approximate='tanh'), signed)
case('leaky', lambda x: F.leaky_relu(x, 0.125), signed)
case('elu', lambda x: F.elu(x, 0.75), signed)
case('celu', lambda x: F.celu(x, 0.75), signed)
case('hard_sigmoid', lambda x: (x * 0.5 + 0.5).clamp(0, 1), signed)
case('threshold', lambda x: F.threshold(x, 0.25, -1.), signed)
case('softplus_beta', lambda x: F.softplus(x, 2., 1.5), signed)
case('prelu', F.prelu, signed, [0.2, 0.3, 0.5])
case('glu', lambda x: F.glu(x, 0), signed)
case('add_scaled', lambda x, y: x + y * 0.25, x, signed)
case('softmax', lambda x: x.softmax(1), signed)
case('log_softmax', lambda x: x.log_softmax(0), signed)
case('softmin', lambda x: F.softmin(x, 0), signed)
case('quiet', lambda x: x.exp() / (1 + x.exp().sum(1, True)), signed)
case('clamp', lambda x: x.clamp(-0.75, 1.), signed)
for p in (1, 2, 3):
    case(f'norm{p}', lambda x: torch.linalg.vector_norm(x, p, 1, True), signed)
case('norm_all', lambda x: torch.linalg.vector_norm(x, dim=(0, 1), keepdim=True), signed)

# Avoid coincident scores and the transition at error = 1.
x = [[0.22, 0.42, 0.82], [0.81, 0.32, 0.69]]
labels = torch.tensor([2, 0])
case('cross', lambda x: F.cross_entropy(x, labels), signed)
case('cross_w', lambda x: F.cross_entropy(x, labels, weight=x.new_tensor([1., 2., 3.]),
                                          label_smoothing=0.25, ignore_index=0), signed)
case('cross_soft', lambda x: F.cross_entropy(x, x.new_full(x.shape, 0.25)), signed)
case('nll', lambda x: F.nll_loss(x, labels), signed)
case('mse', F.mse_loss, signed, x)
case('absolute', F.l1_loss, signed, x)
case('huber', lambda x,y: F.huber_loss(x,y,delta=0.75), signed, x)
case('smooth_l1', F.smooth_l1_loss, signed, x)
case('gaussian', F.gaussian_nll_loss, signed, x, x)
case('poisson', lambda x: F.poisson_nll_loss(x, x.new_ones(x.shape)), x)
case('poisson_rate', lambda x: F.poisson_nll_loss(x, x.new_ones(x.shape), log_input=False), x)
case('bce', lambda x: F.binary_cross_entropy(x, x.new_full(x.shape, 0.5)), x)
case('logits', lambda x: F.binary_cross_entropy_with_logits(x, x.new_ones(x.shape)), signed)
case('logits_pair', F.binary_cross_entropy_with_logits, signed, x)
case('kl', lambda x: F.kl_div(x,x.new_full(x.shape,0.5),reduction='sum'), signed)
case('kl_log', lambda x: F.kl_div(x,x.new_full(x.shape,0.5),reduction='sum', log_target=True), signed)
case('hinge', lambda x: F.hinge_embedding_loss(x,-torch.ones_like(x)), signed)
case('soft_margin', lambda x: F.soft_margin_loss(x,torch.ones_like(x)), signed)
case('ranking', lambda x,y: F.margin_ranking_loss(x,y,torch.ones_like(x)), signed, x)
case('triplet', lambda a,b,c: F.triplet_margin_loss(a,b,c,margin=3.), signed,x,list(reversed(x)))
case('triplet_fast', lambda a: F.triplet_margin_loss(a,torch.ones_like(a),torch.zeros_like(a),margin=3.), signed)
case('cosine', lambda a,b: F.cosine_embedding_loss(a,b,a.new_ones(2)), signed,x)
case('margin', lambda x: ((x - x.gather(1,labels[:,None]) + 1).relu().square().masked_fill(
    F.one_hot(labels,3).bool(),0)).mean(), signed)

def values(*shape):
    return torch.randn(*shape, dtype=torch.double).mul(0.4).tolist()


case('conv1', lambda a,w: F.conv1d(a,w,stride=2,dilation=2,padding=1,groups=2),
     values(1,4,6),values(4,2,2))
case('conv2', lambda a,w: F.conv2d(a,w,padding=1), values(1,2,4,4),values(2,2,3,3))
case('depth', lambda a,w: F.conv2d(a,w,groups=2), values(1,2,3,3),values(2,1,2,2))
case('conv3', F.conv3d, values(1,1,3,3,3),values(2,1,2,2,2))
case('transposed', lambda a,w: F.conv_transpose2d(a,w,stride=2,dilation=2,padding=1,
     output_padding=1,groups=2), values(1,2,2,3),values(2,2,2,2))
image = values(1,1,3,3)
case('unfold',lambda x: F.unfold(x,2),image)
case('fold',lambda x: F.fold(x,(3,3),2),values(1,4,4))
case('maxpool',lambda x: F.max_pool2d(x,2,1),image)
case('avgpool',lambda x: F.avg_pool2d(x,2,1),image)
case('adaptive',lambda x: F.adaptive_avg_pool2d(x,(2,2)),image)
case('bilinear',lambda x: F.interpolate(x,scale_factor=2,mode='bilinear',align_corners=False),image)


# Native grid_sampler_2d_backward has no double backward in PyTorch. Use
# bilinear interpolation in the interior, checked against the native forward.
def grid(x, q):
    u,v = (q+1).unbind(-1)
    a,b = u.floor().long(), v.floor().long()
    s,t = u-a,v-b
    z = x[0,0]
    y = ((1-t)*((1-s)*z[b,a]+s*z[b,a+1])+t*((1-s)*z[b+1,a]+s*z[b+1,a+1])).unsqueeze(1)
    torch.testing.assert_close(y,F.grid_sample(x,q,align_corners=True))
    return y


points = [[[[-0.5,0.25],[0.25,-0.5]]]]
case('grid',grid,image,points)
case('fixed_grid',lambda x: grid(x,x.new_tensor(points)),image)

eps = 0.125
case('layer',lambda x,w,b: F.layer_norm(x,(4,),w,b,eps), values(2,4),values(4),values(4))
case('group',lambda x,w,b: F.group_norm(x,2,w,b,eps), values(2,4,3),values(4),values(4))
case('instance',lambda x: F.instance_norm(x,eps=eps), values(2,2,4))
case('rms',lambda x,w: F.rms_norm(x,(4,),w,eps), values(2,4),values(4))
for n in (4,16):
    case(f'batch{n}',lambda x: F.batch_norm(x,None,None,training=True,eps=eps),values(2,2,n))

def attention(q,k,v,mask=0.):
    return ((q @ k.transpose(-1,-2))*0.5 + mask).softmax(-1) @ v


case('self_attention',lambda x: attention(x,x,x),values(1,2,3,4))
case('masked',attention,values(1,2,2,4),values(1,1,3,4),values(1,1,3,4),values(2,3))
case('causal',lambda q,k,v: attention(q,k,v,q.new_full((2,3),-torch.inf).triu(2)),
     values(1,2,2,4),values(1,1,3,4),values(1,1,3,4))


def train(name, model, *shapes):
    data = [values(*shape) for shape in shapes]
    for dtype,tag in [(torch.double,'64'),(torch.float,'32')]:
        x,*weights = [torch.tensor(t,dtype=dtype,requires_grad=True) for t in data]
        key = f'{name}.{tag}.'
        out[key+'input'] = x.detach()
        for i,w in enumerate(weights):
            out[key+f'w0_{i}'] = w.detach().clone()
        for step in range(4):
            y = model(x,*weights)
            dx, = torch.autograd.grad(y.sum(),x,create_graph=True)
            penalty = dx.square().sum()
            loss = y.square().mean()+penalty*0.125
            out[key+f'loss{step}'] = loss.detach()
            out[key+f'penalty{step}'] = penalty.detach()
            grads = torch.autograd.grad(loss,weights)
            with torch.no_grad():
                for i,(w,g) in enumerate(zip(weights,grads)):
                    w.sub_(g*0.03125)
                    out[key+f'w{step+1}_{i}'] = w.detach().clone()


train('cnn',lambda x,w,s,b,l: F.silu(F.group_norm(F.conv2d(x,w),1,s,b,eps)).flatten(1) @ l,
      (2,1,4,4),(2,1,3,3),(2,),(2,),(8,2))
train('attn',lambda x,q,k,v,l: attention(x @ q,x @ k,x @ v) @ l,
      (1,1,3,4),(4,4),(4,4),(4,4),(4,2))

def recurrent(cell, x, wi, wh, bi, bh, h, *c):
    state = (h, *c) if c else h
    ys = cell(x, state, [wi, wh, bi, bh], True, 1, 0., True, False, True)
    return torch.cat([t.flatten() for t in ys])


with torch.backends.mkldnn.flags(enabled=False):
    for name, gates in [('lstm',4),('gru',3),('rnn_tanh',1),('rnn_relu',1)]:
        state = [values(1,1,2)] * (2 if name == 'lstm' else 1)
        case(name,lambda *xs: recurrent(getattr(torch._VF,name),*xs),values(1,3,2),
             values(gates*2,2),values(gates*2,2),values(gates*2),values(gates*2),*state)

case('einsum', lambda x,y: torch.einsum('...ii,ij->...j',x,y),values(2,3,3),values(3,4))
case('fft',lambda x: torch.view_as_real(torch.fft.fft(torch.view_as_complex(x))),values(2,5,2))
case('rfft',lambda x: torch.view_as_real(torch.fft.rfft(x)),values(2,8))
case('irfft',lambda x: torch.fft.irfft(torch.view_as_complex(x),n=5),values(2,3,2))
case('stft',lambda x,w: torch.view_as_real(torch.stft(x,4,2,window=w,center=False,
     return_complex=True).transpose(1,2)),values(1,10),values(4))

# Matrices far from singular, so that both libraries keep their digits in f32.
def solid(*shape):
    n = min(shape[-2:])
    m = torch.randn(*shape, dtype=torch.double) * 0.3
    m[..., range(n), range(n)] += torch.arange(2, 2 + n)
    return m.tolist()


def both(*parts):
    return torch.cat([t.flatten() for t in parts])


L = torch.linalg
a3 = solid(2, 3, 3)
case('solve', L.solve, a3, values(2, 3, 2))
case('solve_vector', L.solve, solid(3, 3), values(3))
case('triangular', lambda a, b: L.solve_triangular(a, b, upper=True), a3, values(2, 3, 2))
case('triangular_unit', lambda a, b: L.solve_triangular(a, b, upper=False, unitriangular=True), a3, values(2, 3, 2))
case('inverse', torch.inverse, a3)
case('det', torch.det, a3)
case('slogdet', lambda a: torch.slogdet(a)[1], a3)
# The polynomial itself: rank 2, and a row of zeros.
case('det_singular', lambda a: a[0, 0] * (a[1, 1] * a[2, 2] - a[1, 2] * a[2, 1])
     - a[0, 1] * (a[1, 0] * a[2, 2] - a[1, 2] * a[2, 0]) + a[0, 2] * (a[1, 0] * a[2, 1] - a[1, 1] * a[2, 0]),
     [[1., 2., 0.5], [0., 0., 0.], [0.25, -1., 3.]])
case('cholesky', lambda a: L.cholesky(a @ a.mT), a3)
for name, shape in [('', (3, 3)), ('_tall', (4, 3)), ('_wide', (3, 4))]:
    case('lu' + name, lambda a: both(*L.lu(a)[1:]), solid(*shape))
    case('qr' + name, lambda a: both(*L.qr(a)), solid(*shape))
    # The sign of the vectors is free, so only their squares are compared.
    case('svd' + name, lambda a: both(*(t.square() for t in L.svd(a, full_matrices=False))), solid(*shape))
    case('pinv' + name, L.pinv, solid(*shape))
case('eigh', lambda a: both(*(t.square() for t in L.eigh(a + a.mT))), solid(3, 3))
case('matrix_exp', torch.matrix_exp, values(3, 3))
case('dot', torch.dot, values(5), values(5))
case('diagonal', lambda x: x.diagonal(dim1=-2, dim2=-1), values(2, 3, 4))
case('cross_product', lambda x, y: L.cross(x, y), values(2, 3), values(2, 3))
case('cdist', torch.cdist, values(3, 2), values(4, 2))
case('quantile', lambda x: x.quantile(0.3, 1, True), values(2, 5))
special = torch.special


# PyTorch's polygamma(1), which these two use in backward, has errors of up to 4.7e-10 at these points.
# Its zeta(2, x) is the same function with all the digits.
class Digamma(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return special.digamma(x)

    @staticmethod
    def backward(ctx, g):
        x, = ctx.saved_tensors
        return g * special.zeta(x.new_tensor(2.), x)


class LogGamma(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return special.gammaln(x)

    @staticmethod
    def backward(ctx, g):
        return g * Digamma.apply(ctx.saved_tensors[0])


case('gammaln', LogGamma.apply, [[0.21, 0.7, 1.4, 2.9]])
case('digamma', Digamma.apply, [[0.21, 0.7, 1.4, 2.9]])
for name in ['i0', 'i1', 'sinc']:
    case(name, getattr(special, name), [[0.21, 0.7, 1.4, 2.9]])
case('sinc_zero', lambda x: 1 - (torch.pi * x) ** 2 / 6 + (torch.pi * x) ** 4 / 120, [0.])
case('erfinv', special.erfinv, [[-0.7, 0.1, 0.55]])
case('polygamma', lambda x: special.polygamma(2, x), [[0.8, 1.4, 2.9]])
case('xlogy', special.xlogy, [[0.4], [1.3]], [[0.3, 0.9, 2.]])
case('gammainc', lambda x: special.gammainc(x.new_tensor([0.6, 1., 2.5]), x), [0.4, 1.1, 2.3])
case('zeta', lambda q: special.zeta(q.new_tensor([2.5, 4.]), q), [0.8, 1.7])

def whole_derivatives():
    """torch.autograd.functional of a function of three inputs, one of which enters it linearly."""
    AF = torch.autograd.functional
    x, w, b = values(2, 3), values(3, 2), values(2)

    def vector(x, w, b):
        return F.silu(x @ w) * b

    def number(x, w, b):
        return (vector(x, w, b) ** 3).sum() + w.square().mean()

    for dtype, tag in [(torch.double, '64'), (torch.float, '32')]:
        xs = tuple(torch.tensor(t, dtype=dtype) for t in (x, w, b))
        vs = tuple(torch.linspace(-1, 0.5, t.numel(), dtype=dtype).reshape(t.shape) for t in xs)
        key = f'functional.{tag}.'
        for i, (t, v) in enumerate(zip(xs, vs)):
            out[key + f'input{i}'], out[key + f'along{i}'] = t, v
        for i, j in enumerate(AF.jacobian(vector, xs)):
            out[key + f'jacobian{i}'] = j.contiguous().clone()
        for i, row in enumerate(AF.hessian(number, xs)):
            for j, h in enumerate(row):
                out[key + f'hessian{i}{j}'] = h.contiguous().clone()
        out[key + 'value'], out[key + 'jvp'] = AF.jvp(vector, xs, vs)


whole_derivatives()

path = Path(__file__).resolve().parents[1] / 'tests/data/torch_second.safetensors'
save_file(out, path)
print(f'{len(names)} gradgradchecks, {len(out)} tensors, {path.stat().st_size} bytes')
