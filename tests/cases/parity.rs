//! The cases of tests/torch_parity.rs, which the browser check (examples/web) also runs.

use forja::Tensor;

pub type Case = (&'static str, fn(&[Tensor]) -> Tensor);

pub const CASES: &[Case] = &[
    ("neg", |x| x[0].neg()),
    ("exp", |x| x[0].exp()),
    ("abs", |x| x[0].abs()),
    ("tanh", |x| x[0].tanh()),
    ("tanh_large", |x| x[0].tanh()),
    ("sigmoid", |x| x[0].sigmoid()),
    ("relu", |x| x[0].relu()),
    ("gelu", |x| x[0].gelu()),
    ("ln", |x| x[0].ln()),
    ("sqrt", |x| x[0].sqrt()),
    ("powf", |x| x[0].powf(1.7)),
    ("add_bc", |x| &x[0] + &x[1]),
    ("sub_bc", |x| &x[0] - &x[1]),
    ("mul_bc", |x| &x[0] * &x[1]),
    ("div_bc", |x| &x[0] / &x[1]),
    ("add_big", |x| &x[0] + &x[1]),
    ("permute", |x| x[0].permute(&[2, 0, 3, 1])),
    ("narrow", |x| x[0].narrow(1, 2, 3)),
    ("pad", |x| x[0].pad(&[(0, 0), (0, 3), (1, 2)])),
    ("cat", |x| Tensor::cat(&[&x[0], &x[1]], 1)),
    ("expand", |x| x[0].expand(&[4, 3, 5])),
    ("sum_mid", |x| x[0].sum_axis(1)),
    ("sum_first", |x| x[0].sum_axis(0)),
    ("mean", |x| x[0].mean()),
    ("max_last", |x| x[0].max_axis(-1)),
    ("max_ties", |x| x[0].max_axis(1)),
    ("softmax", |x| x[0].softmax(-1)),
    ("log_softmax", |x| x[0].log_softmax(1)),
    ("matmul", |x| x[0].matmul(&x[1])),
    ("matmul_shared", |x| x[0].matmul(&x[1])),
    ("matmul_batch", |x| x[0].matmul(&x[1])),
    ("matmul_bc", |x| x[0].matmul(&x[1])),
    ("matmul_one", |x| x[0].matmul(&x[1])),
    ("conv", |x| x[0].conv2d(&x[1], 1, 0)),
    ("conv_s2p1", |x| x[0].conv2d(&x[1], 2, 1)),
    ("conv_s3", |x| x[0].conv2d(&x[1], 3, 0)),
    ("pool", |x| x[0].max_pool2d(2, 2)),
    ("pool_overlap", |x| x[0].max_pool2d(3, 2)),
    ("select", |x| x[0].select(&[4, 0, 4, 2, 4, 1])),
    ("layer_norm", |x| {
        let c = &x[0] - &x[0].mean_axis(-1);
        &(&(&c / &(c.square().mean_axis(-1) + 1e-5).sqrt()) * &x[1]) + &x[2]
    }),
    ("cross_entropy", |x| x[0].cross_entropy(&[2, 0, 6, 3])),
    ("mse", |x| x[0].mse(&Tensor::ones(&[4, 5], x[0].device()))),
];
