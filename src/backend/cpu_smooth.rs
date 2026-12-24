//! Single-pass smooth activations. The CPU, native and WGSL paths use the same
//! bounded exponential, including in the backward pass.
use super::{Kernel, Wgsl, cpu};
use std::prelude::v1::*;
use std::sync::{Arc, OnceLock};

pub(crate) const SOURCE: &str = include_str!("native/smooth.c");
const PTX: &str = include_str!("../../assets/cuda/smooth.ptx");

// log1p(e) = 2 atanh(e/(2+e)); the argument is at most 1/3.
#[inline(always)]
fn plus(x: f32, e: f32) -> f32 {
    let s = e / (2. + e);
    let z = s * s;
    let mut p = 1. / 13.;
    for k in [11., 9., 7., 5., 3., 1.] {
        p = 1. / k + z * p;
    }
    (if x > 0. { x } else { 0. }) + (2. * s) * p
}

fn run<const MISH: bool, const GRAD: bool>(inputs: &[&[u32]], _: &[u32], out: &mut [u32]) {
    let a: &[f32] = bytemuck::cast_slice(inputs[0]);
    let g: &[f32] = bytemuck::cast_slice(inputs[GRAD as usize]);
    cpu::for_rows(
        bytemuck::cast_slice_mut(out),
        1,
        |start, chunk: &mut [f32]| {
            let end = start + chunk.len();
            for ((o, &x), &dy) in chunk.iter_mut().zip(&a[start..end]).zip(&g[start..end]) {
                let e = cpu::exp_neg(-x.abs());
                *o = match (MISH, GRAD) {
                    (false, false) => plus(x, e),
                    (false, true) => dy * ((if x > 0. { 1. } else { e }) / (1. + e)),
                    (true, false) => {
                        let n = if x > 0. { 1. + 2. * e } else { e * (2. + e) };
                        x * (n / (n + if x > 0. { 2. * e * e } else { 2. }))
                    }
                    (true, true) => {
                        let n = 1. + 2. * e;
                        let d = n + 2. * e * e;
                        let h = 2. + e * (2. + e);
                        // Expand the numerator near the zero of the derivative to
                        // avoid subtracting two rounded values of almost equal size.
                        let poly = (4. + 4. * x) + e * ((6. + 4. * x) + e * (4. + e));
                        dy * if x > 0. {
                            n / d + x * (4. * e * e * (1. + e) / (d * d))
                        } else {
                            e * (poly / (h * h))
                        }
                    }
                };
            }
        },
    );
}

fn make<const MISH: bool, const GRAD: bool>(name: &str, formula: &str) -> Kernel {
    Kernel {
        name: name.into(),
        cpu: Some(Arc::new(run::<MISH, GRAD>)),
        c: Some(SOURCE.into()),
        ptx: Some(PTX.into()),
        wgsl: Some(Wgsl {
            output: "f32".into(),
            inputs: vec!["f32".into(); 1 + GRAD as usize],
            functions: String::new(),
            // WGSL exp loses relative accuracy in the tails. Reduce by ln(2)
            // split so n * hi is exact and only exponentiate the residual.
            body: format!(
                "let x=a[i]; let x_neg=-abs(x);
                let x_k=round(max(-88.,x_neg)*1.44269504);
                let x_r=fma(x_k,0.00021219444,fma(x_k,-0.693359375,x_neg));
                let e=exp2(x_k)*exp(x_r); {formula}"
            ),
        }),
    }
}

pub(crate) fn kernels() -> &'static [Kernel; 4] {
    static ALL: OnceLock<[Kernel; 4]> = OnceLock::new();
    ALL.get_or_init(|| {
        [
            make::<false, false>(
                "smooth_plus",
                "let s=e/(2.+e); let z=s*s;
            let r=1.+z*(1./3.+z*(1./5.+z*(1./7.+z*(1./9.+z*(1./11.+z/13.)))));
            o[i]=select(0.,x,x>0.)+2.*s*r;",
            ),
            make::<false, true>("smooth_plus_grad", "o[i]=b[i]*(select(e,1.,x>0.)/(1.+e));"),
            make::<true, false>(
                "smooth_mish",
                "let n=select(e*(2.+e),1.+2.*e,x>0.);
            o[i]=x*(n/(n+select(2.,2.*e*e,x>0.)));",
            ),
            make::<true, true>(
                "smooth_mish_grad",
                "let n=1.+2.*e; let d=n+2.*e*e; let h=2.+e*(2.+e);
            let poly=(4.+4.*x)+e*((6.+4.*x)+e*(4.+e));
            o[i]=b[i]*select(e*(poly/(h*h)),n/d+x*(4.*e*e*(1.+e)/(d*d)),x>0.);",
            ),
        ]
    })
}
