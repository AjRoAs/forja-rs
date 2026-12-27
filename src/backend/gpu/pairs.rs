//! The kernels of `backend/movement.rs` that copy runs, two words at a time where the shape is even. On an
//! RTX 5060 Ti they take 11 % (borders, rows) to 31 % (windows) less time than word by word; a Radeon 880M
//! takes the same.

use super::*;
use crate::backend::movement;

const SELECT: &str = "
        let n = param(0u); let m = param(1u); let inner = param(2u) / 2u; let q = i / inner;
        let j = select(b[q % m], max(b[q % m], 0), param(3u) != 0u);
        o[i] = a[(q / m * n + wrap(j, n)) * inner + i % inner];";

// Whole pairs but in the border.
const PAD: &str = "
        let w = param(4u) / 2u; let n = param(8u) / 2u; let x = i % w;
        var rest = i / w; var at = 0u; var size = n;
        for (var d = 3u; d > 0u; d--) {
            at += size * edge(rest % param(d), param(8u + d), param(4u + d), param(0u));
            size *= param(4u + d);
            rest /= param(d);
        }
        let k = x - param(12u) / 2u;
        if (k < n) { o[i] = a[at + k]; return; }
        let e = edge(2u * x, param(12u), param(8u), param(0u));
        let f = edge(2u * x + 1u, param(12u), param(8u), param(0u));
        o[i] = vec2<u32>(a[at + e / 2u][e % 2u], a[at + f / 2u][f % 2u]);";

const PASTE: &str = "
        let w = param(3u) / 2u; let x = i % w - param(7u) / 2u; var rest = i / w;
        var at = param(20u) / 2u + x; var inside = x < param(15u) / 2u;
        for (var d = 3u; d > 0u; d--) {
            let j = rest % param(d - 1u) - param(3u + d);
            let s = param(7u + d);
            rest /= param(d - 1u);
            let k = j / s;
            if (k >= param(11u + d) || k * s != j) { inside = false; }
            at += k * bitcast<u32>(bitcast<i32>(param(15u + d)) / 2);
        }
        if (inside) { o[i] = b[at]; } else { o[i] = a[i]; }";

// A window that starts at an odd column takes half of two pairs.
const UNFOLD: &str = "
        let w = param(5u) / 2u; let n = param(1u); var rest = i / w; var x = i % w * 2u;
        var y = rest % param(4u) * param(6u);
        rest /= param(4u);
        x += rest % param(3u) * param(9u) - param(11u);
        rest /= param(3u);
        y += rest % param(2u) * param(8u) - param(10u);
        rest /= param(2u);
        var v = vec2<u32>(0u, 0u);
        if (y < param(0u)) {
            let at = (rest * param(0u) + y) * n + x;
            if (at % 2u == 0u) {
                if (x < n) { v = a[at / 2u]; }
            } else {
                if (x < n) { v.x = a[at / 2u].y; }
                if (x + 1u < n) { v.y = a[(at + 1u) / 2u].x; }
            }
        }
        o[i] = v;";

// Of `WORDS` words.
const JOIN: &str = "
        let n = param(0u) / WORDSu; let m = param(1u) / WORDSu; let row = i / (n + m); let at = i - row * (n + m);
        if (at < n) { o[i] = a[param(2u) / WORDSu + row * n + at]; }
        else { o[i] = b[param(3u) / WORDSu + row * m + at - n]; }";

/// What replaces the body of the kernel `name`, if every run of the launch starts at a pair and is made of them,
/// and how many words it takes at a time.
fn body(name: &str, p: &[u32]) -> Option<(&'static str, usize)> {
    let even = |at: &[usize]| at.iter().all(|&k| p[k].is_multiple_of(2));
    if name == "move_join" {
        let words = [4, 2]
            .into_iter()
            .find(|&w| p.iter().all(|k| k.is_multiple_of(w)))? as usize;
        return Some((JOIN, words));
    }
    let body = match name {
        "move_select" => even(&[2]).then_some(SELECT),
        "move_pad" => even(&[4, 8, 12]).then_some(PAD),
        "move_paste" => {
            (even(&[3, 7, 15, 16, 17, 18, 20]) && p[11] == 1 && p[19] == 1).then_some(PASTE)
        }
        "move_unfold" => (even(&[1, 5]) && p[7] == 1).then_some(UNFOLD),
        _ => None,
    };
    body.map(|b| (b, 2))
}

impl Gpu {
    /// [`Backend::custom`] of those kernels, or `None` for others and for odd shapes.
    pub(super) fn by_pairs(
        &self,
        k: &Kernel,
        inputs: &[&Buf],
        params: &[u32],
        out_words: usize,
    ) -> Option<Buf> {
        // Not one of somebody else with the same name.
        let own = movement::named(&k.name).filter(|own| std::ptr::eq(*own, k) || own.c == k.c)?;
        let (body, words) = body(&k.name, params)?;
        // A buffer binds whole vectors only.
        let whole = inputs
            .iter()
            .all(|b| raw(b).size().is_multiple_of(4 * words as u64));
        if out_words == 0 || !out_words.is_multiple_of(words) || !whole {
            return None;
        }
        let w = own.wgsl.as_ref()?;
        let size = grid(out_words / words);
        let mut p = vec![size[0] * GROUP as u32, (out_words / words) as u32];
        p.extend(params);
        let source = || {
            // Indices stay numbers one by one.
            let vector = format!("vec{words}<u32>");
            let pair = |t| if t == "u32" { vector.as_str() } else { t };
            let decl: Vec<_> = ["a", "b"]
                .into_iter()
                .zip(w.inputs.iter().map(|t| pair(t.as_str())))
                .collect();
            let main = elementwise(
                vector.as_str(),
                &decl,
                &body.replace("WORDS", &words.to_string()),
            );
            format!(
                "fn param(k: u32) -> u32 {{ return p[2u + k]; }}\n{}\n{main}",
                w.functions
            )
        };
        let bufs: Vec<&wgpu::Buffer> = inputs.iter().map(|b| raw(b)).collect();
        // `custom_` is the one that goes word by word.
        let key = format!("shader_{} by {words}", k.name);
        Some(self.run(&key, source, &bufs, p, out_words, size))
    }
}
