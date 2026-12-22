//! Lists the hardware forja can see.

fn main() {
    for d in forja::Device::list() {
        let arg = match (d.gpu_index, d.usable) {
            (Some(i), _) => format!("gpu:{i}"),
            (None, true) => "cpu".into(),
            (None, false) => "-".into(),
        };
        println!(
            "{arg:<6} {:<14} {}{}",
            format!("{:?}", d.kind),
            d.name,
            if d.usable { "" } else { " [detected only]" }
        );
    }
}
