//! Lists the hardware forja can see.

fn main() {
    for d in forja::Device::list() {
        println!(
            "{:<13} {:<14} {:<13} {}",
            d.id,
            format!("{:?}", d.kind),
            format!("{:?}", d.status),
            d.name
        );
    }
}
