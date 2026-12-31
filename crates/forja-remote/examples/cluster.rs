//! The machines of a cluster, with their devices and memory, and how fast data moves among them:
//! `cargo run --release -p forja-remote --example cluster -- gpu-a gpu-b:7718`, with the token in
//! `FORJA_REMOTE_TOKEN`. Without addresses it takes the servers that announce themselves.

#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> forja::Result<()> {
    use forja_remote::{Cluster, Options, Token, discover};
    let mut addresses: Vec<String> = std::env::args().skip(1).collect();
    if addresses.is_empty() {
        addresses = discover(std::time::Duration::from_secs(1))?;
        println!("found {}: {}", addresses.len(), addresses.join(", "));
    }
    let mut options = Options::new();
    if let Ok(secret) = std::env::var("FORJA_REMOTE_TOKEN") {
        options = options.token(Token::new(secret)?);
    }
    let cluster = Cluster::connect(&addresses, &options)?;
    println!("{cluster}\n\n{}", cluster.links()?);
    Ok(())
}
