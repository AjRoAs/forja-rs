//! What a file of weights holds, and a converter between formats and storage types.
//!
//! `cargo run --release --example weights -- FILE_OR_DIR [-v] [OUT.gguf|OUT.safetensors|OUT.bpk]
//! [--dtype f16] [--quant q4_k,lm_head=q8_0]`
//!
//! Without an output it reads only names, shapes and types. A GGUF made from another format has no
//! metadata, so programs that need the configuration or the tokenizer in it cannot use it.

use forja::Setup;

fn main() -> forja::Result<()> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let setup = Setup::from_args(&mut args)?;
    let verbose = args.iter().any(|a| a == "-v");
    args.retain(|a| a != "-v");
    let (path, out) = match &args[..] {
        [path] => (path, None),
        [path, out] => (path, Some(out)),
        _ => {
            eprintln!(
                "usage: weights FILE_OR_DIR [OUT] [-v] [OPTIONS]\n{}",
                Setup::HELP
            );
            std::process::exit(2);
        }
    };
    let weights = setup.open(path)?;
    if verbose {
        for name in weights.names() {
            let info = weights.info(name).expect("it is one of its names");
            let show =
                |s: Option<forja::io::Storage>| s.map_or("unsupported".into(), |s| s.to_string());
            println!(
                "{name} {:?} {} -> {}",
                info.shape,
                show(info.stored),
                show(info.loads)
            );
        }
    }
    for (storage, (tensors, bytes)) in weights.summary() {
        println!(
            "{storage}: {tensors} tensors, {:.1} MiB",
            bytes as f64 / (1 << 20) as f64
        );
    }
    if let Some(out) = out {
        weights.save(out)?;
        println!("written to {out}");
    }
    Ok(())
}
