//! One desktop-control step on two runtimes: LiteRT-LM through its released C
//! library, and an OpenAI-compatible server (hanzo-engine) over loopback.
//! Every cell prints one JSON row with the machine's load beside it.
#![deny(warnings)]

mod cases;
mod hog;
mod http;
mod litert;
mod prompt;
mod row;

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let side = args.next().unwrap_or_default();
    let mut opts = std::collections::HashMap::new();
    while let Some(k) = args.next() {
        let v = args
            .next()
            .ok_or_else(|| anyhow::anyhow!("{k} needs a value"))?;
        opts.insert(k.trim_start_matches("--").to_string(), v);
    }
    let o = row::Opts(opts);
    match side.as_str() {
        "litert" => litert::run(&o),
        "http" => http::run(&o),
        "hog" => hog::run(&o),
        "cases" => cases::write(o.get("out")?),
        _ => anyhow::bail!("usage: step litert|http|hog --key value ..."),
    }
}
