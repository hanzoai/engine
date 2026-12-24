#![deny(warnings)]

fn main() {
    if let Err(err) = hanzo_engine::zen7_qat::run_cli() {
        eprintln!("zen7-qat error: {err:#}");
        std::process::exit(1);
    }
}
