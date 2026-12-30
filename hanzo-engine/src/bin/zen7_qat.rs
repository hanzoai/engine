#![deny(warnings)]

fn main() {
    if let Err(err) = hanzo_engine::zen7_qat::run_cli() {
        if let Some(paused) = err.downcast_ref::<hanzo_engine::zen7_qat::QatPausedError>() {
            eprintln!("{paused}");
            std::process::exit(hanzo_engine::zen7_qat::PAUSE_EXIT_CODE);
        }
        eprintln!("zen7-qat error: {err:#}");
        std::process::exit(1);
    }
}
