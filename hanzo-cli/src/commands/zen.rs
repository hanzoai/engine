//! `hanzo-engine zen`: pinned Zen models in the shared Hugging Face cache.

use std::path::Path;

use anyhow::{bail, Result};
use comfy_table::{presets::UTF8_FULL, Cell, ContentArrangement, Table};
use hanzo_engine::zen::{
    default_state_path, export_bundle, gib, import_bundle, select, Catalog, Hardware, ModelStore,
    ZenPin, ZenState,
};
use hanzo_engine::{collect_system_info, is_hf_hub_offline, HF_HUB_OFFLINE_ENV};

use crate::args::ZenCommand;

const HF_ENDPOINT_ENV: &str = "HF_ENDPOINT";
const HF_ENDPOINT_DEFAULT: &str = "https://huggingface.co";

pub fn run_zen(cmd: ZenCommand, cpu: bool) -> Result<()> {
    let catalog = Catalog::embedded()?;
    let store = ModelStore::shared()?;
    let state_path = default_state_path()?;
    let mut lock = ZenState::lock(&state_path)?;
    // Readers need no lock: the state is replaced by rename, never written in place.
    let _held = if changes_state(&cmd) {
        if lock.try_write().is_err() {
            eprintln!("Waiting for another `hanzo-engine zen` command to finish");
        }
        Some(lock.write()?)
    } else {
        None
    };
    let mut state = ZenState::load(&state_path)?;
    let hw = Hardware::from_system(&collect_system_info(), cpu);

    match cmd {
        ZenCommand::List => list(catalog, &store, &state, &hw),
        ZenCommand::Select { json } => {
            let pin = select(catalog, &hw)?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "memory_budget_bytes": hw.memory_budget_bytes,
                        "selected": pin,
                    }))?
                );
            } else {
                println!(
                    "{} available -> {} ({} {}, needs {})",
                    gib(hw.memory_budget_bytes),
                    pin.id,
                    pin.params,
                    pin.weights.path,
                    gib(pin.memory_bytes)
                );
            }
            Ok(())
        }
        ZenCommand::Pull { id } => {
            if is_hf_hub_offline() {
                bail!("`{HF_HUB_OFFLINE_ENV}` is set, so nothing is downloaded; bring the model in with `hanzo-engine zen import <bundle>`");
            }
            let pin = match id {
                Some(id) => catalog.get(&id)?,
                None => select(catalog, &hw)?,
            };
            let endpoint =
                std::env::var(HF_ENDPOINT_ENV).unwrap_or_else(|_| HF_ENDPOINT_DEFAULT.to_string());
            println!(
                "Pulling {} ({}@{}, {}) into {}",
                pin.id,
                pin.repo,
                pin.revision,
                gib(pin.total_bytes()),
                store.root().display()
            );
            let model = store.pull(pin, &endpoint, true)?;
            println!(
                "Verified {} files of {} by sha256",
                pin.all_files().count(),
                pin.id
            );
            activate_if_fits(pin, &hw, &mut state, &state_path, &model.dir)
        }
        ZenCommand::Verify { id } => {
            let id = match id {
                Some(id) => id,
                None => state.active()?.to_string(),
            };
            let pin = catalog.get(&id)?;
            let model = store.verify(pin)?;
            println!(
                "{} verified: {} files match their sha256 pins in {}",
                pin.id,
                pin.all_files().count(),
                model.dir.display()
            );
            Ok(())
        }
        ZenCommand::Use { id } => {
            let pin = catalog.get(&id)?;
            hw.fits(pin)?;
            store.verify(pin)?;
            state.activate(&pin.id);
            state.save(&state_path)?;
            println!("Active: {}", pin.id);
            Ok(())
        }
        ZenCommand::Rollback => {
            let mut next = state.clone();
            let id = next.rollback()?.to_string();
            let pin = catalog.get(&id)?;
            hw.fits(pin)?;
            store.verify(pin)?;
            next.save(&state_path)?;
            println!(
                "Rolled back: active {}, previous {}",
                pin.id,
                next.previous.as_deref().unwrap_or("none")
            );
            Ok(())
        }
        ZenCommand::Export { id, dir } => {
            let pin = catalog.get(&id)?;
            export_bundle(&store, pin, &dir)?;
            println!(
                "Exported {} ({}) to {}; carry the directory and run `hanzo-engine zen import {}`",
                pin.id,
                gib(pin.total_bytes()),
                dir.display(),
                dir.display()
            );
            Ok(())
        }
        ZenCommand::Import { dir } => {
            let (pin, model) = import_bundle(&store, catalog, &dir)?;
            println!(
                "Imported {} and verified {} files by sha256",
                pin.id,
                pin.all_files().count()
            );
            activate_if_fits(pin, &hw, &mut state, &state_path, &model.dir)
        }
    }
}

fn changes_state(cmd: &ZenCommand) -> bool {
    match cmd {
        ZenCommand::Pull { .. }
        | ZenCommand::Use { .. }
        | ZenCommand::Rollback
        | ZenCommand::Import { .. } => true,
        ZenCommand::List
        | ZenCommand::Select { .. }
        | ZenCommand::Verify { .. }
        | ZenCommand::Export { .. } => false,
    }
}

fn activate_if_fits(
    pin: &ZenPin,
    hw: &Hardware,
    state: &mut ZenState,
    state_path: &Path,
    dir: &Path,
) -> Result<()> {
    if let Err(e) = hw.fits(pin) {
        println!("Installed in {} but not activated: {e}", dir.display());
        return Ok(());
    }
    state.activate(&pin.id);
    state.save(state_path)?;
    println!(
        "Active: {} (previous: {}). Run offline with: hanzo-engine run -m zen:auto",
        pin.id,
        state.previous.as_deref().unwrap_or("none")
    );
    Ok(())
}

fn list(catalog: &Catalog, store: &ModelStore, state: &ZenState, hw: &Hardware) -> Result<()> {
    let mut table = Table::new();
    table
        .load_preset(UTF8_FULL)
        .set_content_arrangement(ContentArrangement::Dynamic)
        .set_header(vec![
            "Pin", "Params", "Weights", "Download", "Needs", "Fits", "Licence", "State",
        ]);
    for pin in &catalog.pins {
        let state_label = if state.active.as_deref() == Some(pin.id.as_str()) {
            "active"
        } else if state.previous.as_deref() == Some(pin.id.as_str()) {
            "previous"
        } else if store.missing_bytes(pin) == 0 {
            "downloaded"
        } else {
            ""
        };
        table.add_row(vec![
            Cell::new(&pin.id),
            Cell::new(&pin.params),
            Cell::new(&pin.weights.path),
            Cell::new(gib(pin.total_bytes())),
            Cell::new(gib(pin.memory_bytes)),
            Cell::new(if hw.fits(pin).is_ok() { "yes" } else { "no" }),
            Cell::new(&pin.license),
            Cell::new(state_label),
        ]);
    }
    println!("{table}");
    println!(
        "Memory available: {}. Cache: {}",
        gib(hw.memory_budget_bytes),
        store.root().display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_commands_that_change_the_state_wait_for_its_lock() {
        let dir = std::path::PathBuf::from("b");
        assert!(changes_state(&ZenCommand::Pull { id: None }));
        assert!(changes_state(&ZenCommand::Rollback));
        assert!(changes_state(&ZenCommand::Import { dir: dir.clone() }));
        assert!(!changes_state(&ZenCommand::List));
        assert!(!changes_state(&ZenCommand::Verify { id: None }));
        assert!(!changes_state(&ZenCommand::Export {
            id: "x".into(),
            dir
        }));
    }
}
