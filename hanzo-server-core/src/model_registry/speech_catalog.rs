//! Open SOTA speech model catalog bridge re-exporting canonical metadata,
//! permissive license tags, ISQ profiles, and backend routing from `hanzo-engine`.

pub use hanzo_engine::{
    lookup_speech_catalog as lookup_speech, speech_catalog_for_task, SpeechBackendKind,
    SpeechCatalogEntry, SpeechLicense, SpeechQuantProfile, SpeechTask, SOTA_SPEECH_CATALOG,
};

/// Resolve a catalogued open speech alias/SKU or canonical HF repo to its canonical HF repo ID.
pub fn resolve_speech_hf_repo(query: &str) -> Option<&'static str> {
    lookup_speech(query).map(|e| e.hf_repo)
}
