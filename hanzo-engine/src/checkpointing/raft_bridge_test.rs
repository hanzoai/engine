#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use tempfile::tempdir;

    #[test]
    fn test_checkpoint_snapshot_flow() {
        let dir = tempdir().unwrap();
        let storage = Arc::new(CheckpointStorage::new(dir.path()));
        let bridge = RaftBridge::new(storage);

        let snapshot_id = 42;
        let data = b"dummy_checkpoint_data";

        // Mirroring the Go FSM pattern: Snapshot recovery must be atomic
        let result = bridge.recover_snapshot(snapshot_id, data);
        assert!(result.is_ok());

        // Verify the file exists (simulating snapshot persistence)
        let saved_path = dir.path().join(format!("ckpt_{}.bin", snapshot_id));
        assert!(saved_path.exists());
        
        let saved_data = std::fs::read(saved_path).unwrap();
        assert_eq!(saved_data, data);
    }
}
