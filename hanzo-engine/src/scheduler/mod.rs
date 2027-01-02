mod default_scheduler;

use std::sync::Arc;

pub use default_scheduler::{DefaultScheduler, DefaultSchedulerMethod, DefaultSchedulerOutput};
use tokio::sync::Mutex;

use crate::{
    engine::IntervalLogger,
    paged_attention::{
        CacheConfig, KVCacheManager, PagedAttentionScheduler, PagedAttentionSchedulerConfig,
        PagedAttentionSchedulerOutput,
    },
    sequence::Sequence,
};

#[derive(Clone)]
pub enum SchedulerConfig {
    DefaultScheduler {
        method: DefaultSchedulerMethod,
    },
    PagedAttentionMeta {
        max_num_seqs: usize,
        config: CacheConfig,
    },
}

impl SchedulerConfig {
    /// Sequences the scheduler runs at once.
    pub fn max_seqs(&self) -> usize {
        match self {
            Self::DefaultScheduler {
                method: DefaultSchedulerMethod::Fixed(n),
            } => n.get(),
            Self::PagedAttentionMeta { max_num_seqs, .. } => *max_num_seqs,
        }
    }

    pub fn into_scheduler(self) -> Arc<Mutex<dyn Scheduler>> {
        match self {
            Self::DefaultScheduler { method } => {
                Arc::new(Mutex::new(DefaultScheduler::new(method)))
            }
            Self::PagedAttentionMeta {
                max_num_seqs,
                config,
            } => Arc::new(Mutex::new(PagedAttentionScheduler::new(
                PagedAttentionSchedulerConfig { max_num_seqs },
                config,
            ))),
        }
    }
}

pub enum SchedulerOutput<'a> {
    DefaultScheduler {
        output: DefaultSchedulerOutput<'a>,
    },
    PagedAttention {
        output: PagedAttentionSchedulerOutput,
    },
}

pub trait Scheduler: Send + Sync {
    fn enable_embedding_padding(&mut self, _pad_token: u32) {}

    fn schedule(&mut self, logger: &IntervalLogger) -> SchedulerOutput<'_>;
    fn waiting_len(&self) -> usize;
    fn running_len(&self) -> usize;
    /// Ids of the currently-running sequences. Used by the engine to prune per-sequence state
    /// (e.g. the speculative draft proposer's KV caches) for sequences that have been reaped.
    fn running_seq_ids(&self) -> Vec<usize>;
    /// Creation time (ms since the Unix epoch) of the oldest sequence still running.
    fn oldest_running(&self) -> Option<u64>;
    fn add_seq(&mut self, seq: Sequence);
    /// This may do nothing. It depends on the implementation
    fn free_finished_sequence_groups(&mut self);
    /// Snapshot only. Release leases via reap_and_take_recurrent_indices().
    fn get_finished_recurrent_indices(&self) -> Vec<usize>;

    /// Retire finished sequences and transfer their slots to the engine exactly once.
    fn reap_and_take_recurrent_indices(&mut self) -> Vec<usize> {
        let mut slots = self.get_finished_recurrent_indices();
        self.free_finished_sequence_groups();
        slots.extend(self.take_preempted_recurrent_indices());
        slots
    }

    /// Drain recurrent indices detached by preemption or scheduler-side cleanup.
    fn take_preempted_recurrent_indices(&mut self) -> Vec<usize> {
        Vec::new()
    }

    /// Cap maximum active sequences admitted concurrently to match bounded recurrent-state
    /// pool capacity (`None` leaves `max_num_seqs` uncapped).
    fn set_max_recurrent_slots(&mut self, _max_slots: Option<usize>) {}

    /// Requeue newly admitted prefill sequences back into the waiting queue (freeing their
    /// KV blocks) when runtime recurrent-state pool capacity cannot accommodate them yet.
    fn requeue_prefill_ids(&mut self, _seq_ids: &[usize]) {}

    // PagedAttention metadata
    fn block_size(&self) -> Option<usize>;
    fn kv_cache_manager(&self) -> Option<Arc<Mutex<KVCacheManager>>>;

    /// Set whether prefix caching is enabled. Called by Engine after creation
    /// to synchronize with the global no_prefix_cache setting.
    fn set_prefix_caching_enabled(&mut self, enabled: bool);

    /// Record the elapsed execution duration of the most recently scheduled step
    /// for decode-first fairness accounting under prefill/decode contention.
    fn record_step_duration(&mut self, _duration: std::time::Duration) {}
}
