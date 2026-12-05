//! Agent placement over the existing replica pool. Pins and locality hints are
//! process-local and bounded. The caller supplies monotonic time for testability.
use super::{Lease, Node, ReplicaSet};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

const SESSION_TTL: Duration = Duration::from_secs(1800);
const PREFIX_TTL: Duration = Duration::from_secs(300);
const MAX_ENTRIES: usize = 10_000;

/// Keys must be scoped to the authenticated principal and model by the caller.
/// A prefix is a locality hint, never proof that a worker still holds KV blocks.
#[derive(Clone, Debug, Default)]
pub struct RoutingHints {
    pub session: Option<String>,
    pub prefix: Option<String>,
    pub role: Option<String>,
    pub target: Option<String>,
    /// Prompt + output tokens estimated from the request bytes.
    pub approx_tokens: usize,
    /// Prompt + output tokens counted by each worker's own tokenizer.
    pub token_counts: HashMap<String, usize>,
    /// The request carries image input.
    pub images: bool,
    /// The router writes this request a prefix-cache partition (`cache_salt`: the
    /// caller's org, or a salt the caller asked for), so it belongs on a replica whose
    /// cache honours one.
    pub partitioned: bool,
}

impl RoutingHints {
    /// A worker's exact count when it answered, the byte estimate otherwise.
    pub fn required_tokens(&self, worker: &str) -> usize {
        self.token_counts
            .get(worker)
            .copied()
            .unwrap_or(self.approx_tokens)
    }
}

/// Up, not excluded by failover, and able to read the request's images.
fn serves(n: &Node, hints: &RoutingHints, excluded: &HashSet<String>) -> bool {
    n.healthy.load(Ordering::Acquire)
        && !excluded.contains(&n.replica.id)
        && (!hints.images || n.replica.vision)
}

/// Advertised context holds the prompt plus requested output.
fn holds(n: &Node, hints: &RoutingHints) -> bool {
    n.replica.max_context == 0 || hints.required_tokens(&n.replica.id) <= n.replica.max_context
}

/// The replica keeps this request's cached prefixes to its own partition: the request
/// asks for none, or the engine's prefix cache honours `cache_salt`.
fn walls(n: &Node, hints: &RoutingHints) -> bool {
    !hints.partitioned || n.replica.cache_salt
}

#[derive(Clone)]
struct Entry {
    worker: String,
    seen: Instant,
}

#[derive(Default)]
pub struct SchedulerState {
    sessions: HashMap<String, Entry>,
    prefixes: HashMap<String, Entry>,
    /// prefix -> worker -> (tokens that worker reported serving from cache, seen).
    /// A hint says who saw a prefix; this says who still holds it, in tokens, and
    /// is the only locality evidence that survives eviction or a replica restart.
    residency: HashMap<String, HashMap<String, (usize, Instant)>>,
    tiered: HashMap<String, HashMap<String, (crate::bidaw::KvTierResidency, Instant)>>,
    ttft: HashMap<String, f64>,
    bidaw: Option<crate::bidaw::BidawCostModel>,
}

impl SchedulerState {
    pub(super) fn invalidate_cache(&mut self, worker: &str) {
        self.prefixes.retain(|_, entry| entry.worker != worker);
        for by_worker in self.residency.values_mut() {
            by_worker.remove(worker);
        }
        self.residency.retain(|_, by_worker| !by_worker.is_empty());
        for by_worker in self.tiered.values_mut() {
            by_worker.remove(worker);
        }
        self.tiered.retain(|_, by_worker| !by_worker.is_empty());
        self.ttft.remove(worker);
    }

    pub(super) fn ttft_ms(&self, worker: &str) -> Option<f64> {
        self.ttft.get(worker).copied()
    }

    fn prune(&mut self, now: Instant) {
        self.sessions
            .retain(|_, e| now.saturating_duration_since(e.seen) < SESSION_TTL);
        self.prefixes
            .retain(|_, e| now.saturating_duration_since(e.seen) < PREFIX_TTL);
        for by_worker in self.residency.values_mut() {
            by_worker.retain(|_, (_, seen)| now.saturating_duration_since(*seen) < PREFIX_TTL);
        }
        self.residency.retain(|_, by_worker| !by_worker.is_empty());
        for by_worker in self.tiered.values_mut() {
            by_worker.retain(|_, (_, seen)| now.saturating_duration_since(*seen) < PREFIX_TTL);
        }
        self.tiered.retain(|_, by_worker| !by_worker.is_empty());
    }

    fn effective_residency(
        &self,
        prefix: Option<&String>,
        worker: &str,
    ) -> crate::bidaw::KvTierResidency {
        let gpu_flat = self.cached_tokens(prefix, worker);
        if let Some(t) = prefix
            .and_then(|p| self.tiered.get(p))
            .and_then(|by_w| by_w.get(worker))
            .map(|(r, _)| *r)
        {
            crate::bidaw::KvTierResidency {
                gpu_tokens: t.gpu_tokens.max(gpu_flat),
                host_tokens: t.host_tokens,
                nvme_tokens: t.nvme_tokens,
            }
        } else {
            crate::bidaw::KvTierResidency::gpu_only(gpu_flat)
        }
    }

    /// Most any worker has reported for a prefix, or zero with nothing measured.
    fn cached_max(&self, prefix: Option<&String>) -> usize {
        prefix
            .and_then(|p| self.residency.get(p))
            .map(|by_worker| {
                by_worker
                    .values()
                    .map(|(tokens, _)| *tokens)
                    .max()
                    .unwrap_or(0)
            })
            .unwrap_or(0)
    }

    /// Tokens a specific worker reported having cached for this prefix.
    fn cached_tokens(&self, prefix: Option<&String>, worker: &str) -> usize {
        prefix
            .and_then(|p| self.residency.get(p))
            .and_then(|by_worker| by_worker.get(worker))
            .map(|(tokens, _)| *tokens)
            .unwrap_or(0)
    }
}

fn remember(map: &mut HashMap<String, Entry>, key: String, worker: &str, now: Instant) {
    if map.len() >= MAX_ENTRIES && !map.contains_key(&key) {
        if let Some(oldest) = map
            .iter()
            .min_by_key(|(_, e)| e.seen)
            .map(|(k, _)| k.clone())
        {
            map.remove(&oldest);
        }
    }
    map.insert(
        key,
        Entry {
            worker: worker.to_owned(),
            seen: now,
        },
    );
}

impl ReplicaSet {
    pub(super) fn slots(&self, node: &Node) -> usize {
        let capacity = node.settings.read().unwrap().capacity;
        if capacity == 0 {
            self.max_inflight
        } else {
            capacity
        }
    }

    /// Explicit target, healthy session pin, recent prefix, role, normalized
    /// load, weighted session allocation, then measured TTFT. Saturated pools
    /// refuse admission; existing pins tolerate up to twice their worker's slots
    /// to keep short tool gaps from repeatedly causing expensive re-prefills.
    /// Selection and lease acquisition are serialized, preventing oversubscription
    /// from simultaneous new sessions. Exclusions bound pre-connect failover.
    pub fn pick_agent(
        &self,
        hints: &RoutingHints,
        excluded: &HashSet<String>,
        now: Instant,
    ) -> Option<Lease> {
        let inner = self.inner.read().unwrap();
        let mut state = self.scheduler.lock().unwrap();
        state.prune(now);
        let live = |n: &&Arc<Node>| serves(n, hints, excluded);
        let fits = |n: &&Arc<Node>| holds(n, hints);
        let free = |n: &&Arc<Node>| n.inflight.load(Ordering::Acquire) < self.slots(n);
        // Advertised context is a PREFERENCE, not a gate. While some live replica
        // advertises enough room the choice is restricted to those; when NONE does,
        // the request goes to the roomiest replica that is up instead of being
        // refused. A pool whose big replica is down must still answer: refusing
        // turned one node's absence into a total outage, which is what the estate
        // saw as 503 "no available replica for routing hints" on every turn.
        //
        // Vision stays a gate: a text-only engine cannot read an image at all, and
        // the catalog's vision_fallback is the right answer for that case. An
        // explicit target also stays fail-closed — it names one replica, so
        // silently sending the request elsewhere would answer a different question.
        let roomy = inner
            .nodes
            .values()
            .any(|n| live(&n) && fits(&n) && free(&n));
        // A request with a cache partition is kept off a replica whose prefix cache
        // shares across partitions (`cache_salt: false`) while any replica that walls
        // it off is up and can hold it, busy or not: it waits for that replica's slot
        // rather than spill to a cache another org's prompts read. Room comes first —
        // a request only the shared replica can hold is served there, as is every
        // request while no walled replica is up, so isolation never becomes an outage.
        let walled = hints.partitioned
            && inner
                .nodes
                .values()
                .any(|n| live(&n) && (!roomy || fits(&n)) && walls(n, hints));
        let healthy =
            |n: &&Arc<Node>| live(n) && (!roomy || fits(n)) && (!walled || walls(n, hints));
        let available = |n: &&Arc<Node>| healthy(n) && free(n);
        let targetable = |n: &&Arc<Node>| live(n) && fits(n) && free(n);
        let mut selected = None;
        if let Some(target) = &hints.target {
            // A target is a configured ID, never a caller-supplied URL. Inside
            // this pool it is a demand: held slots mean wait, absent means the
            // caller pinned a box that does not serve this model, and answering
            // an in-range request with 503 there loses both the request and the
            // locality the pin was chasing. Residency below still prefers it.
            selected = inner.nodes.get(target).filter(targetable).cloned();
            if selected.is_none() && inner.nodes.contains_key(target) {
                return None;
            }
        }
        let node_est = |n: &Arc<Node>, model: &crate::bidaw::BidawCostModel, s: &SchedulerState| {
            let settings = n.settings.read().unwrap();
            model.estimate(
                hints.required_tokens(&n.replica.id),
                s.effective_residency(hints.prefix.as_ref(), &n.replica.id),
                n.inflight.load(Ordering::Acquire),
                self.slots(n),
                s.ttft_ms(&n.replica.id),
                settings.weight,
            )
        };
        if selected.is_none() {
            if let Some(pin) = hints.session.as_ref().and_then(|s| state.sessions.get(s)) {
                selected = inner
                    .nodes
                    .get(&pin.worker)
                    .filter(|n| {
                        let inf = n.inflight.load(Ordering::Acquire);
                        let cap = self.slots(n);
                        if !healthy(n) || inf >= cap.saturating_mul(2) {
                            return false;
                        }
                        if let Some(model) = &state.bidaw {
                            if inf >= cap {
                                let pin_ms = node_est(n, model, &state).total_ttft_ms;
                                let alt_better = inner
                                    .nodes
                                    .values()
                                    .filter(|m| m.replica.id != n.replica.id && available(m))
                                    .any(|m| {
                                        model.bucket(node_est(m, model, &state).total_ttft_ms)
                                            < model.bucket(pin_ms)
                                    });
                                if alt_better {
                                    return false;
                                }
                            }
                        }
                        true
                    })
                    .cloned();
            }
        }
        if selected.is_none() {
            let hinted = hints.prefix.as_ref().and_then(|p| state.prefixes.get(p));
            let mut sessions: HashMap<&str, usize> = HashMap::new();
            for e in state.sessions.values() {
                *sessions.entry(&e.worker).or_default() += 1;
            }
            // Stable ID breaks exact ties, independent of HashMap iteration order.
            let rank = |n: &Arc<Node>| {
                let settings = n.settings.read().unwrap().clone();
                let measured = state.cached_tokens(hints.prefix.as_ref(), &n.replica.id);
                let tiered_total = state
                    .effective_residency(hints.prefix.as_ref(), &n.replica.id)
                    .total_tokens();
                // A worker holding more of this prefix wins outright when Bidaw cost
                // scheduling is off; when Bidaw is enabled, expected TTFT leads and
                // residency/role/load break ties within the same latency quantum.
                let cache = measured > 0
                    || tiered_total > 0
                    || (state.cached_max(hints.prefix.as_ref()) == 0
                        && hinted.is_some_and(|e| e.worker == n.replica.id));
                let role = hints
                    .role
                    .as_ref()
                    .is_some_and(|r| settings.roles.contains(r));
                // Only meaningful once the preference is relaxed: smaller is better,
                // and an unlimited (0) ceiling is the roomiest there is.
                let room = if roomy || n.replica.max_context == 0 {
                    0
                } else {
                    usize::MAX - n.replica.max_context
                };
                let load = n.inflight.load(Ordering::Acquire) as f64 / self.slots(n) as f64;
                let allocation = (sessions.get(n.replica.id.as_str()).copied().unwrap_or(0) + 1)
                    as f64
                    / settings.weight as f64;
                // Without Bidaw the order is the original one: measured residency leads,
                // then room. With it, expected TTFT leads after room and the tiered
                // residency breaks ties within a latency bucket.
                let (lead, cost_bucket, residency) = match &state.bidaw {
                    Some(model) => (
                        std::cmp::Reverse(0),
                        model.bucket(node_est(n, model, &state).total_ttft_ms),
                        std::cmp::Reverse(tiered_total),
                    ),
                    None => (std::cmp::Reverse(measured), 0u64, std::cmp::Reverse(0)),
                };
                (
                    lead,
                    room,
                    cost_bucket,
                    residency,
                    !cache,
                    !role,
                    load,
                    allocation,
                    state.ttft_ms(&n.replica.id).unwrap_or(0.0),
                )
            };
            selected = inner
                .nodes
                .values()
                .filter(available)
                .min_by(|a, b| {
                    rank(a)
                        .partial_cmp(&rank(b))
                        .unwrap()
                        .then_with(|| a.replica.id.cmp(&b.replica.id))
                })
                .cloned();
        }
        let node = selected?;
        if let Some(session) = &hints.session {
            remember(&mut state.sessions, session.clone(), &node.replica.id, now);
        }
        Some(Lease::acquire(node))
    }

    /// Whether a refusal from [`Self::pick_agent`] is only held slots, and how
    /// many requests may then wait: the named target, or with none any replica,
    /// is up and could serve these hints. The proxy then waits for a release
    /// rather than fail a request a busy replica takes moments later, unless the
    /// replica's `queue` says otherwise (zero refuses at once). `usize::MAX` is
    /// the unbounded queue; `None` is no replica that could serve.
    pub fn queue(&self, hints: &RoutingHints, excluded: &HashSet<String>) -> Option<usize> {
        let inner = self.inner.read().unwrap();
        let limit = |n: &Arc<Node>| n.replica.queue.unwrap_or(usize::MAX);
        match hints.target.as_ref().and_then(|t| inner.nodes.get(t)) {
            Some(n) => (serves(n, hints, excluded) && holds(n, hints)).then(|| limit(n)),
            None => inner
                .nodes
                .values()
                .filter(|n| serves(n, hints, excluded))
                .map(limit)
                .max(),
        }
    }

    /// Only complete successful responses teach locality. Aborted/error streams
    /// do not claim reusable prefixes. Health transitions invalidate these hints.
    pub fn observe_completion(
        &self,
        worker: &str,
        hints: &RoutingHints,
        cached: Option<usize>,
        now: Instant,
    ) {
        let inner = self.inner.read().unwrap();
        if !inner
            .nodes
            .get(worker)
            .is_some_and(|n| n.healthy.load(Ordering::Acquire))
        {
            return;
        }
        let mut state = self.scheduler.lock().unwrap();
        state.prune(now);
        if let Some(prefix) = &hints.prefix {
            remember(&mut state.prefixes, prefix.clone(), worker, now);
            match cached {
                Some(tokens) => {
                    state
                        .residency
                        .entry(prefix.clone())
                        .or_default()
                        .insert(worker.to_owned(), (tokens, now));
                }
                // An engine that reports nothing records nothing: absence must
                // not read as a miss, or placement discards the hint it still has.
                None => {}
            }
        }
        if let Some(session) = &hints.session {
            if let Some(pin) = state.sessions.get_mut(session) {
                if pin.worker == worker {
                    pin.seen = now;
                }
            }
        }
    }

    pub fn observe_ttft(&self, worker: &str, elapsed: Duration) {
        let inner = self.inner.read().unwrap();
        if !inner
            .nodes
            .get(worker)
            .is_some_and(|n| n.healthy.load(Ordering::Acquire))
        {
            return;
        }
        let sample = elapsed.as_secs_f64() * 1000.0;
        self.scheduler
            .lock()
            .unwrap()
            .ttft
            .entry(worker.to_owned())
            .and_modify(|old| *old = 0.8 * *old + 0.2 * sample)
            .or_insert(sample);
    }

    /// Enable or disable Bidaw KV-residency and load-time cost scheduling on this pool.
    pub fn set_bidaw_model(&self, model: Option<crate::bidaw::BidawCostModel>) {
        self.scheduler.lock().unwrap().bidaw = model;
    }

    /// Record multi-tier KV prefix residency (GPU HBM, host DRAM, local NVMe) for `worker`.
    pub fn observe_tiered_residency(
        &self,
        worker: &str,
        prefix: &str,
        residency: crate::bidaw::KvTierResidency,
        now: Instant,
    ) {
        let inner = self.inner.read().unwrap();
        if !inner
            .nodes
            .get(worker)
            .is_some_and(|n| n.healthy.load(Ordering::Acquire))
        {
            return;
        }
        let mut state = self.scheduler.lock().unwrap();
        state.prune(now);
        if state.tiered.len() >= MAX_ENTRIES && !state.tiered.contains_key(prefix) {
            if let Some(oldest) = state
                .tiered
                .iter()
                .filter_map(|(k, by_w)| {
                    by_w.values().map(|(_, t)| *t).min().map(|t| (k.clone(), t))
                })
                .min_by_key(|(_, t)| *t)
                .map(|(k, _)| k)
            {
                state.tiered.remove(&oldest);
            }
        }
        remember(&mut state.prefixes, prefix.to_owned(), worker, now);
        // A tier snapshot is authoritative for GPU residency, including zero.
        // Keeping a prior positive completion count after offload makes Bidaw
        // count the same prefix twice and route to a fictitiously hot replica.
        state
            .residency
            .entry(prefix.to_owned())
            .or_default()
            .insert(worker.to_owned(), (residency.gpu_tokens, now));
        state
            .tiered
            .entry(prefix.to_owned())
            .or_default()
            .insert(worker.to_owned(), (residency, now));
    }

    /// Inspect the Bidaw TTFT decomposition for routing `hints` to `worker` at `now`.
    pub fn estimate_replica_ttft(
        &self,
        worker: &str,
        hints: &RoutingHints,
        now: Instant,
    ) -> Option<crate::bidaw::TieredEstimate> {
        let inner = self.inner.read().unwrap();
        let node = inner.nodes.get(worker)?;
        let mut state = self.scheduler.lock().unwrap();
        state.prune(now);
        let model = state.bidaw.unwrap_or_default();
        let settings = node.settings.read().unwrap();
        Some(model.estimate(
            hints.required_tokens(&node.replica.id),
            state.effective_residency(hints.prefix.as_ref(), &node.replica.id),
            node.inflight.load(Ordering::Acquire),
            self.slots(node),
            state.ttft_ms(&node.replica.id),
            settings.weight,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::replica::Replica;

    fn pool() -> ReplicaSet {
        let mut worker2 = Replica::new("http://worker-2:8080");
        worker2.capacity = 4;
        worker2.weight = 300;
        worker2.roles = vec!["main".into()];
        let mut worker1 = Replica::new("http://worker-1:8080");
        worker1.capacity = 2;
        worker1.roles = vec!["reviewer".into()];
        ReplicaSet::new([worker2, worker1], 8)
    }
    fn hints(session: &str) -> RoutingHints {
        RoutingHints {
            session: Some(session.into()),
            ..Default::default()
        }
    }

    #[test]
    fn context_capacity_overrides_pins_cache_roles_and_targets() {
        let mut worker2 = Replica::new("worker-2");
        worker2.max_context = 1_000_000;
        let mut worker1 = Replica::new("worker-1");
        worker1.max_context = 65_536;
        worker1.roles = vec!["reviewer".into()];
        let p = ReplicaSet::new([worker2, worker1], 8);
        let now = Instant::now();
        let mut h = hints("growing-session");
        h.role = Some("reviewer".into());
        h.prefix = Some("cached-prefix".into());
        h.approx_tokens = 65_536;
        assert_eq!(pick(&p, &h, now).id(), "worker-1");
        p.observe_completion("worker-1", &h, None, now);
        h.approx_tokens = 176_939;
        assert_eq!(pick(&p, &h, now).id(), "worker-2");
        h.target = Some("worker-1".into());
        assert!(p.pick_agent(&h, &HashSet::new(), now).is_none());
        h.target = None;
        h.approx_tokens = 1_000_000;
        assert_eq!(pick(&p, &h, now).id(), "worker-2");
        // Past every advertised ceiling the roomiest replica still answers rather
        // than the pool refusing: preference, not gate.
        h.approx_tokens += 1;
        assert_eq!(pick(&p, &h, now).id(), "worker-2");
        // The big replica being down is the case that used to 503 every request
        // whose context exceeded what remained. It now degrades onto worker-1.
        h.approx_tokens = 176_939;
        p.mark_unhealthy("worker-2");
        assert_eq!(pick(&p, &h, now).id(), "worker-1");
        // Nothing live is still a refusal — there is no replica to degrade onto.
        p.mark_unhealthy("worker-1");
        assert!(p.pick_agent(&h, &HashSet::new(), now).is_none());
    }

    #[test]
    fn context_preference_binds_while_any_replica_has_room() {
        // The relaxation must not leak into the ordinary case: while worker-2 can hold
        // the request, a request that does not fit worker-1 must never land there.
        let mut worker2 = Replica::new("worker-2");
        worker2.max_context = 1_000_000;
        worker2.capacity = 4;
        let mut worker1 = Replica::new("worker-1");
        worker1.max_context = 65_536;
        worker1.capacity = 4;
        let p = ReplicaSet::new([worker2, worker1], 8);
        let now = Instant::now();
        let mut h = hints("big-context");
        h.approx_tokens = 176_939;
        for _ in 0..4 {
            assert_eq!(pick(&p, &h, now).id(), "worker-2");
        }
    }

    fn shared_pool() -> ReplicaSet {
        let mut walled = Replica::new("worker-1");
        walled.capacity = 1;
        walled.max_context = 262_144;
        let mut shared = Replica::new("worker-2");
        shared.capacity = 4;
        shared.weight = 1000;
        shared.max_context = 655_360;
        shared.cache_salt = false;
        ReplicaSet::new([walled, shared], 8)
    }

    fn partitioned(session: &str) -> RoutingHints {
        RoutingHints {
            partitioned: true,
            ..hints(session)
        }
    }

    #[test]
    fn kv_isolation_a_partitioned_request_waits_for_a_walled_replica() {
        let p = shared_pool();
        let now = Instant::now();
        // Without a partition, weight decides and the shared cache is fine.
        assert_eq!(pick(&p, &hints("plain"), now).id(), "worker-2");
        // With one, the replica that honours cache_salt serves it...
        let held = pick(&p, &partitioned("acme-1"), now);
        assert_eq!(held.id(), "worker-1");
        // ...and while its one slot is held the next waits rather than spill onto
        // the cache other orgs' prompts are read from.
        assert!(p
            .pick_agent(&partitioned("acme-2"), &HashSet::new(), now)
            .is_none());
        assert!(p.queue(&partitioned("acme-2"), &HashSet::new()).is_some());
        drop(held);
        assert_eq!(pick(&p, &partitioned("acme-2"), now).id(), "worker-1");
    }

    #[test]
    fn kv_isolation_a_session_pinned_to_a_shared_cache_moves_once_it_is_partitioned() {
        let p = shared_pool();
        let now = Instant::now();
        let mut h = hints("agent");
        assert_eq!(pick(&p, &h, now).id(), "worker-2");
        h.partitioned = true;
        assert_eq!(pick(&p, &h, now).id(), "worker-1");
    }

    #[test]
    fn kv_isolation_the_shared_replica_still_serves_what_nothing_else_can() {
        let p = shared_pool();
        let now = Instant::now();
        // Only worker-2 holds a 300k-token request: room comes first.
        let mut big = partitioned("long");
        big.approx_tokens = 300_000;
        assert_eq!(pick(&p, &big, now).id(), "worker-2");
        // worker-1 down is not an outage for partitioned traffic.
        p.mark_unhealthy("worker-1");
        assert_eq!(pick(&p, &partitioned("outage"), now).id(), "worker-2");
        p.mark_healthy("worker-1");
        assert_eq!(pick(&p, &partitioned("back"), now).id(), "worker-1");
    }

    #[test]
    fn kv_isolation_cache_salt_defaults_on_and_round_trips() {
        let cfg: crate::replica::BalancerConfig = serde_yaml::from_str(
            "models:\n  m:\n  - id: worker-1\n    url: http://a\n  - id: worker-2\n    url: http://b\n    cache_salt: false\n",
        )
        .unwrap();
        assert!(
            cfg.models["m"][0].cache_salt,
            "an engine is taken to honour cache_salt unless the pool says not"
        );
        assert!(!cfg.models["m"][1].cache_salt);
        let yaml = serde_yaml::to_string(&cfg).unwrap();
        assert_eq!(
            yaml.matches("cache_salt").count(),
            1,
            "only the exception is written back: {yaml}"
        );
    }

    #[test]
    fn an_explicit_target_still_fails_closed_on_context() {
        // Degradation is for the pool's own choice. A caller naming one replica
        // gets that replica or an error, never a different one.
        let mut worker1 = Replica::new("worker-1");
        worker1.max_context = 65_536;
        let p = ReplicaSet::new([worker1], 8);
        let now = Instant::now();
        let mut h = hints("explicit");
        h.target = Some("worker-1".into());
        h.approx_tokens = 176_939;
        assert!(p.pick_agent(&h, &HashSet::new(), now).is_none());
    }
    #[test]
    fn images_skip_replicas_without_vision_even_when_pinned() {
        let worker2 = Replica::new("worker-2");
        let mut worker1 = Replica::new("worker-1");
        worker1.vision = false;
        worker1.roles = vec!["main".into()];
        let p = ReplicaSet::new([worker2, worker1], 8);
        let now = Instant::now();
        let mut h = hints("pasted-image");
        h.role = Some("main".into());
        assert_eq!(pick(&p, &h, now).id(), "worker-1");
        h.images = true;
        assert_eq!(pick(&p, &h, now).id(), "worker-2");
        p.mark_unhealthy("worker-2");
        assert!(p.pick_agent(&h, &HashSet::new(), now).is_none());
    }

    #[test]
    fn a_replica_bounds_the_queue_for_its_held_slots() {
        let none = HashSet::new();
        let mut local = Replica::new("local");
        local.capacity = 1;
        local.queue = Some(0);
        let p = ReplicaSet::new([local], 8);
        let now = Instant::now();
        let h = hints("a");
        let lease = pick(&p, &h, now);
        let other = hints("b");
        assert!(
            p.pick_agent(&other, &none, now).is_none(),
            "the slot is held"
        );
        assert_eq!(
            p.queue(&other, &none),
            Some(0),
            "and nobody may wait for it"
        );
        assert!(p.wait(0).is_none());
        drop(lease);

        let mut two = Replica::new("two");
        two.queue = Some(2);
        let q = ReplicaSet::new([two], 8);
        assert_eq!(q.queue(&h, &none), Some(2));
        let (a, b) = (q.wait(2), q.wait(2));
        assert!(a.is_some() && b.is_some());
        assert!(q.wait(2).is_none(), "two wait, the third is turned away");
        drop(a);
        assert!(q.wait(2).is_some(), "a place frees when a waiter leaves");

        let open = ReplicaSet::new([Replica::new("open")], 8);
        assert_eq!(
            open.queue(&h, &none),
            Some(usize::MAX),
            "unset: the long queue"
        );
        open.mark_unhealthy("open");
        assert_eq!(open.queue(&h, &none), None, "no replica that could serve");

        let mut text = Replica::new("text");
        text.vision = false;
        text.queue = Some(0);
        let t = ReplicaSet::new([text], 8);
        let mut image = hints("img");
        image.images = true;
        assert_eq!(
            t.queue(&image, &none),
            None,
            "an image skips a text-only replica"
        );
    }

    fn pick(pool: &ReplicaSet, h: &RoutingHints, now: Instant) -> Lease {
        pool.pick_agent(h, &HashSet::new(), now).unwrap()
    }

    #[test]
    fn weighted_sessions_and_sticky_failover() {
        let p = pool();
        let now = Instant::now();
        let mut counts = HashMap::new();
        for i in 0..400 {
            let h = hints(&format!("s{i}"));
            let l = pick(&p, &h, now);
            *counts.entry(l.id().to_string()).or_insert(0) += 1;
            assert_eq!(pick(&p, &h, now).id(), l.id());
        }
        assert_eq!(counts["http://worker-2:8080"], 300);
        assert_eq!(counts["http://worker-1:8080"], 100);
        let h = hints("failover");
        let original = pick(&p, &h, now).id().to_string();
        p.mark_unhealthy(&original);
        let replacement = pick(&p, &h, now).id().to_string();
        assert_ne!(replacement, original);
        p.mark_healthy(&original);
        assert_eq!(pick(&p, &h, now).id(), replacement);
    }

    #[test]
    fn cache_role_target_and_expiry() {
        let p = pool();
        let now = Instant::now();
        let mut h = hints("review");
        h.role = Some("reviewer".into());
        h.prefix = Some("org/model/prefix".into());
        assert_eq!(pick(&p, &h, now).id(), "http://worker-1:8080");
        p.observe_completion("http://worker-1:8080", &h, None, now);
        let mut other = hints("main");
        other.prefix = h.prefix.clone();
        other.role = Some("main".into());
        assert_eq!(
            pick(&p, &other, now).id(),
            "http://worker-1:8080",
            "cache before role"
        );
        other.target = Some("http://worker-2:8080".into());
        assert_eq!(pick(&p, &other, now).id(), "http://worker-2:8080");
        // A target naming something outside this pool is a preference, not a
        // demand: it cannot kill the request and cannot become an address.
        // Locality decides instead, and the pin is where the KV actually is.
        other.target = Some("http://unconfigured".into());
        assert_eq!(pick(&p, &other, now).id(), "http://worker-2:8080");
        h.session = Some("fresh".into());
        h.role = Some("main".into());
        assert_eq!(pick(&p, &h, now + SESSION_TTL).id(), "http://worker-2:8080");
    }

    /// Residency is what a TTL hint cannot be: proof, per worker, in tokens.
    #[test]
    fn measured_residency_outranks_a_stale_hint_and_dies_with_the_worker() {
        let p = pool();
        let now = Instant::now();
        let prefix = "org/model/40k-tool-schema";
        // worker-2 served this prefix and reported nothing, so it only holds a
        // hint. worker-1 reported 40k cached tokens for the same prefix, and it is
        // the lighter-weight box, so nothing but the measurement prefers it.
        let mut seen = hints("on-worker-2");
        seen.prefix = Some(prefix.into());
        p.observe_completion("http://worker-2:8080", &seen, None, now);
        let mut proven = seen.clone();
        proven.session = Some("on-worker-1".into());
        p.observe_completion("http://worker-1:8080", &proven, Some(40_000), now);
        let mut cold = seen.clone();
        cold.session = None;
        assert_eq!(
            pick(&p, &cold, now).id(),
            "http://worker-1:8080",
            "measured tokens beat both the hint and the weight"
        );
        // A health flip is a process restart: the blocks are gone, so the claim
        // must go with them and the surviving evidence decides.
        p.mark_unhealthy("http://worker-1:8080");
        p.mark_healthy("http://worker-1:8080");
        assert_eq!(
            pick(&p, &cold, now).id(),
            "http://worker-2:8080",
            "an invalidated worker cannot still claim residency"
        );
    }

    /// With Bidaw off the rank is the original one: a replica that proved it holds the
    /// prefix beats a roomier replica, even when no replica advertises enough context.
    #[test]
    fn default_rank_puts_measured_residency_before_context_room() {
        let mut big = Replica::new("http://big");
        big.max_context = 1_000_000;
        let mut small = Replica::new("http://small");
        small.max_context = 65_536;
        let p = ReplicaSet::new([big, small], 8);
        let now = Instant::now();
        let mut h = hints("seen");
        h.prefix = Some("org/model/prefix".into());
        h.approx_tokens = 2_000_000;
        p.observe_completion("http://small", &h, Some(40_000), now);
        h.session = None;
        assert_eq!(pick(&p, &h, now).id(), "http://small");
    }

    #[test]
    fn hard_admission_and_drop_release() {
        let p = Arc::new(pool());
        let now = Instant::now();
        let leases: Vec<_> = (0..6)
            .map(|i| pick(&p, &hints(&format!("s{i}")), now))
            .collect();
        assert!(p.pick_agent(&hints("new"), &HashSet::new(), now).is_none());
        drop(leases);
        assert!(p.pick_agent(&hints("new"), &HashSet::new(), now).is_some());
        let barrier = Arc::new(std::sync::Barrier::new(21));
        let handles: Vec<_> = (0..20)
            .map(|i| {
                let (p, barrier) = (p.clone(), barrier.clone());
                std::thread::spawn(move || {
                    let lease = p.pick_agent(&hints(&format!("parallel{i}")), &HashSet::new(), now);
                    barrier.wait();
                    lease
                })
            })
            .collect();
        barrier.wait();
        let leases: Vec<_> = handles
            .into_iter()
            .filter_map(|h| h.join().unwrap())
            .collect();
        assert_eq!(leases.len(), 6);
    }

    #[test]
    fn unhealthy_cache_is_invalidated_and_ttft_is_ewma() {
        let p = pool();
        let now = Instant::now();
        let h = RoutingHints {
            prefix: Some("p".into()),
            ..Default::default()
        };
        p.observe_completion("http://worker-1:8080", &h, None, now);
        p.observe_ttft("http://worker-1:8080", Duration::from_millis(100));
        p.observe_ttft("http://worker-1:8080", Duration::from_millis(200));
        assert_eq!(p.statuses()[0].ttft_ewma_ms, Some(120.0));
        p.mark_unhealthy("http://worker-1:8080");
        p.mark_healthy("http://worker-1:8080");
        assert_eq!(pick(&p, &h, now).id(), "http://worker-2:8080");
    }

    #[test]
    fn tier_snapshot_clears_stale_gpu_residency_after_offload_and_eviction() {
        let p = pool();
        let now = Instant::now();
        let worker = "http://worker-1:8080";
        let prefix = "org/model/prefix".to_owned();
        let h = RoutingHints {
            prefix: Some(prefix.clone()),
            ..Default::default()
        };
        p.observe_completion(worker, &h, Some(24_000), now);
        p.observe_tiered_residency(
            worker,
            &prefix,
            crate::bidaw::KvTierResidency {
                gpu_tokens: 0,
                host_tokens: 24_000,
                nvme_tokens: 0,
            },
            now + Duration::from_secs(1),
        );
        {
            let state = p.scheduler.lock().unwrap();
            let observed = state.effective_residency(Some(&prefix), worker);
            assert_eq!(observed.gpu_tokens, 0);
            assert_eq!(observed.host_tokens, 24_000);
            assert_eq!(observed.total_tokens(), 24_000);
            assert_eq!(state.cached_tokens(Some(&prefix), worker), 0);
        }
        p.observe_tiered_residency(
            worker,
            &prefix,
            crate::bidaw::KvTierResidency::gpu_only(0),
            now + Duration::from_secs(2),
        );
        let state = p.scheduler.lock().unwrap();
        assert_eq!(
            state
                .effective_residency(Some(&prefix), worker)
                .total_tokens(),
            0
        );
        assert_eq!(state.cached_tokens(Some(&prefix), worker), 0);
    }

    #[test]
    fn tables_are_bounded() {
        let mut m = HashMap::new();
        let now = Instant::now();
        for i in 0..MAX_ENTRIES + 1 {
            remember(
                &mut m,
                i.to_string(),
                "a",
                now + Duration::from_nanos(i as u64),
            );
        }
        assert_eq!(m.len(), MAX_ENTRIES);
        assert!(!m.contains_key("0"));
    }
}
