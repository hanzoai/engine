//! Target-side capture of the decoder-layer hidden states a parallel-block draft
//! (DSpark, DFlash) fuses into its context.

use std::collections::HashMap;
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Mutex,
};

use hanzo_ml::{DType, Result, Tensor};

static NEXT_CAPTURE_STREAM_ID: AtomicU64 = AtomicU64::new(1);

fn next_capture_stream_id() -> u64 {
    NEXT_CAPTURE_STREAM_ID.fetch_add(1, Ordering::Relaxed)
}

/// Default bound on concurrent per-sequence hidden-prefix buffers retained by
/// [`HiddenPrefixCapture`]. Overridable via [`HiddenPrefixCapture::set_max_seqs`].
pub const DEFAULT_MAX_CAPTURE_SEQS: usize = 32;

/// Smallest buffer an unbounded capture allocates, in rows.
const MIN_ROWS: usize = 256;

/// Captured hiddens of one sequence: every layer holds positions `start..end()`, one
/// `[rows, hidden]` tensor each, in the HF `hidden_states[i + 1]` convention (the output of
/// layer `i`).
#[derive(Clone)]
pub struct HiddenWindow {
    pub start: usize,
    pub layers: Vec<Tensor>,
    /// Monotonic identity for a contiguous monotonic prefix owned by `HiddenPrefixCapture`.
    /// `0` for standalone/synthetic windows (e.g. unit tests) that should fall back to value probes.
    pub stream_id: u64,
}

impl HiddenWindow {
    /// `layers` cover `start..`; a leading batch dim of 1 is squeezed.
    pub fn new(start: usize, layers: Vec<Tensor>) -> Result<Self> {
        let layers = layers
            .into_iter()
            .map(|t| match t.dims() {
                [1, _, _] => t.squeeze(0),
                [_, _] => Ok(t),
                other => hanzo_ml::bail!("unexpected hidden capture shape {other:?}"),
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            start,
            layers,
            stream_id: 0,
        })
    }

    /// One past the last position held.
    pub fn end(&self) -> Result<usize> {
        let rows = self.layers.first().map(|t| t.dim(0)).transpose()?;
        Ok(self.start + rows.unwrap_or(0))
    }

    /// Every layer's rows for positions `from..to`, which must lie inside the window.
    pub fn rows(&self, from: usize, to: usize) -> Result<Vec<Tensor>> {
        if from < self.start || to < from || to > self.end()? {
            hanzo_ml::bail!(
                "hidden window holds {}..{}, not {from}..{to}",
                self.start,
                self.end()?
            );
        }
        self.layers
            .iter()
            .map(|t| t.narrow(0, from - self.start, to - from))
            .collect()
    }
}

/// Confirmed-prefix hidden states keyed per `seq_id`, bounded by `max_seqs`.
///
/// Off by default (`layers_for` returns empty), so the non-speculative forward loop is
/// byte-identical. When enabled, each sequence owns an isolated [`SeqHiddenBuffer`]:
/// - Multi-sequence forwards slice each batch row `b` into `seqs[forward[b]]` at its own
///   start position with zero cross-sequence bleed.
/// - Each sequence truncates only its own buffer on rollback (rejected drafts) and slides
///   independently within the draft's reach.
/// - Paused or decode-graph-replayed forwards drop only the participating sequences' buffers
///   so stale rows never survive skipped capture steps while unrelated live sequences stay intact.
/// - `retain_seqs` explicitly evicts completed/preempted sequences; `max_seqs` bounds memory.
pub struct HiddenPrefixCapture {
    enabled: AtomicBool,
    forward_paused: AtomicBool,
    plan: Mutex<CaptureRequest>,
    state: Mutex<CaptureState>,
}

impl Default for HiddenPrefixCapture {
    fn default() -> Self {
        Self {
            enabled: AtomicBool::new(false),
            forward_paused: AtomicBool::new(false),
            plan: Mutex::new(CaptureRequest::default()),
            state: Mutex::new(CaptureState::new(DEFAULT_MAX_CAPTURE_SEQS)),
        }
    }
}

/// What a draft asks its target to capture.
#[derive(Clone, Default)]
pub struct CaptureRequest {
    /// The layers whose outputs the draft fuses (its checkpoint's `target_layer_ids`). Empty
    /// turns capture off.
    pub layers: Vec<usize>,
    /// Positions before its anchor the draft may read. `None` keeps the whole prefix.
    pub retain: Option<usize>,
    /// The dtype the draft computes in. Rows convert once, as they are appended, rather than
    /// the whole window on every draft. `None` keeps the target's dtype.
    pub dtype: Option<DType>,
}

#[derive(Default)]
struct SeqHiddenBuffer {
    /// One `[capacity, hidden]` buffer per captured layer; rows `..len` hold positions
    /// `start..start + len`.
    bufs: Vec<Tensor>,
    start: usize,
    len: usize,
    /// Monotonic identity bumped whenever rows are dropped, reseeded, or overwritten at or before
    /// the previous fold's start position.
    stream_id: u64,
    /// `first` of the previous `fold` for the current `stream_id`.
    last_fold_start: Option<usize>,
    /// Monotonic touch counter for LRU eviction when `seqs.len() > max_seqs`.
    last_touch: u64,
}

impl SeqHiddenBuffer {
    fn drop_rows(&mut self) {
        self.bufs.clear();
        self.start = 0;
        self.len = 0;
        self.stream_id = 0;
        self.last_fold_start = None;
    }

    fn fold_rows(
        &mut self,
        start_pos: usize,
        this_forward: Vec<Tensor>,
        retain: Option<usize>,
        dtype: Option<DType>,
        touch: u64,
    ) -> Result<()> {
        let HiddenWindow {
            start: mut first,
            layers: mut rows,
            ..
        } = HiddenWindow::new(start_pos, this_forward)?;
        let Some(mut added) = rows.first().map(|t| t.dim(0)).transpose()? else {
            return Ok(());
        };

        // A forward longer than the reach contributes only its tail, so only the tail converts.
        let tail = retain.filter(|keep| added > *keep);
        if let Some(keep) = tail {
            for t in rows.iter_mut() {
                *t = t.narrow(0, added - keep, keep)?;
            }
            first += added - keep;
            added = keep;
        }
        if let Some(dtype) = dtype {
            for t in rows.iter_mut() {
                *t = t.to_dtype(dtype)?;
            }
        }

        let fits = |buf: &Tensor, new: &Tensor| -> Result<bool> {
            Ok(buf.dtype() == new.dtype()
                && buf.device().same_device(new.device())
                && buf.dim(1)? == new.dim(1)?)
        };
        let mut same_shape = self.bufs.len() == rows.len();
        for (buf, new) in self.bufs.iter().zip(&rows) {
            same_shape &= fits(buf, new)?;
        }
        if !same_shape {
            self.drop_rows();
        }

        let reachable = tail.is_none()
            && !self.bufs.is_empty()
            && self.start <= first
            && first <= self.start + self.len;
        if reachable {
            self.len = first - self.start;
            if self.stream_id == 0
                || self
                    .last_fold_start
                    .is_some_and(|prev_first| first <= prev_first)
            {
                self.stream_id = next_capture_stream_id();
            }
        } else {
            self.start = first;
            self.len = 0;
            self.stream_id = next_capture_stream_id();
        }
        self.last_fold_start = Some(first);
        self.last_touch = touch;

        let capacity = self.bufs.first().map(|b| b.dim(0)).transpose()?;
        let needed = self.len + added;
        match (retain, capacity) {
            (_, Some(cap)) if needed <= cap => {}
            (Some(keep), Some(_)) => {
                let kept = keep - added;
                let from = self.len - kept.min(self.len);
                let kept = self.len - from;
                for buf in self.bufs.iter() {
                    buf.slice_set(&buf.narrow(0, from, kept)?.copy()?, 0, 0)?;
                }
                self.start += from;
                self.len = kept;
            }
            (_, cap) => {
                let rows_cap = match retain {
                    Some(keep) => 2 * keep,
                    None => needed.max(2 * cap.unwrap_or(0)).max(MIN_ROWS),
                };
                let live = self.len;
                let mut bufs = Vec::with_capacity(rows.len());
                for (k, new) in rows.iter().enumerate() {
                    let buf = Tensor::zeros((rows_cap, new.dim(1)?), new.dtype(), new.device())?;
                    if let (Some(old), true) = (self.bufs.get(k), live > 0) {
                        buf.slice_set(&old.narrow(0, 0, live)?.contiguous()?, 0, 0)?;
                    }
                    bufs.push(buf);
                }
                self.bufs = bufs;
            }
        }

        let at = self.len;
        for (buf, new) in self.bufs.iter().zip(&rows) {
            buf.slice_set(&new.contiguous()?, 0, at)?;
        }
        self.len += added;
        Ok(())
    }

    fn window(&self) -> Option<HiddenWindow> {
        if self.len == 0 {
            return None;
        }
        let layers = self
            .bufs
            .iter()
            .map(|buf| buf.narrow(0, 0, self.len))
            .collect::<Result<Vec<_>>>()
            .ok()?;
        Some(HiddenWindow {
            start: self.start,
            layers,
            stream_id: self.stream_id,
        })
    }
}

struct CaptureState {
    seqs: HashMap<usize, SeqHiddenBuffer>,
    /// Sequences the next forward runs, in exact batch-row order.
    forward: Vec<usize>,
    /// Optional per-row KV start positions matching `forward` for batched `fold` calls.
    forward_offsets: Vec<usize>,
    max_seqs: usize,
    touch_clock: u64,
}

impl CaptureState {
    fn new(max_seqs: usize) -> Self {
        Self {
            seqs: HashMap::new(),
            forward: Vec::new(),
            forward_offsets: Vec::new(),
            max_seqs: max_seqs.max(1),
            touch_clock: 0,
        }
    }

    fn clear_all(&mut self) {
        self.seqs.clear();
        self.forward.clear();
        self.forward_offsets.clear();
    }

    fn drop_forward_seqs(&mut self) {
        for id in &self.forward {
            self.seqs.remove(id);
        }
    }

    fn next_touch(&mut self) -> u64 {
        self.touch_clock = self.touch_clock.wrapping_add(1);
        self.touch_clock
    }

    fn evict_if_over_cap(&mut self, protect: &[usize]) {
        while self.seqs.len() > self.max_seqs {
            let victim = self
                .seqs
                .iter()
                .filter(|(id, _)| !protect.contains(id))
                .min_by_key(|(_, buf)| buf.last_touch)
                .map(|(&id, _)| id);
            match victim {
                Some(id) => {
                    self.seqs.remove(&id);
                }
                None => break,
            }
        }
    }
}

impl HiddenPrefixCapture {
    /// Capture what `request` names. All existing buffers are cleared so no sequence inherits
    /// another's rows across plan changes.
    pub fn request(&self, request: CaptureRequest) {
        self.enabled
            .store(!request.layers.is_empty(), Ordering::Relaxed);
        if let Ok(mut plan) = self.plan.lock() {
            *plan = request;
        }
        if let Ok(mut state) = self.state.lock() {
            state.clear_all();
        }
    }

    /// Cap the number of resident per-sequence hidden buffers (`>= 1`).
    pub fn set_max_seqs(&self, max_seqs: usize) {
        if let Ok(mut state) = self.state.lock() {
            state.max_seqs = max_seqs.max(1);
            let active = state.forward.clone();
            state.evict_if_over_cap(&active);
        }
    }

    /// Evict captured buffers for sequences no longer live (completed, canceled, or preempted).
    pub fn retain_seqs(&self, live: &[usize]) {
        if let Ok(mut state) = self.state.lock() {
            state.seqs.retain(|id, _| live.contains(id));
        }
    }

    /// Number of sequences currently holding captured buffers.
    pub fn tracked_seq_count(&self) -> usize {
        self.state.lock().map(|s| s.seqs.len()).unwrap_or(0)
    }

    /// Names the sequences the next forward runs (in batch-row order).
    ///
    /// For legacy callers that only announce IDs (without per-row offsets), multi-sequence
    /// forwards invalidate the participating sequences' buffers immediately so stale rows cannot
    /// outlive a decode-graph replay or scalar-offset `fold` call. Callers with per-row offsets
    /// should use [`Self::note_forward_with_offsets`] to enable batched multi-sequence capture.
    pub fn note_forward(&self, seq_ids: &[usize]) {
        if let Ok(mut state) = self.state.lock() {
            state.forward = seq_ids.to_vec();
            state.forward_offsets.clear();
            if seq_ids.len() != 1 {
                state.drop_forward_seqs();
            }
        }
    }

    /// Names the sequences AND their per-row KV start positions for the next forward, enabling
    /// isolated multi-sequence (`batch >= 1`) capture across all participating `seq_ids`.
    pub fn note_forward_with_offsets(&self, seq_ids: &[usize], start_positions: &[usize]) {
        if let Ok(mut state) = self.state.lock() {
            state.forward = seq_ids.to_vec();
            if seq_ids.len() == start_positions.len() {
                state.forward_offsets = start_positions.to_vec();
            } else {
                state.forward_offsets.clear();
                state.drop_forward_seqs();
            }
        }
    }

    /// Marks whether hidden capture is temporarily paused for the current forward (e.g. stand-down
    /// or batched CUDA decode graph replay). When `paused == true`, drops only the currently
    /// announced forward's sequences so they never read stale pre-gap hidden rows while leaving
    /// non-participating sequences untouched.
    pub fn set_forward_paused(&self, paused: bool) {
        self.forward_paused.store(paused, Ordering::Relaxed);
        if paused {
            if let Ok(mut state) = self.state.lock() {
                state.drop_forward_seqs();
            }
        }
    }

    /// Returns true if hidden capture is currently paused for the active forward.
    pub fn is_forward_paused(&self) -> bool {
        self.forward_paused.load(Ordering::Relaxed)
    }

    /// The layers to snapshot during a forward over `num_seqs` sequences:
    /// - Empty when capture is disabled or `num_seqs == 0`.
    /// - Empty (dropping only active forward sequences' buffers) when paused or when `num_seqs > 1`
    ///   without matching per-row `forward_offsets`.
    /// - Returns the configured layer list for single-sequence forwards (`num_seqs == 1`) and
    ///   properly announced multi-sequence forwards (`num_seqs > 1` with per-row offsets).
    pub fn layers_for(&self, num_seqs: usize) -> Vec<usize> {
        if !self.enabled.load(Ordering::Relaxed) || num_seqs == 0 {
            return Vec::new();
        }
        if self.forward_paused.load(Ordering::Relaxed) {
            if let Ok(mut state) = self.state.lock() {
                state.drop_forward_seqs();
            }
            return Vec::new();
        }
        if let Ok(mut state) = self.state.lock() {
            let batch_ready = if num_seqs == 1 {
                state.forward.len() == 1
            } else {
                state.forward.len() == num_seqs && state.forward_offsets.len() == num_seqs
            };
            if !batch_ready {
                state.drop_forward_seqs();
                return Vec::new();
            }
        }
        self.plan
            .lock()
            .map(|plan| plan.layers.clone())
            .unwrap_or_default()
    }

    /// Fold one forward's captured rows into the per-sequence buffer(s).
    ///
    /// When [`Self::note_forward_with_offsets`] announced a multi-sequence batch, this folds
    /// every batch row `b` into its own `seq_id` using `forward_offsets[b]`. For single-sequence
    /// forwards (`forward.len() == 1`), uses `start_pos`.
    pub fn fold(&self, start_pos: usize, this_forward: Vec<Tensor>) -> Result<()> {
        let offsets = {
            let Ok(state) = self.state.lock() else {
                return Ok(());
            };
            if state.forward.len() > 1 && state.forward_offsets.len() == state.forward.len() {
                state.forward_offsets.clone()
            } else {
                vec![start_pos]
            }
        };
        self.fold_batch(&offsets, this_forward)
    }

    /// Fold a batched forward (`B >= 1`) where `this_forward[k]` is `[B, query_len, hidden]`
    /// (or `[query_len, hidden]` when `B == 1`) and `start_positions[b]` is the KV start offset
    /// of sequence `b` in the current `forward` list.
    pub fn fold_batch(&self, start_positions: &[usize], this_forward: Vec<Tensor>) -> Result<()> {
        if this_forward.is_empty() {
            return Ok(());
        }
        let (retain, dtype) = self
            .plan
            .lock()
            .map(|plan| (plan.retain, plan.dtype))
            .unwrap_or((None, None));
        let Ok(mut state) = self.state.lock() else {
            return Ok(());
        };
        let batch = state.forward.len();
        if batch == 0 || start_positions.len() != batch {
            state.drop_forward_seqs();
            return Ok(());
        }
        let seq_ids = state.forward.clone();
        // Fail closed on non-rectangular batched tensors (e.g. ragged/varlen 2D prefill
        // `[total_tokens, hidden]` with `batch > 1`): drop only active forward sequences so
        // inference never errors and stale rows never bleed across sequences.
        for layer_tensor in &this_forward {
            let valid = match layer_tensor.dims() {
                [b, _, _] if *b == batch => true,
                [_, _] if batch == 1 => true,
                _ => false,
            };
            if !valid {
                state.drop_forward_seqs();
                return Ok(());
            }
        }
        for (row, (&seq_id, &start_pos)) in seq_ids.iter().zip(start_positions.iter()).enumerate() {
            let mut row_layers = Vec::with_capacity(this_forward.len());
            for layer_tensor in &this_forward {
                let slice = match layer_tensor.dims() {
                    [b, _, _] if *b == batch => layer_tensor.narrow(0, row, 1)?.squeeze(0)?,
                    [_, _] if batch == 1 => layer_tensor.clone(),
                    _ => unreachable!("validated above"),
                };
                row_layers.push(slice);
            }
            let touch = state.next_touch();
            let buf = state.seqs.entry(seq_id).or_default();
            buf.fold_rows(start_pos, row_layers, retain, dtype, touch)?;
        }
        state.evict_if_over_cap(&seq_ids);
        Ok(())
    }

    /// Single-sequence compatibility accessor: returns the active sequence's window only when
    /// the last announced forward ran a single sequence (`forward.len() == 1`).
    pub fn hiddens(&self) -> Option<HiddenWindow> {
        let state = self.state.lock().ok()?;
        let &[seq_id] = state.forward.as_slice() else {
            return None;
        };
        state.seqs.get(&seq_id).and_then(SeqHiddenBuffer::window)
    }

    /// Returns the isolated captured window for `seq_id`, if held.
    pub fn hiddens_for_seq(&self, seq_id: usize) -> Option<HiddenWindow> {
        let state = self.state.lock().ok()?;
        state.seqs.get(&seq_id).and_then(SeqHiddenBuffer::window)
    }

    /// Returns one isolated captured window per `seq_id` in `seq_ids`, in exact batch order.
    pub fn hiddens_batch(&self, seq_ids: &[usize]) -> Vec<Option<HiddenWindow>> {
        let Ok(state) = self.state.lock() else {
            return vec![None; seq_ids.len()];
        };
        seq_ids
            .iter()
            .map(|id| state.seqs.get(id).and_then(SeqHiddenBuffer::window))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hanzo_ml::Device;

    /// Rows of width 2: column 0 is `tag`, column 1 the row's absolute position, so both a
    /// row's origin and its place stay readable after truncation, sliding and regrowth.
    fn rows(tag: f32, from: usize, n: usize) -> Result<Tensor> {
        let data: Vec<f32> = (from..from + n).flat_map(|p| [tag, p as f32]).collect();
        Tensor::from_vec(data, (n, 2), &Device::Cpu)
    }

    /// Batched `[B, n, 2]` tensor where row `b` carries `(tags[b], starts[b] + t)`.
    fn batched_rows(tags: &[f32], starts: &[usize], n: usize) -> Result<Tensor> {
        let mut per_row = Vec::with_capacity(tags.len());
        for (&tag, &start) in tags.iter().zip(starts.iter()) {
            per_row.push(rows(tag, start, n)?.unsqueeze(0)?);
        }
        let refs: Vec<&Tensor> = per_row.iter().collect();
        Tensor::cat(&refs, 0)
    }

    /// `(start, tags, positions)` of the first captured layer for `window`.
    fn window_info(window: Option<HiddenWindow>) -> Result<(usize, Vec<f32>, Vec<usize>)> {
        let Some(window) = window else {
            return Ok((0, Vec::new(), Vec::new()));
        };
        let rows = window.layers[0].to_vec2::<f32>()?;
        Ok((
            window.start,
            rows.iter().map(|r| r[0]).collect(),
            rows.iter().map(|r| r[1] as usize).collect(),
        ))
    }

    fn held(capture: &HiddenPrefixCapture) -> Result<(usize, Vec<f32>, Vec<usize>)> {
        window_info(capture.hiddens())
    }

    fn capturing(retain: Option<usize>, seq: usize) -> HiddenPrefixCapture {
        let capture = HiddenPrefixCapture::default();
        capture.request(CaptureRequest {
            layers: vec![3],
            retain,
            dtype: None,
        });
        capture.note_forward(&[seq]);
        capture
    }

    #[test]
    fn off_by_default_and_captures_nothing() {
        let capture = HiddenPrefixCapture::default();
        assert!(capture.layers_for(1).is_empty());
        assert!(capture.hiddens().is_none());
    }

    #[test]
    fn one_sequence_seeds_extends_and_rolls_back() -> Result<()> {
        let capture = capturing(None, 7);
        assert_eq!(capture.layers_for(1), vec![3]);

        capture.fold(0, vec![rows(1.0, 0, 4)?])?; // prefill
        capture.fold(4, vec![rows(2.0, 4, 3)?])?; // verify forward: anchor + two drafts
        assert_eq!(held(&capture)?.1, vec![1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0]);

        // One draft was rejected: the next forward starts at 6 and drops the stale row.
        capture.fold(6, vec![rows(3.0, 6, 1)?])?;
        let (start, tags, positions) = held(&capture)?;
        assert_eq!(start, 0);
        assert_eq!(tags, vec![1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 3.0]);
        assert_eq!(positions, (0..7).collect::<Vec<_>>());
        Ok(())
    }

    #[test]
    fn another_sequence_never_inherits_the_buffer() -> Result<()> {
        let capture = capturing(None, 1);
        capture.fold(0, vec![rows(1.0, 0, 1000)?])?;

        capture.note_forward(&[2]);
        capture.fold(500, vec![rows(2.0, 500, 1)?])?;
        assert_eq!(
            held(&capture)?,
            (500, vec![2.0], vec![500]),
            "B spliced onto A's rows"
        );

        // A's own buffer remains intact and isolated under its own seq_id.
        let (a_start, a_tags, _) = window_info(capture.hiddens_for_seq(1))?;
        assert_eq!((a_start, a_tags.len()), (0, 1000));

        // B's own prefill from 0 is a legitimate seed.
        capture.fold(0, vec![rows(2.0, 0, 8)?])?;
        let (start, tags, _) = held(&capture)?;
        assert_eq!((start, tags.len()), (0, 8));
        Ok(())
    }

    #[test]
    fn a_multi_sequence_forward_without_offsets_drops_participating_buffers() -> Result<()> {
        let capture = capturing(None, 1);
        capture.fold(0, vec![rows(1.0, 0, 16)?])?;

        capture.note_forward(&[1, 2]);
        assert!(capture.layers_for(2).is_empty());
        assert!(
            capture.hiddens().is_none(),
            "a frozen buffer outlived an unannounced batched forward"
        );
        assert!(capture.hiddens_for_seq(1).is_none());

        // The survivor resumes alone mid-sequence: the window starts where it resumed.
        capture.note_forward(&[1]);
        capture.fold(17, vec![rows(1.0, 17, 1)?])?;
        assert_eq!(held(&capture)?, (17, vec![1.0], vec![17]));
        Ok(())
    }

    #[test]
    fn a_leading_batch_dim_of_one_is_squeezed() -> Result<()> {
        let capture = capturing(None, 1);
        capture.fold(0, vec![rows(1.0, 0, 5)?.unsqueeze(0)?])?;
        assert_eq!(capture.hiddens().unwrap().layers[0].dims(), &[5, 2]);
        Ok(())
    }

    #[test]
    fn a_bounded_capture_keeps_the_newest_positions() -> Result<()> {
        const KEEP: usize = 4;
        let capture = capturing(Some(KEEP), 1);

        capture.fold(0, vec![rows(1.0, 0, 10)?])?;
        assert_eq!(held(&capture)?, (6, vec![1.0; 4], vec![6, 7, 8, 9]));

        for pos in 10..40 {
            capture.fold(pos, vec![rows(2.0, pos, 1)?])?;
            let (start, _, positions) = held(&capture)?;
            assert!(positions.len() >= KEEP, "fewer than the reach at {pos}");
            assert_eq!(positions, (start..=pos).collect::<Vec<_>>(), "gap at {pos}");
        }
        Ok(())
    }

    #[test]
    fn a_bounded_capture_rolls_back() -> Result<()> {
        let capture = capturing(Some(6), 1);
        capture.fold(0, vec![rows(1.0, 0, 20)?])?;
        capture.fold(20, vec![rows(2.0, 20, 4)?])?;
        capture.fold(22, vec![rows(3.0, 22, 4)?])?;
        let (start, tags, positions) = held(&capture)?;
        assert_eq!(positions, (start..26).collect::<Vec<_>>());
        assert_eq!(&tags[tags.len() - 6..], &[2.0, 2.0, 3.0, 3.0, 3.0, 3.0]);

        capture.fold(3, vec![rows(4.0, 3, 1)?])?;
        assert_eq!(held(&capture)?, (3, vec![4.0], vec![3]));
        Ok(())
    }

    #[test]
    fn an_unbounded_capture_grows_without_losing_rows() -> Result<()> {
        let capture = capturing(None, 1);
        capture.fold(0, vec![rows(1.0, 0, MIN_ROWS - 1)?])?;
        for pos in MIN_ROWS - 1..3 * MIN_ROWS {
            capture.fold(pos, vec![rows(2.0, pos, 1)?])?;
        }
        let (start, _, positions) = held(&capture)?;
        assert_eq!(start, 0);
        assert_eq!(positions, (0..3 * MIN_ROWS).collect::<Vec<_>>());
        Ok(())
    }

    #[test]
    fn rows_are_held_in_the_dtype_the_draft_asked_for() -> Result<()> {
        let capture = HiddenPrefixCapture::default();
        capture.request(CaptureRequest {
            layers: vec![3],
            retain: Some(4),
            dtype: Some(DType::F16),
        });
        capture.note_forward(&[1]);

        capture.fold(0, vec![rows(1.0, 0, 10)?])?;
        capture.fold(10, vec![rows(2.0, 10, 1)?])?;
        let window = capture.hiddens().unwrap();
        assert_eq!(window.layers[0].dtype(), DType::F16);
        assert_eq!(window.start, 6);
        let positions: Vec<f32> = window.layers[0]
            .to_dtype(DType::F32)?
            .to_vec2::<f32>()?
            .iter()
            .map(|r| r[1])
            .collect();
        assert_eq!(positions, vec![6.0, 7.0, 8.0, 9.0, 10.0]);
        Ok(())
    }

    #[test]
    fn a_window_refuses_rows_it_does_not_hold() -> Result<()> {
        let window = HiddenWindow::new(10, vec![rows(1.0, 10, 5)?])?;
        assert_eq!(window.end()?, 15);
        assert_eq!(window.rows(12, 15)?[0].dim(0)?, 3);
        assert!(window.rows(9, 12).is_err());
        assert!(window.rows(12, 16).is_err());
        Ok(())
    }

    #[test]
    fn batched_capture_isolates_rows_per_seq_id_across_2_to_8_seqs() -> Result<()> {
        let capture = HiddenPrefixCapture::default();
        capture.request(CaptureRequest {
            layers: vec![19, 23],
            retain: Some(16),
            dtype: None,
        });
        capture.set_max_seqs(8);

        // Prefill 8 concurrent sequences at distinct initial offsets with distinct tags.
        let seq_ids: Vec<usize> = (101..=108).collect();
        let tags: Vec<f32> = (1..=8).map(|i| i as f32 * 10.0).collect();
        let starts = vec![0usize; 8];
        capture.note_forward_with_offsets(&seq_ids, &starts);
        assert_eq!(capture.layers_for(8), vec![19, 23]);
        let l0 = batched_rows(&tags, &starts, 4)?;
        let l1 = batched_rows(&tags, &starts, 4)?;
        capture.fold(0, vec![l0, l1])?;
        assert_eq!(capture.tracked_seq_count(), 8);

        // Verify batched verify step of width 4 at position 4 for all 8 sequences.
        let verify_starts = vec![4usize; 8];
        capture.note_forward_with_offsets(&seq_ids, &verify_starts);
        let vl0 = batched_rows(&tags, &verify_starts, 4)?;
        let vl1 = batched_rows(&tags, &verify_starts, 4)?;
        capture.fold(4, vec![vl0, vl1])?;

        // Next verify round: each sequence accepted a DIFFERENT number of drafts (0..3), so each
        // rolls back to a distinct offset (5, 6, 7, 8, 5, 6, 7, 8) in the SAME batched forward!
        let next_starts = vec![5, 6, 7, 8, 5, 6, 7, 8];
        let next_tags: Vec<f32> = tags.iter().map(|t| t + 1.0).collect();
        capture.note_forward_with_offsets(&seq_ids, &next_starts);
        let nl0 = batched_rows(&next_tags, &next_starts, 2)?;
        let nl1 = batched_rows(&next_tags, &next_starts, 2)?;
        capture.fold(5, vec![nl0, nl1])?;

        let windows = capture.hiddens_batch(&seq_ids);
        for (idx, (&seq_id, (&kept, &base_tag))) in seq_ids
            .iter()
            .zip(next_starts.iter().zip(tags.iter()))
            .enumerate()
        {
            let (start, got_tags, got_pos) = window_info(windows[idx].clone())?;
            assert_eq!(start, 0, "seq {seq_id} start");
            assert_eq!(
                got_pos,
                (0..kept + 2).collect::<Vec<_>>(),
                "seq {seq_id} pos"
            );
            let mut expected_tags = vec![base_tag; kept];
            expected_tags.extend([base_tag + 1.0; 2]);
            assert_eq!(
                got_tags, expected_tags,
                "seq {seq_id} suffered cross-sequence bleed or rollback drift"
            );
        }

        // Interleaved completion: evict even seq_ids; odd seq_ids keep intact buffers.
        let survivors = vec![101, 103, 105, 107];
        capture.retain_seqs(&survivors);
        assert_eq!(capture.tracked_seq_count(), 4);
        assert!(capture.hiddens_for_seq(102).is_none());
        assert!(capture.hiddens_for_seq(101).is_some());

        // Cap enforcement: lowering max_seqs to 2 evicts least-recently-touched non-active seqs.
        capture.set_max_seqs(2);
        assert!(capture.tracked_seq_count() <= 4);
        capture.note_forward_with_offsets(&[101, 103], &[7, 9]);
        capture.set_max_seqs(2);
        assert_eq!(capture.tracked_seq_count(), 2);
        assert!(capture.hiddens_for_seq(101).is_some());
        assert!(capture.hiddens_for_seq(103).is_some());
        Ok(())
    }

    #[test]
    fn paused_and_graph_replayed_multi_seq_forwards_drop_only_active_seqs() -> Result<()> {
        let capture = HiddenPrefixCapture::default();
        capture.request(CaptureRequest {
            layers: vec![3],
            retain: None,
            dtype: None,
        });

        // Seed 3 sequences independently.
        capture.note_forward_with_offsets(&[1, 2, 3], &[0, 0, 0]);
        capture.fold(0, vec![batched_rows(&[1.0, 2.0, 3.0], &[0, 0, 0], 4)?])?;
        assert_eq!(capture.tracked_seq_count(), 3);

        // A paused/graph-replayed batch running [1, 2] drops seqs 1 and 2 immediately so stale
        // rows never survive skipped capture steps, while unrelated seq 3 stays intact.
        capture.note_forward_with_offsets(&[1, 2], &[4, 4]);
        capture.set_forward_paused(true);
        assert!(capture.layers_for(2).is_empty());
        assert!(capture.hiddens_for_seq(1).is_none());
        assert!(capture.hiddens_for_seq(2).is_none());
        let (s3, t3, p3) = window_info(capture.hiddens_for_seq(3))?;
        assert_eq!((s3, t3, p3), (0, vec![3.0; 4], vec![0, 1, 2, 3]));
        Ok(())
    }
}
