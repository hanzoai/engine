//! Fixed-depth recurrent attention for one request and layer. T may be a
//! device row handle. Keep GDN and any other recurrent state outside this cache.
//! Pass zero runs in the existing decoder. Only extra passes use this helper.
use std::collections::{HashSet, VecDeque};

pub const WINDOW: usize = 128;

#[derive(Debug, PartialEq, Eq)]
pub enum StepError<E> {
    Position,
    Depth,
    Selection,
    Evaluate(E),
}

pub struct LoopCache<T> {
    global: Vec<T>,
    local: Vec<VecDeque<T>>,
}

impl<T> LoopCache<T> {
    /// Extra passes only. Bypass the cache entirely for depth one.
    pub fn new(extra: usize) -> Self {
        Self {
            global: Vec::new(),
            local: (0..extra)
                .map(|_| VecDeque::with_capacity(WINDOW))
                .collect(),
        }
    }
    pub fn reset(&mut self) {
        self.global.clear();
        for bank in &mut self.local {
            bank.clear()
        }
    }
    pub fn position(&self) -> usize {
        self.global.len()
    }

    /// Reuse the unpadded pass-zero indices in their original order. Prepare
    /// each local row from the preceding pass output. The selected global row
    /// and a local row may refer to the same position. Commit only after all
    /// passes succeed. Callbacks must stage any external state separately.
    pub fn step<S, E>(
        &mut self,
        pos: usize,
        global: T,
        indices: &[usize],
        mut state: S,
        mut prepare: impl FnMut(usize, &S) -> Result<T, E>,
        mut evaluate: impl FnMut(usize, S, &[&T], &[&T]) -> Result<S, E>,
    ) -> Result<S, StepError<E>> {
        if pos != self.position() {
            return Err(StepError::Position);
        }
        if self.local.is_empty() {
            return Err(StepError::Depth);
        }
        let mut seen = HashSet::with_capacity(indices.len());
        if indices.is_empty() || indices.iter().any(|&i| i > pos || !seen.insert(i)) {
            return Err(StepError::Selection);
        }
        let selected: Vec<_> = indices
            .iter()
            .map(|&i| if i == pos { &global } else { &self.global[i] })
            .collect();
        let mut pending = Vec::with_capacity(self.local.len());
        for (i, bank) in self.local.iter().enumerate() {
            let row = prepare(i + 1, &state).map_err(StepError::Evaluate)?;
            let local: Vec<_> = bank
                .iter()
                .skip(usize::from(bank.len() == WINDOW))
                .chain(std::iter::once(&row))
                .collect();
            state = evaluate(i + 1, state, &selected, &local).map_err(StepError::Evaluate)?;
            pending.push(row);
        }
        self.global.push(global);
        for (bank, row) in self.local.iter_mut().zip(pending) {
            if bank.len() == WINDOW {
                bank.pop_front();
            }
            bank.push_back(row);
        }
        Ok(state)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn selection_is_causal_and_unique() {
        let mut c = LoopCache::new(1);
        for ids in [&[][..], &[1], &[0, 0]] {
            assert_eq!(
                c.step(0, 0, ids, (), |_, _| Ok::<_, ()>(0), |_, _, _, _| Ok(())),
                Err(StepError::Selection)
            );
        }
        assert_eq!(c.position(), 0);
    }
    #[test]
    fn wrap_reuse_and_reset() {
        let mut c = LoopCache::new(2);
        for p in 0..260 {
            let ids = if p == 0 { vec![0] } else { vec![p, 0] };
            let result = c
                .step(
                    p,
                    p,
                    &ids,
                    0,
                    |pass, &s| {
                        assert_eq!(pass, s + 1);
                        Ok::<_, ()>(1000 * pass + p)
                    },
                    |pass, s, g, l| {
                        assert!(g.iter().copied().copied().eq(ids.iter().copied()));
                        assert!(l
                            .iter()
                            .copied()
                            .copied()
                            .eq(((p + 1).saturating_sub(WINDOW)..=p).map(|x| 1000 * pass + x)));
                        Ok(s + 1)
                    },
                )
                .unwrap();
            assert_eq!(result, 2);
        }
        c.reset();
        assert_eq!(c.position(), 0);
        assert!(c.local.iter().all(VecDeque::is_empty));
    }
    #[test]
    fn failed_second_pass_can_retry() {
        let mut c = LoopCache::new(2);
        assert_eq!(
            c.step(
                0,
                1,
                &[0],
                (),
                |_, _| Ok(3),
                |p, _, _, _| if p == 2 { Err(4) } else { Ok(()) }
            ),
            Err(StepError::Evaluate(4))
        );
        assert!(c.local.iter().all(VecDeque::is_empty));
        assert!(c
            .step(0, 1, &[0], (), |_, _| Ok::<_, ()>(3), |_, _, _, _| Ok(()))
            .is_ok());
    }
}
