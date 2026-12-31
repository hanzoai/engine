//! Load-time hook over the projections a model builds, for training.
//!
//! Inside [`scope`] or [`scope_shared`], every projection `linear_no_bias` builds passes through
//! the hook with its checkpoint prefix, so a trainer can wrap it (frozen base with an input
//! gradient, plus LoRA). Models read [`training`] while loading to build the stateless,
//! differentiable variants. [`scope_shared`] uses a `Send + Sync` [`SharedHook`] so parallel
//! layer loaders (`rayon`) can propagate the active training context onto every worker thread.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use crate::QuantMethod;

/// Single-threaded `(checkpoint prefix, in_dim, out_dim, layer)` hook; a bank's dims are per expert.
pub type Hook = Rc<dyn Fn(&str, usize, usize, Arc<dyn QuantMethod>) -> Arc<dyn QuantMethod>>;

/// Thread-safe `(checkpoint prefix, in_dim, out_dim, layer)` hook propagated across parallel
/// `rayon` layer-loading worker threads.
pub type SharedHook =
    Arc<dyn Fn(&str, usize, usize, Arc<dyn QuantMethod>) -> Arc<dyn QuantMethod> + Send + Sync>;

thread_local! {
    static HOOK: RefCell<Option<Hook>> = const { RefCell::new(None) };
    static SHARED_HOOK: RefCell<Option<SharedHook>> = const { RefCell::new(None) };
}

struct HookGuard(Option<Hook>);

impl Drop for HookGuard {
    fn drop(&mut self) {
        let prev = self.0.take();
        HOOK.with(|h| *h.borrow_mut() = prev);
    }
}

struct SharedHookGuard(Option<SharedHook>);

impl Drop for SharedHookGuard {
    fn drop(&mut self) {
        let prev = self.0.take();
        SHARED_HOOK.with(|h| *h.borrow_mut() = prev);
    }
}

/// Runs `load` with single-threaded `hook` installed on this thread.
/// Restores the previous hook via RAII `Drop` even if `load` panics.
pub fn scope<R>(hook: Hook, load: impl FnOnce() -> R) -> R {
    let prev = HOOK.with(|h| h.borrow_mut().replace(hook));
    let _guard = HookGuard(prev);
    load()
}

/// Runs `load` with thread-safe `hook` installed on this thread (discoverable via
/// [`active_shared_hook`] so parallel layer loaders can re-install it on worker threads).
/// Restores the previous hook via RAII `Drop` even if `load` panics.
pub fn scope_shared<R>(hook: SharedHook, load: impl FnOnce() -> R) -> R {
    let prev = SHARED_HOOK.with(|h| h.borrow_mut().replace(hook));
    let _guard = SharedHookGuard(prev);
    load()
}

/// Returns the active [`SharedHook`] on this thread, if [`scope_shared`] is open.
pub fn active_shared_hook() -> Option<SharedHook> {
    SHARED_HOOK.with(|h| h.borrow().clone())
}

/// True while a [`scope`] or [`scope_shared`] is open on this thread.
pub fn training() -> bool {
    SHARED_HOOK.with(|h| h.borrow().is_some()) || HOOK.with(|h| h.borrow().is_some())
}

/// Passes `layer` through the active hook, if one is installed.
pub fn wrap(
    prefix: &str,
    in_dim: usize,
    out_dim: usize,
    layer: Arc<dyn QuantMethod>,
) -> Arc<dyn QuantMethod> {
    if let Some(hook) = SHARED_HOOK.with(|h| h.borrow().clone()) {
        return hook(prefix, in_dim, out_dim, layer);
    }
    let hook = HOOK.with(|h| h.borrow().clone());
    match hook {
        Some(hook) => hook(prefix, in_dim, out_dim, layer),
        None => layer,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scope_shared_and_scope_restore_hooks_on_panic() {
        assert!(!training());
        assert!(active_shared_hook().is_none());

        let shared: SharedHook = Arc::new(|_, _, _, layer| layer);
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            scope_shared(Arc::clone(&shared), || {
                assert!(training());
                assert!(active_shared_hook().is_some());
                panic!("simulated layer load panic inside scope_shared");
            });
        }));
        assert!(res.is_err());
        assert!(
            active_shared_hook().is_none(),
            "SHARED_HOOK must be cleared by Drop guard after panic"
        );
        assert!(
            !training(),
            "training() must be false after panic unwinds scope_shared"
        );

        let local: Hook = Rc::new(|_, _, _, layer| layer);
        let res_local = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            scope(Rc::clone(&local), || {
                assert!(training());
                panic!("simulated layer load panic inside scope");
            });
        }));
        assert!(res_local.is_err());
        assert!(
            !training(),
            "HOOK must be cleared by Drop guard after panic"
        );

        // Nested scope_shared panic must restore the outer shared hook cleanly.
        let outer_tag = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let outer_tag_c = Arc::clone(&outer_tag);
        let outer: SharedHook = Arc::new(move |_, _, _, layer| {
            outer_tag_c.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            layer
        });
        let inner: SharedHook = Arc::new(|_, _, _, layer| layer);
        scope_shared(Arc::clone(&outer), || {
            let nested = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                scope_shared(Arc::clone(&inner), || {
                    panic!("inner panic");
                });
            }));
            assert!(nested.is_err());
            assert!(active_shared_hook().is_some());
            assert!(Arc::ptr_eq(&active_shared_hook().unwrap(), &outer));
        });
        assert!(active_shared_hook().is_none());
        assert!(!training());
    }
}
