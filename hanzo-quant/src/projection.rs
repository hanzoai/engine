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

/// Runs `load` with single-threaded `hook` installed on this thread.
pub fn scope<R>(hook: Hook, load: impl FnOnce() -> R) -> R {
    let prev = HOOK.with(|h| h.borrow_mut().replace(hook));
    let out = load();
    HOOK.with(|h| *h.borrow_mut() = prev);
    out
}

/// Runs `load` with thread-safe `hook` installed on this thread (discoverable via
/// [`active_shared_hook`] so parallel layer loaders can re-install it on worker threads).
pub fn scope_shared<R>(hook: SharedHook, load: impl FnOnce() -> R) -> R {
    let prev = SHARED_HOOK.with(|h| h.borrow_mut().replace(hook));
    let out = load();
    SHARED_HOOK.with(|h| *h.borrow_mut() = prev);
    out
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
