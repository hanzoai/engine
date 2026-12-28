//! LiteRT-LM through `liblitert-lm`, the library of its own release. The
//! declarations follow `engine.h` and `conversation.h` of that release.
use crate::prompt;
use crate::row::{footprint, ms, unix, Opts, Sink};
use serde_json::{json, Value};
use std::ffi::{c_char, c_void, CStr, CString};
use std::ptr::{null, null_mut};
use std::sync::mpsc;
use std::time::Instant;

type H = *mut c_void;
type St = i32;

macro_rules! api {
    ($($name:ident: fn($($a:ty),*) -> $r:ty = $sym:literal;)*) => {
        struct Api { _lib: libloading::Library, $($name: unsafe extern "C" fn($($a),*) -> $r,)* }
        impl Api {
            fn open(path: &str) -> anyhow::Result<Self> {
                unsafe {
                    let lib = libloading::Library::new(path)?;
                    $(let $name = *lib.get::<unsafe extern "C" fn($($a),*) -> $r>($sym)?;)*
                    Ok(Api { _lib: lib, $($name,)* })
                }
            }
        }
    };
}

type Callback = unsafe extern "C" fn(*mut c_void, H);

api! {
    last_error: fn() -> *const c_char = b"litert_lm_get_last_error_message";
    log_level: fn(i32) -> () = b"litert_lm_set_min_log_level";
    input_create: fn(i32, *const c_void, usize, *mut H) -> St = b"litert_lm_input_data_create";
    input_delete: fn(H) -> St = b"litert_lm_input_data_delete";
    settings_create: fn(*const c_char, *const c_char, *const c_char, *const c_char, *mut H) -> St = b"litert_lm_engine_settings_create";
    set_max_tokens: fn(H, i32) -> St = b"litert_lm_engine_settings_set_max_num_tokens";
    set_dispatch: fn(H, *const c_char) -> St = b"litert_lm_engine_settings_set_litert_dispatch_lib_dir";
    set_cache: fn(H, *const c_char) -> St = b"litert_lm_engine_settings_set_cache_dir";
    set_images: fn(H, i32) -> St = b"litert_lm_engine_settings_set_max_num_images";
    set_spec: fn(H, bool) -> St = b"litert_lm_engine_settings_set_enable_speculative_decoding";
    enable_bench: fn(H) -> St = b"litert_lm_engine_settings_enable_benchmark";
    engine_create: fn(H, *mut H) -> St = b"litert_lm_engine_create";
    engine_delete: fn(H) -> St = b"litert_lm_engine_delete";
    tokenize: fn(H, *const c_char, *mut H) -> St = b"litert_lm_engine_tokenize";
    token_count: fn(H, *mut usize) -> St = b"litert_lm_tokenize_result_get_num_tokens";
    config_create: fn(*mut H) -> St = b"litert_lm_session_config_create";
    config_max: fn(H, i32) -> St = b"litert_lm_session_config_set_max_output_tokens";
    config_template: fn(H, bool) -> St = b"litert_lm_session_config_set_apply_prompt_template";
    config_sampler: fn(H, H) -> St = b"litert_lm_session_config_set_sampler_params";
    sampler_create: fn(i32, *mut H) -> St = b"litert_lm_sampler_params_create";
    sampler_top_k: fn(H, i32) -> St = b"litert_lm_sampler_params_set_top_k";
    sampler_temperature: fn(H, f32) -> St = b"litert_lm_sampler_params_set_temperature";
    session_create: fn(H, H, *mut H) -> St = b"litert_lm_engine_create_session";
    session_delete: fn(H) -> St = b"litert_lm_session_delete";
    session_clone: fn(H, *mut H) -> St = b"litert_lm_session_clone";
    prefill: fn(H, *const H, usize) -> St = b"litert_lm_session_run_prefill";
    decode: fn(H, *mut H) -> St = b"litert_lm_session_run_decode";
    score: fn(H, *const *const c_char, usize, bool, *mut H) -> St = b"litert_lm_session_run_text_scoring";
    response_score: fn(H, usize, *mut f32) -> St = b"litert_lm_responses_get_score_at";
    response_text: fn(H, usize, *mut *const c_char) -> St = b"litert_lm_responses_get_response_text_at";
    responses_delete: fn(H) -> St = b"litert_lm_responses_delete";
    conv_config_create: fn(*mut H) -> St = b"litert_lm_conversation_config_create";
    conv_config_session: fn(H, H) -> St = b"litert_lm_conversation_config_set_session_config";
    conv_create: fn(H, H, *mut H) -> St = b"litert_lm_conversation_create";
    conv_delete: fn(H) -> St = b"litert_lm_conversation_delete";
    conv_send: fn(H, *const c_char, *const c_char, H, Callback, *mut c_void) -> St = b"litert_lm_conversation_send_message_stream";
    chunk_text: fn(H, *mut *const c_char) -> St = b"litert_lm_stream_chunk_get_text";
    chunk_final: fn(H, *mut bool) -> St = b"litert_lm_stream_chunk_is_final";
    chunk_error: fn(H, *mut *const c_char) -> St = b"litert_lm_stream_chunk_get_error";
}

impl Api {
    fn check(&self, what: &str, status: St) -> anyhow::Result<()> {
        if status == 0 {
            return Ok(());
        }
        let p = unsafe { (self.last_error)() };
        let detail = if p.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
        };
        anyhow::bail!("{what}: status {status} {detail}")
    }
}

struct Session<'a> {
    api: &'a Api,
    h: H,
}

impl Drop for Session<'_> {
    fn drop(&mut self) {
        unsafe { (self.api.session_delete)(self.h) };
    }
}

impl<'a> Session<'a> {
    fn config(api: &Api, max_out: i32) -> anyhow::Result<H> {
        unsafe {
            let (mut c, mut s) = (null_mut(), null_mut());
            api.check("session config", (api.config_create)(&mut c))?;
            api.check("sampler", (api.sampler_create)(1, &mut s))?;
            api.check("top_k", (api.sampler_top_k)(s, 1))?;
            api.check("temperature", (api.sampler_temperature)(s, 0.0))?;
            api.check("config sampler", (api.config_sampler)(c, s))?;
            api.check("config max", (api.config_max)(c, max_out))?;
            api.check("config template", (api.config_template)(c, false))?;
            Ok(c)
        }
    }
    fn new(api: &'a Api, engine: H, max_out: i32) -> anyhow::Result<Self> {
        let c = Self::config(api, max_out)?;
        let mut h = null_mut();
        api.check("create session", unsafe {
            (api.session_create)(engine, c, &mut h)
        })?;
        Ok(Session { api, h })
    }
    fn fork(&self) -> anyhow::Result<Session<'a>> {
        let mut h = null_mut();
        self.api
            .check("clone", unsafe { (self.api.session_clone)(self.h, &mut h) })?;
        Ok(Session { api: self.api, h })
    }
    fn prefill(&self, text: &str) -> anyhow::Result<()> {
        let a = self.api;
        let mut data = null_mut();
        a.check("input", unsafe {
            (a.input_create)(0, text.as_ptr().cast(), text.len(), &mut data)
        })?;
        let status = unsafe { (a.prefill)(self.h, &data, 1) };
        unsafe { (a.input_delete)(data) };
        a.check("prefill", status)
    }
    fn decode(&self) -> anyhow::Result<String> {
        let a = self.api;
        let mut r = null_mut();
        a.check("decode", unsafe { (a.decode)(self.h, &mut r) })?;
        let mut p = null();
        let status = unsafe { (a.response_text)(r, 0, &mut p) };
        let text = if status == 0 && !p.is_null() {
            unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
        } else {
            String::new()
        };
        unsafe { (a.responses_delete)(r) };
        Ok(text)
    }
    fn score(&self, targets: &[CString]) -> anyhow::Result<usize> {
        let scores = self.scores(targets)?;
        Ok(1 + (1..scores.len()).fold(0, |b, i| if scores[i] > scores[b] { i } else { b }))
    }
    fn scores(&self, targets: &[CString]) -> anyhow::Result<Vec<f32>> {
        let a = self.api;
        let pointers: Vec<*const c_char> = targets.iter().map(|t| t.as_ptr()).collect();
        let mut r = null_mut();
        a.check("score", unsafe {
            (a.score)(self.h, pointers.as_ptr(), pointers.len(), false, &mut r)
        })?;
        let mut scores = Vec::with_capacity(targets.len());
        for i in 0..targets.len() {
            let mut v = 0f32;
            a.check("score at", unsafe { (a.response_score)(r, i, &mut v) })?;
            scores.push(v);
        }
        unsafe { (a.responses_delete)(r) };
        Ok(scores)
    }
}

struct Stream<'a> {
    api: &'a Api,
    tx: mpsc::Sender<(String, bool, Option<String>)>,
}

unsafe extern "C" fn on_chunk(data: *mut c_void, chunk: H) {
    let s = unsafe { &*(data as *const Stream) };
    let read = |f: unsafe extern "C" fn(H, *mut *const c_char) -> St| {
        let mut p = null();
        (unsafe { f(chunk, &mut p) } == 0 && !p.is_null())
            .then(|| unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
    };
    let mut last = false;
    unsafe { (s.api.chunk_final)(chunk, &mut last) };
    let _ = s.tx.send((
        read(s.api.chunk_text).unwrap_or_default(),
        last,
        read(s.api.chunk_error).filter(|e| !e.is_empty()),
    ));
}

/// One image question in a fresh conversation; returns (milliseconds, answer).
fn look(api: &Api, engine: H, image: &str, i: usize) -> anyhow::Result<(f64, String)> {
    let message = CString::new(
        json!({"role": "user", "content": [
            {"type": "image", "path": image},
            {"type": "text", "text": format!("{} ({i})", prompt::LOOK)}]})
        .to_string(),
    )?;
    let session = Session::config(api, 48)?;
    api.check("config template", unsafe {
        (api.config_template)(session, true)
    })?;
    let mut cc = null_mut();
    api.check("conversation config", unsafe {
        (api.conv_config_create)(&mut cc)
    })?;
    api.check("conversation session", unsafe {
        (api.conv_config_session)(cc, session)
    })?;
    let t = Instant::now();
    let mut conv = null_mut();
    api.check("conversation", unsafe {
        (api.conv_create)(engine, cc, &mut conv)
    })?;
    let (tx, rx) = mpsc::channel();
    let stream = Box::new(Stream { api, tx });
    let data = &*stream as *const Stream as *mut c_void;
    api.check("send", unsafe {
        (api.conv_send)(conv, message.as_ptr(), null(), null_mut(), on_chunk, data)
    })?;
    let mut text = String::new();
    loop {
        let (piece, last, error) = rx.recv_timeout(std::time::Duration::from_secs(600))?;
        if let Some(e) = error {
            anyhow::bail!("stream: {e}");
        }
        text.push_str(&piece);
        if last {
            break;
        }
    }
    let took = ms(t);
    unsafe { (api.conv_delete)(conv) };
    drop(stream);
    Ok((took, text))
}

fn turns(template: &str, screen: &str, question: &str) -> (String, String) {
    match template {
        "gemma" => (
            format!("<|turn>system\n{screen}<turn|>\n<|turn>user\n"),
            format!("{question}<turn|>\n<|turn>model\n"),
        ),
        _ => (
            format!("<|im_start|>system\n{screen}<|im_end|>\n<|im_start|>user\n"),
            format!("{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"),
        ),
    }
}

fn count(api: &Api, engine: H, text: &str) -> usize {
    let Ok(c) = CString::new(text) else { return 0 };
    let (mut r, mut n) = (null_mut(), 0usize);
    unsafe {
        if (api.tokenize)(engine, c.as_ptr(), &mut r) == 0 {
            (api.token_count)(r, &mut n);
        }
    }
    n
}

/// Each case of a file of `{system, user, targets, answer}` rows: the candidates' scores and
/// the greedy continuation, one JSON line a case.
fn same(api: &Api, engine: H, o: &Opts) -> anyhow::Result<()> {
    let cases: Vec<Value> = serde_json::from_slice(&std::fs::read(o.get("cases")?)?)?;
    let text = |v: &Value| v.as_str().unwrap_or_default().to_string();
    let opener = o.or("opener", "");
    let mut prepared: Vec<(String, Session, String)> = Vec::new();
    for (row, case) in cases.iter().enumerate() {
        let system = text(&case["system"]);
        let at = match prepared.iter().position(|p| p.0 == system) {
            Some(at) => at,
            None => {
                let (prefix, _) = turns("gemma", &system, "");
                let session = Session::new(api, engine, o.num("tokens", 32) as i32)?;
                session.prefill(&prefix)?;
                prepared.push((system, session, prefix));
                prepared.len() - 1
            }
        };
        let (_, suffix) = turns("gemma", "", &text(&case["user"]));
        let suffix = suffix + opener;
        let targets = case["targets"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("a case has no targets"))?;
        let candidates = targets
            .iter()
            .map(|t| CString::new(text(t)))
            .collect::<Result<Vec<_>, _>>()?;
        let t = Instant::now();
        let branch = prepared[at].1.fork()?;
        branch.prefill(&suffix)?;
        let scores = branch.scores(&candidates)?;
        let took = ms(t);
        // A session of its own for the text: on the CPU backend a second branch of the
        // prepared one cannot be decoded.
        let whole = Session::new(api, engine, o.num("tokens", 32) as i32)?;
        whole.prefill(&(prepared[at].2.clone() + &suffix))?;
        let answer = whole.decode()?;
        let best = (1..scores.len()).fold(0, |b, i| if scores[i] > scores[b] { i } else { b });
        println!(
            "{}",
            json!({"case": row, "scores": scores, "pick": text(&targets[best]),
                "answer": case["answer"], "text": answer, "choose_ms": took})
        );
    }
    Ok(())
}

pub fn run(o: &Opts) -> anyhow::Result<()> {
    let api = Api::open(o.get("lib")?)?;
    unsafe { (api.log_level)(4) };
    let backend = o.get("backend")?;
    let template = o.get("template")?;
    let reps = o.num("reps", 20);
    let pid = std::process::id() as i32;
    let sink = Sink {
        base: json!({"runtime": "litert-lm", "model": o.get("model")?, "backend": backend, "tag": o.or("tag", ""), "sha256": o.get("sha")?, "build": o.get("build")?, "contention": o.or("contention", "none")}),
        out: o.get("out")?.into(),
    };
    let want_image = o.has("image");
    let engine = {
        let model = CString::new(o.get("model")?)?;
        let be = CString::new(backend)?;
        let vision = CString::new("gpu")?;
        let cache = CString::new(o.get("cache")?)?;
        let dispatch = CString::new(o.or("dispatch", ""))?;
        std::fs::create_dir_all(o.get("cache")?)?;
        let cached = std::fs::read_dir(o.get("cache")?)?.next().is_some();
        let t = Instant::now();
        let mut settings = null_mut();
        api.check("settings", unsafe {
            (api.settings_create)(
                model.as_ptr(),
                be.as_ptr(),
                if want_image { vision.as_ptr() } else { null() },
                null(),
                &mut settings,
            )
        })?;
        unsafe {
            api.check(
                "max tokens",
                (api.set_max_tokens)(settings, o.num("ctx", 4096) as i32),
            )?;
            api.check("cache", (api.set_cache)(settings, cache.as_ptr()))?;
            api.check("speculative", (api.set_spec)(settings, false))?;
            api.check("benchmark", (api.enable_bench)(settings))?;
            if want_image {
                api.check("images", (api.set_images)(settings, 1))?;
            }
            if o.0.contains_key("dispatch") {
                api.check("dispatch", (api.set_dispatch)(settings, dispatch.as_ptr()))?;
            }
        }
        let mut engine = null_mut();
        api.check("engine", unsafe {
            (api.engine_create)(settings, &mut engine)
        })?;
        let load = ms(t);
        let warm = Session::new(&api, engine, 1)?;
        let (p, s) = turns(template, &prompt::screen(1, 10), &prompt::question(0));
        warm.prefill(&(p + &s))?;
        warm.decode()?;
        let name = if cached { "load_warm" } else { "load_cold" };
        sink.emit(
            name,
            "ms",
            &[load],
            json!({"to_first_token_ms": ms(t), "image": want_image}),
            pid,
        );
        engine
    };
    if o.0.contains_key("cases") {
        same(&api, engine, o)?;
        unsafe { (api.engine_delete)(engine) };
        return Ok(());
    }
    let base = pid as usize * 1000;
    let choices: Vec<CString> = (1..=8)
        .map(|i| CString::new(i.to_string()))
        .collect::<Result<_, _>>()?;
    for (size, elements) in [("short", o.num("short", 70)), ("long", o.num("long", 170))] {
        if o.has("first") {
            let mut v = Vec::new();
            let mut tokens = 0;
            for i in 0..=reps {
                let (p, s) = turns(
                    template,
                    &prompt::screen(base + i + elements * 31, elements),
                    &prompt::question(i),
                );
                let text = p + &s;
                tokens = count(&api, engine, &text);
                let t = Instant::now();
                let session = Session::new(&api, engine, 1)?;
                session.prefill(&text)?;
                session.decode()?;
                if i > 0 {
                    v.push(ms(t));
                }
            }
            sink.emit(
                &format!("ttft_first_{size}"),
                "ms",
                &v,
                json!({"prompt_tokens": tokens}),
                pid,
            );
        }
        if o.has("prepared") || o.has("choice") {
            let screen = prompt::screen(base + 7 + elements, elements);
            let (prefix, _) = turns(template, &screen, "");
            let t = Instant::now();
            let prepared = Session::new(&api, engine, 1)?;
            prepared.prefill(&prefix)?;
            sink.emit(
                &format!("prepare_{size}"),
                "ms",
                &[ms(t)],
                json!({"prefix_tokens": count(&api, engine, &prefix)}),
                pid,
            );
            for cell in ["prepared", "choice"] {
                if !o.has(cell) {
                    continue;
                }
                let mut v = Vec::new();
                let mut failed = None;
                for i in 0..=reps {
                    let (_, suffix) = turns(template, &screen, &prompt::question(i));
                    let t = Instant::now();
                    let branch = prepared.fork().and_then(|b| {
                        b.prefill(&suffix)?;
                        if cell == "choice" {
                            b.score(&choices).map(|_| ())
                        } else {
                            b.decode().map(|_| ())
                        }
                    });
                    if let Err(e) = branch {
                        failed = Some(e.to_string());
                        break;
                    }
                    if i > 0 {
                        v.push(ms(t));
                    }
                }
                let name = if cell == "choice" {
                    "choice8"
                } else {
                    "ttft_prepared"
                };
                sink.emit(
                    &format!("{name}_{size}"),
                    "ms",
                    &v,
                    json!({"error": failed}),
                    pid,
                );
            }
        }
    }
    if o.has("decode") {
        let (mut v, mut counts) = (Vec::new(), Vec::new());
        for i in 0..=reps {
            let (p, s) = turns(
                template,
                &prompt::screen(base + 500 + i, o.num("short", 70)),
                prompt::LONG,
            );
            let session = Session::new(&api, engine, 256)?;
            session.prefill(&(p + &s))?;
            let t = Instant::now();
            let text = session.decode()?;
            let took = t.elapsed().as_secs_f64();
            let n = count(&api, engine, &text);
            if i > 0 && n > 1 {
                v.push(n as f64 / took);
                counts.push(n);
            }
        }
        sink.emit(
            "decode_256",
            "tok/s",
            &v,
            json!({"completion_tokens": counts}),
            pid,
        );
    }
    if o.has("energy") {
        let mut prepared = Vec::new();
        for w in &crate::cases::WINDOWS {
            let (prefix, _) = turns(template, &crate::cases::screen(w), "");
            let session = Session::new(&api, engine, 1)?;
            session.prefill(&prefix)?;
            prepared.push(session);
        }
        let one = |i: usize| -> anyhow::Result<bool> {
            let (w, g) = ((i / 8) % 5, i % 8);
            let (goal, answer) = crate::cases::WINDOWS[w].goals[g];
            let (_, suffix) = turns(template, "", &crate::cases::question(goal));
            let branch = prepared[w].fork()?;
            branch.prefill(&suffix)?;
            Ok(branch.score(&choices)? == answer)
        };
        let mut correct = 0;
        for i in 0..40 {
            correct += usize::from(one(i)?);
        }
        let seconds = o.num("seconds", 60) as u64;
        let (start, from) = (Instant::now(), unix());
        let mut v = Vec::new();
        while start.elapsed().as_secs() < seconds {
            let t = Instant::now();
            one(v.len())?;
            v.push(ms(t));
        }
        let to = unix();
        std::thread::sleep(std::time::Duration::from_secs(3));
        let idle_from = unix();
        std::thread::sleep(std::time::Duration::from_secs(o.num("idle", 60) as u64));
        let idle_to = unix();
        sink.emit("energy", "ms", &v, json!({"busy_from": from, "busy_to": to, "idle_from": idle_from, "idle_to": idle_to, "decisions": v.len(), "correct_of_40": correct}), pid);
    }
    if want_image {
        let mut v = Vec::new();
        let mut text = String::new();
        let mut failed: Option<Value> = None;
        for i in 0..=reps {
            match look(&api, engine, o.get("image")?, i) {
                Ok((took, answer)) => {
                    text = answer;
                    if i > 0 {
                        v.push(took);
                    }
                }
                Err(e) => {
                    failed = Some(e.to_string().into());
                    break;
                }
            }
        }
        sink.emit(
            "screenshot",
            "ms",
            &v,
            json!({"answer": text, "error": failed}),
            pid,
        );
    }
    sink.emit("peak_memory", "GiB", &[footprint(pid).0], json!({}), pid);
    unsafe { (api.engine_delete)(engine) };
    Ok(())
}
