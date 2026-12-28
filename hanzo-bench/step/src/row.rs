use std::collections::HashMap;
use std::io::Write;
use std::time::Instant;

pub struct Opts(pub HashMap<String, String>);

impl Opts {
    pub fn get(&self, k: &str) -> anyhow::Result<&str> {
        self.0
            .get(k)
            .map(String::as_str)
            .ok_or_else(|| anyhow::anyhow!("missing --{k}"))
    }
    pub fn or<'a>(&'a self, k: &str, d: &'a str) -> &'a str {
        self.0.get(k).map(String::as_str).unwrap_or(d)
    }
    pub fn num(&self, k: &str, d: usize) -> usize {
        self.0.get(k).and_then(|v| v.parse().ok()).unwrap_or(d)
    }
    pub fn has(&self, cell: &str) -> bool {
        self.or("cells", "first,prepared,choice,decode,image")
            .split(',')
            .any(|c| c == cell)
    }
}

pub fn load1() -> f64 {
    let mut l = [0f64; 3];
    unsafe { libc::getloadavg(l.as_mut_ptr(), 3) };
    l[0]
}

/// Lifetime peak and current physical footprint of a process, in GiB.
pub fn footprint(pid: i32) -> (f64, f64) {
    #[cfg(target_os = "macos")]
    unsafe {
        let mut info: libc::rusage_info_v4 = std::mem::zeroed();
        let ok = libc::proc_pid_rusage(pid, libc::RUSAGE_INFO_V4, &mut info as *mut _ as *mut _);
        if ok == 0 {
            let g = (1u64 << 30) as f64;
            return (
                info.ri_lifetime_max_phys_footprint as f64 / g,
                info.ri_phys_footprint as f64 / g,
            );
        }
    }
    let _ = pid;
    (f64::NAN, f64::NAN)
}

/// Nearest-rank percentile.
fn pct(sorted: &[f64], p: f64) -> f64 {
    let rank = ((p * sorted.len() as f64).ceil() as usize).clamp(1, sorted.len());
    sorted[rank - 1]
}

pub struct Sink {
    pub base: serde_json::Value,
    pub out: std::path::PathBuf,
}

impl Sink {
    pub fn emit(
        &self,
        cell: &str,
        unit: &str,
        samples: &[f64],
        extra: serde_json::Value,
        pid: i32,
    ) {
        let mut s = samples.to_vec();
        s.sort_by(f64::total_cmp);
        let (peak, now) = footprint(pid);
        let mut row = self.base.clone();
        let m = row.as_object_mut().expect("base is an object");
        m.insert("cell".into(), cell.into());
        m.insert("unit".into(), unit.into());
        m.insert("n".into(), s.len().into());
        if !s.is_empty() {
            m.insert("median".into(), pct(&s, 0.5).into());
            m.insert("p95".into(), pct(&s, 0.95).into());
        }
        m.insert("load1".into(), load1().into());
        m.insert("footprint_peak_gib".into(), peak.into());
        m.insert("footprint_now_gib".into(), now.into());
        m.insert("samples".into(), samples.to_vec().into());
        m.insert("extra".into(), extra);
        let line = row.to_string();
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.out)
        {
            let _ = writeln!(f, "{line}");
        }
        m_print(cell, unit, &s, peak);
    }
}

fn m_print(cell: &str, unit: &str, s: &[f64], peak: f64) {
    if s.is_empty() {
        println!("{cell}: no samples");
        return;
    }
    println!(
        "{cell}: median {:.1} p95 {:.1} {unit} n={} load {:.0} peak {:.2} GiB",
        pct(s, 0.5),
        pct(s, 0.95),
        s.len(),
        load1(),
        peak
    );
}

pub fn unix() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

pub fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}
