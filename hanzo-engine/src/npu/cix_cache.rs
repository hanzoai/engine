//! Drops stale host cache lines of the buffers a CIX Sky1 NPU writes.

pub(crate) const AIPU_DEVICE: &str = "/dev/aipu";

const MIN_LIMIT_BYTES: usize = 1 << 20;

// A batch 8 BGE-M3 graph keeps its output in a 17 MB feature-map buffer.
const MIN_SEARCH_BYTES: usize = 64 << 20;

// `DC CIVAC` faults on an unmapped address, so no executor may release buffers while another walks them.
static NPU_BUFFERS: std::sync::Mutex<()> = std::sync::Mutex::new(());

// A panicking holder leaves no state behind, so poison is ignored.
pub(crate) fn lock_npu_buffers() -> std::sync::MutexGuard<'static, ()> {
    NPU_BUFFERS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

// Sweep limit once the output is located.
pub(crate) fn mapping_limit(output_bytes: usize) -> usize {
    output_bytes.saturating_mul(2).max(MIN_LIMIT_BYTES)
}

// Weights and constants sit in larger mappings; an output there counts as not located.
pub(crate) fn search_limit(output_bytes: usize) -> usize {
    output_bytes.saturating_mul(4).max(MIN_SEARCH_BYTES)
}

// A repeated byte or a second occurrence identifies nothing.
pub(crate) fn find_unique(haystacks: &[&[u8]], needle: &[u8]) -> Option<(usize, usize)> {
    if needle.is_empty() || needle.iter().all(|&b| b == needle[0]) {
        return None;
    }
    let finder = memchr::memmem::Finder::new(needle);
    let mut hit = None;
    for (index, haystack) in haystacks.iter().enumerate() {
        let mut from = 0;
        while let Some(pos) = finder.find(&haystack[from..]) {
            if hit.is_some() {
                return None;
            }
            hit = Some((index, from + pos));
            from += pos + 1;
        }
    }
    hit
}

/// # Safety
/// Every range must stay mapped, readable and unwritten by any thread or device during the call.
pub(crate) unsafe fn locate(ranges: &[(usize, usize)], needle: &[u8]) -> Option<(usize, usize)> {
    let slices: Vec<&[u8]> = ranges
        .iter()
        // SAFETY: the caller keeps each range mapped, readable and unchanged.
        .map(|&(start, end)| unsafe { std::slice::from_raw_parts(start as *const u8, end - start) })
        .collect();
    find_unique(&slices, needle).map(|(index, offset)| {
        let start = ranges[index].0 + offset;
        (start, start + needle.len())
    })
}

pub(crate) fn added(before: &[(usize, usize)], now: &[(usize, usize)]) -> Vec<(usize, usize)> {
    now.iter()
        .copied()
        .filter(|range| !before.contains(range))
        .collect()
}

pub(crate) fn covered(ranges: &[(usize, usize)], spot: (usize, usize)) -> bool {
    ranges
        .iter()
        .any(|&(start, end)| start <= spot.0 && spot.1 <= end)
}

pub(crate) fn sizes(ranges: &[(usize, usize)]) -> Vec<usize> {
    ranges.iter().map(|&(start, end)| end - start).collect()
}

pub(crate) fn device_ranges(maps: &str, device: &str, max_bytes: usize) -> Vec<(usize, usize)> {
    maps.lines()
        .filter_map(|line| {
            let mut fields = line.split_ascii_whitespace();
            let range = fields.next()?;
            let perms = fields.next()?;
            // The path follows offset, device and inode.
            let path = fields.nth(3)?;
            if path != device || !perms.starts_with('r') {
                return None;
            }
            let (start, end) = range.split_once('-')?;
            let start = usize::from_str_radix(start, 16).ok()?;
            let end = usize::from_str_radix(end, 16).ok()?;
            (start < end && end - start <= max_bytes).then_some((start, end))
        })
        .collect()
}

pub(crate) fn current_ranges(max_bytes: usize) -> std::io::Result<Vec<(usize, usize)>> {
    // Other mappings may carry path names that are not UTF-8.
    let maps = std::fs::read("/proc/self/maps")?;
    Ok(device_ranges_from_bytes(&maps, AIPU_DEVICE, max_bytes))
}

fn device_ranges_from_bytes(maps: &[u8], device: &str, max_bytes: usize) -> Vec<(usize, usize)> {
    device_ranges(&String::from_utf8_lossy(maps), device, max_bytes)
}

#[cfg(all(target_arch = "aarch64", target_os = "linux"))]
fn line_bytes() -> usize {
    let ctr: u64;
    // SAFETY: Linux lets EL0 read CTR_EL0 (or emulates the read).
    unsafe {
        core::arch::asm!("mrs {0}, ctr_el0", out(reg) ctr, options(nomem, nostack, preserves_flags));
    }
    // DminLine is the log2 of the smallest line in 4-byte words.
    4usize << ((ctr >> 16) & 0xf)
}

/// # Safety
/// Every range must stay mapped and readable during the call.
#[cfg(all(target_arch = "aarch64", target_os = "linux"))]
pub(crate) unsafe fn drop_cached_lines(ranges: &[(usize, usize)]) {
    let line = line_bytes();
    for &(start, end) in ranges {
        let mut addr = start & !(line - 1);
        while addr < end {
            // SAFETY: the caller keeps the range mapped; the instruction changes no data.
            unsafe {
                core::arch::asm!("dc civac, {0}", in(reg) addr, options(nostack, preserves_flags));
            }
            addr += line;
        }
    }
    // SAFETY: a barrier; it only waits for the maintenance above to finish.
    unsafe {
        core::arch::asm!("dsb sy", options(nostack, preserves_flags));
    }
}

/// # Safety
/// None; the signature matches the arm64 version.
#[cfg(not(all(target_arch = "aarch64", target_os = "linux")))]
pub(crate) unsafe fn drop_cached_lines(_ranges: &[(usize, usize)]) {}

#[cfg(test)]
mod tests {
    use super::*;

    const MAPS: &str = "\
aaaac2a50000-aaaac2a71000 r-xp 00000000 103:02 1311 /usr/bin/app
ffff5c000000-ffff9c204000 rw-s 00000000 00:05 630 /dev/aipu
ffff8043a000-ffff80441000 rw-s 00000000 00:05 630 /dev/aipu
ffff80441000-ffff80442000 -w-s 00000000 00:05 630 /dev/aipu
ffff80500000-ffff80600000 rw-s 00000000 00:05 630 /dev/aipu
ffff80700000-ffff80701000 rw-s 00000000 00:05 631 /dev/aipu2
ffff80800000-ffff80801000 rw-p 00000000 00:00 0
ffff80900000-ffff80901000 rw-s 00000000 00:05 630 /dev/aipu (deleted)
zzzz-ffff rw-s 00000000 00:05 630 /dev/aipu
ffff80a01000-ffff80a00000 rw-s 00000000 00:05 630 /dev/aipu
";

    #[test]
    fn device_ranges_keeps_small_readable_device_mappings() {
        assert_eq!(
            device_ranges(MAPS, AIPU_DEVICE, 1 << 20),
            vec![
                (0xffff_8043_a000, 0xffff_8044_1000),
                (0xffff_8050_0000, 0xffff_8060_0000),
                (0xffff_8090_0000, 0xffff_8090_1000),
            ]
        );
    }

    #[test]
    fn device_ranges_ignore_a_path_that_is_not_utf8() {
        let mut maps = b"aaaac2a50000-aaaac2a71000 r--p 00000000 103:02 9 /tmp/\xff\xfe\n".to_vec();
        maps.extend_from_slice(MAPS.as_bytes());
        assert_eq!(
            device_ranges_from_bytes(&maps, AIPU_DEVICE, 1 << 20),
            device_ranges(MAPS, AIPU_DEVICE, 1 << 20)
        );
    }

    #[test]
    fn device_ranges_applies_the_size_limit() {
        assert_eq!(
            device_ranges(MAPS, AIPU_DEVICE, 0x7000),
            vec![
                (0xffff_8043_a000, 0xffff_8044_1000),
                (0xffff_8090_0000, 0xffff_8090_1000),
            ]
        );
        assert_eq!(device_ranges(MAPS, AIPU_DEVICE, usize::MAX).len(), 4);
        assert!(device_ranges(MAPS, AIPU_DEVICE, 0).is_empty());
        assert!(device_ranges("", AIPU_DEVICE, usize::MAX).is_empty());
    }

    #[test]
    fn mapping_limit_follows_the_output_size() {
        assert_eq!(mapping_limit(2048), 1 << 20);
        assert_eq!(mapping_limit(3 << 20), 6 << 20);
        assert_eq!(mapping_limit(usize::MAX), usize::MAX);
    }

    #[test]
    fn search_limit_follows_the_output_size() {
        assert_eq!(search_limit(2048), 64 << 20);
        assert_eq!(search_limit(32 << 20), 128 << 20);
        assert_eq!(search_limit(usize::MAX), usize::MAX);
    }

    #[test]
    fn find_unique_needs_exactly_one_occurrence() {
        let a = [0u8, 1, 2, 3, 4, 5, 1, 2, 9];
        let b = [7u8, 7, 3, 4, 5, 7];
        assert_eq!(find_unique(&[&a, &b], &[2, 3, 4]), Some((0, 2)));
        assert_eq!(find_unique(&[&a, &b], &[5, 7]), Some((1, 4)));
        assert_eq!(find_unique(&[&a, &b], &[1, 2]), None);
        assert_eq!(find_unique(&[&a, &b], &[3, 4, 5]), None);
        assert_eq!(find_unique(&[&[1u8, 2, 1, 2, 1][..]], &[1, 2, 1]), None);
        assert_eq!(find_unique(&[&a, &b], &[9, 9, 1]), None);
        assert_eq!(find_unique(&[&b], &[0u8; 16]), None);
        assert_eq!(find_unique(&[&a, &b], &[]), None);
        assert_eq!(find_unique(&[&a, &b], &[7, 7]), None);
        assert_eq!(find_unique(&[], &[1, 2]), None);
    }

    #[test]
    fn locate_returns_the_address_range() {
        let low = vec![3u8; 4096];
        let mut high = vec![5u8; 8192];
        high[100..104].copy_from_slice(&[1, 2, 3, 4]);
        let ranges = [
            (low.as_ptr() as usize, low.as_ptr() as usize + low.len()),
            (high.as_ptr() as usize, high.as_ptr() as usize + high.len()),
        ];
        let start = high.as_ptr() as usize + 100;
        // SAFETY: both vectors stay alive and unchanged during the call.
        let spot = unsafe { locate(&ranges, &[1, 2, 3, 4]) };
        assert_eq!(spot, Some((start, start + 4)));
        assert!(covered(&ranges, (start, start + 4)));
        assert!(!covered(&ranges, (ranges[1].1 - 2, ranges[1].1 + 2)));
        assert!(!covered(&[], (start, start + 4)));
        assert_eq!(sizes(&ranges), vec![4096, 8192]);
        // SAFETY: as above.
        assert_eq!(unsafe { locate(&ranges, &[9, 9, 8]) }, None);
    }

    #[test]
    fn added_keeps_only_new_ranges() {
        let before = [(0x1000, 0x2000), (0x8000, 0x9000)];
        let now = [(0x1000, 0x2000), (0x3000, 0x5000), (0x8000, 0xa000)];
        // A range that grew is a different mapping.
        assert_eq!(
            added(&before, &now),
            vec![(0x3000, 0x5000), (0x8000, 0xa000)]
        );
        assert_eq!(added(&before, &before), vec![]);
        assert_eq!(added(&[], &now), now.to_vec());
        assert_eq!(added(&before, &[]), vec![]);
    }

    #[test]
    fn buffer_lock_survives_a_panic_in_a_holder() {
        let holder = std::thread::spawn(|| {
            let _guard = lock_npu_buffers();
            panic!("holder fails");
        });
        assert!(holder.join().is_err());
        drop(lock_npu_buffers());
        drop(lock_npu_buffers());
    }

    #[test]
    fn current_ranges_reads_this_process() {
        if cfg!(target_os = "linux") {
            assert!(current_ranges(usize::MAX).is_ok());
        }
    }

    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    #[test]
    fn drop_cached_lines_keeps_the_data() {
        let line = line_bytes();
        assert!(line.is_power_of_two() && (16..=2048).contains(&line));
        let data: Vec<u8> = (0..=250u8).cycle().take(3 * 4096 + 17).collect();
        let copy = data.clone();
        let start = data.as_ptr() as usize;
        // SAFETY: `data` stays alive and mapped during both calls.
        unsafe {
            drop_cached_lines(&[(start + 5, start + data.len())]);
            drop_cached_lines(&[]);
        }
        assert_eq!(data, copy);
    }
}
