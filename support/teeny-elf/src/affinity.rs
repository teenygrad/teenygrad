/*
 * Copyright (c) 2026 teenygrad (https://teenygrad.org).
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

//! The calling thread's CPU affinity, through glibc's `sched_setaffinity` and
//! `sched_getaffinity`, and CPU lists as Linux prints them.

/// Linux's `cpu_set_t`: 1024 CPUs.
type CpuSet = [u64; 16];

/// The CPUs a [`CpuSet`] holds.
const MAX_CPUS: usize = 1024;

unsafe extern "C" {
    fn sched_setaffinity(pid: i32, size: usize, mask: *const CpuSet) -> i32;
    fn sched_getaffinity(pid: i32, size: usize, mask: *mut CpuSet) -> i32;
}

/// Allows the calling thread to run on `cpus` only.
pub fn set(cpus: &[usize]) -> Result<(), String> {
    if cpus.is_empty() {
        return Err("sched_setaffinity: no CPUs to run on".to_string());
    }
    let mut mask: CpuSet = [0; 16];
    for &cpu in cpus {
        if cpu >= MAX_CPUS {
            return Err(format!(
                "sched_setaffinity: CPU {cpu} is past the {MAX_CPUS} a cpu_set_t holds"
            ));
        }
        mask[cpu / 64] |= 1 << (cpu % 64);
    }
    // Safety: `mask` is a `cpu_set_t`-sized buffer that outlives the call; pid 0 is the
    // calling thread.
    if unsafe { sched_setaffinity(0, size_of::<CpuSet>(), &mask) } != 0 {
        return Err(format!(
            "sched_setaffinity(CPUs {}): {}",
            format_cpu_list(cpus),
            std::io::Error::last_os_error()
        ));
    }
    Ok(())
}

/// The CPUs the calling thread may run on, in order.
pub fn get() -> Result<Vec<usize>, String> {
    let mut mask: CpuSet = [0; 16];
    // Safety: as for `set`; the kernel writes at most `size` bytes.
    if unsafe { sched_getaffinity(0, size_of::<CpuSet>(), &mut mask) } != 0 {
        return Err(format!(
            "sched_getaffinity: {}",
            std::io::Error::last_os_error()
        ));
    }
    Ok((0..MAX_CPUS)
        .filter(|&c| mask[c / 64] & (1 << (c % 64)) != 0)
        .collect())
}

/// The CPUs the process's main thread may run on: what the process was started with, such as
/// a `taskset` mask, whichever thread asks (`Cpus_allowed_list` in `/proc/self/status`).
pub fn process_cpus() -> Vec<usize> {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    status
        .lines()
        .find_map(|line| line.strip_prefix("Cpus_allowed_list:"))
        .map(parse_cpu_list)
        .unwrap_or_default()
}

/// A CPU list as Linux prints one, such as `0-3,8,10-11`. Malformed entries are skipped.
pub fn parse_cpu_list(list: &str) -> Vec<usize> {
    list.trim()
        .split(',')
        .filter(|r| !r.is_empty())
        .filter_map(|range| {
            let (lo, hi) = range.split_once('-').unwrap_or((range, range));
            Some(lo.trim().parse::<usize>().ok()?..=hi.trim().parse::<usize>().ok()?)
        })
        .flatten()
        .collect()
}

/// `cpus`, sorted, as Linux prints a CPU list: `0-3,8`.
pub fn format_cpu_list(cpus: &[usize]) -> String {
    let mut cpus = cpus.to_vec();
    cpus.sort_unstable();
    cpus.dedup();
    let mut ranges: Vec<String> = Vec::new();
    let mut i = 0;
    while i < cpus.len() {
        let start = cpus[i];
        while i + 1 < cpus.len() && cpus[i + 1] == cpus[i] + 1 {
            i += 1;
        }
        ranges.push(if cpus[i] == start {
            start.to_string()
        } else {
            format!("{start}-{}", cpus[i])
        });
        i += 1;
    }
    ranges.join(",")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cpu_lists_parse_ranges_and_singles() {
        assert_eq!(parse_cpu_list("0-3,8,10-11\n"), vec![0, 1, 2, 3, 8, 10, 11]);
        assert_eq!(parse_cpu_list("5"), vec![5]);
        assert_eq!(parse_cpu_list(""), Vec::<usize>::new());
    }

    #[test]
    fn test_cpu_lists_format_as_linux_prints_them() {
        assert_eq!(format_cpu_list(&[10, 0, 1, 2, 3, 8, 11]), "0-3,8,10-11");
        assert_eq!(format_cpu_list(&[]), "");
    }

    #[test]
    fn test_affinity_round_trips_on_this_thread() {
        std::thread::spawn(|| {
            let all = get().unwrap();
            assert!(!all.is_empty());
            set(&all[..1]).unwrap();
            assert_eq!(get().unwrap(), all[..1]);
            assert!(set(&[]).is_err());
            assert!(set(&[MAX_CPUS]).unwrap_err().contains("past the 1024"));
        })
        .join()
        .unwrap();
    }

    #[test]
    fn test_process_cpus_include_this_threads() {
        let process = process_cpus();
        assert!(!process.is_empty());
        let mine = std::thread::spawn(|| get().unwrap()).join().unwrap();
        assert!(mine.iter().all(|c| process.contains(c)));
    }
}
