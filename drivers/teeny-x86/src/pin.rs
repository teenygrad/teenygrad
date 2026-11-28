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

//! Pins launch threads to the fastest cores, on Windows.
//!
//! A hybrid CPU (P, E and low-power E cores) runs a launch at the pace of its slowest
//! thread, and the scheduler moves threads between core types. Windows names each
//! core's class through its CPU sets (`EfficiencyClass`, higher is faster), so thread
//! `i` of the pool gets the `i`-th fastest core to itself. WSL exposes no such
//! information, so elsewhere this does nothing. `TEENY_X86_PIN=0` turns it off.

/// Pins the calling thread to the `slot`-th fastest core (slot 0 is the pool's caller).
#[cfg(windows)]
pub fn pin_current_thread(slot: usize) {
    if std::env::var("TEENY_X86_PIN").is_ok_and(|v| v == "0") {
        return;
    }
    if let Some(&id) = fastest_cpu_sets().get(slot) {
        // Safety: a one-element array of a CPU set id this system reported.
        unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), &id, 1) };
    }
}

#[cfg(not(windows))]
pub fn pin_current_thread(_slot: usize) {}

/// Commits the top `bytes` of the calling thread's stack, on Windows.
///
/// Windows grows a stack one guard page at a time, and code built for Windows probes
/// each page of a large frame in order (`__chkstk`). teenyc's kernels are built for
/// Linux and do not, so a kernel frame bigger than a page on a fresh thread jumps past
/// the guard page and faults. Touching the stack here, in Rust code that does probe,
/// commits it before any kernel runs.
#[cfg(windows)]
pub fn commit_stack(bytes: usize) {
    #[inline(never)]
    fn touch(left: usize) {
        let page = [0u8; 16 * 1024];
        std::hint::black_box(&page);
        if left > page.len() {
            touch(left - page.len());
        }
    }
    touch(bytes);
}

#[cfg(not(windows))]
pub fn commit_stack(_bytes: usize) {}

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetSystemCpuSetInformation(info: *mut u8, len: u32, returned: *mut u32, process: isize, flags: u32) -> i32;
    fn SetThreadSelectedCpuSets(thread: isize, ids: *const u32, count: u32) -> i32;
    fn GetCurrentThread() -> isize;
}

/// CPU set ids, fastest class first (ties in id order).
#[cfg(windows)]
fn fastest_cpu_sets() -> &'static [u32] {
    static SETS: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();
    SETS.get_or_init(|| {
        let mut len = 0u32;
        // Safety: a size query, then a fill into a buffer of that size.
        unsafe { GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut len, 0, 0) };
        let mut buf = vec![0u8; len as usize];
        if unsafe { GetSystemCpuSetInformation(buf.as_mut_ptr(), len, &mut len, 0, 0) } == 0 {
            return Vec::new();
        }
        // SYSTEM_CPU_SET_INFORMATION: Size u32, Type u32, then for type 0 (a CPU set)
        // Id u32 at 8 and EfficiencyClass u8 at 18.
        let mut sets = Vec::new();
        let mut at = 0usize;
        while at + 20 <= len as usize {
            let size = u32::from_le_bytes(buf[at..at + 4].try_into().unwrap()) as usize;
            if size == 0 {
                break;
            }
            if u32::from_le_bytes(buf[at + 4..at + 8].try_into().unwrap()) == 0 {
                let id = u32::from_le_bytes(buf[at + 8..at + 12].try_into().unwrap());
                sets.push((std::cmp::Reverse(buf[at + 18]), id));
            }
            at += size;
        }
        sets.sort();
        sets.into_iter().map(|(_, id)| id).collect()
    })
}
