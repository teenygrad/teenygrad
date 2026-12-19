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

//! A maximum memory per memory domain (teenygrad#475).
//!
//! A limit is per domain, not per unit: units that share memory share its budget (the K3's
//! `x100` and `a100` groups both use the board's DRAM), and a CUDA GPU is a domain of its
//! own. Domains are named `host` and `<backend>:<device>` (`cuda:0`).
//!
//! Limits come from `TEENY_MEMORY` ([`MemoryLimits::from_env`]), such as
//! `host:12GiB,cuda:0:8GiB`, or the `memory=` option of an ahead-of-time build. A domain
//! with no limit is unlimited, as it is with none set.
//!
//! Every model's device memory is counted, per domain, in one ledger for the process, so the
//! models that share a device share its limit. A model reserves its weights and inputs
//! before allocating any of them, and fails then, with the breakdown, if they don't fit; its
//! buffer pool, arenas and captures grow against the same budget, and fail likewise rather
//! than ask the driver for memory the limit doesn't allow. What a model holds is released
//! when it is dropped.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Mutex;

use anyhow::{Context as _, Result, bail, ensure};
use teeny_core::device::topology::MemoryDomain;

/// What a GPU's driver and runtime take of its memory before any model's buffers: the
/// context, modules and graph memory. Counted once per GPU domain.
pub const DEVICE_OVERHEAD_BYTES: u64 = 256 << 20;

/// The name domain `domain` of backend `backend` goes by: `host`, or `cuda:0`.
pub fn domain_name(backend: &str, domain: MemoryDomain) -> String {
    match domain {
        MemoryDomain::Host => "host".to_string(),
        MemoryDomain::Device(index) => format!("{backend}:{index}"),
    }
}

/// Parses a size: a number of bytes, or a number with a `KiB`, `MiB`, `GiB` or `TiB` suffix
/// (`B` for bytes), such as `12GiB` or `1.5GiB`.
pub fn parse_size(text: &str) -> Result<u64> {
    let text = text.trim();
    let split = text
        .find(|c: char| !(c.is_ascii_digit() || c == '.'))
        .unwrap_or(text.len());
    let (number, unit) = text.split_at(split);
    let scale: u64 = match unit.trim() {
        "" | "B" => 1,
        "KiB" => 1 << 10,
        "MiB" => 1 << 20,
        "GiB" => 1 << 30,
        "TiB" => 1 << 40,
        other => bail!(
            "the size `{text}` has the unit `{other}`; write bytes, or KiB, MiB, GiB or TiB, \
             as `12GiB`"
        ),
    };
    let value: f64 = number
        .parse()
        .with_context(|| format!("the size `{text}` doesn't start with a number"))?;
    ensure!(
        value.is_finite() && value >= 0.0,
        "the size `{text}` is negative"
    );
    Ok((value * scale as f64).round() as u64)
}

/// A size for messages: `9.30 GiB`, `12.5 MiB`, or `640 B`.
pub fn gib(bytes: u64) -> String {
    if bytes >= 1 << 30 {
        format!("{:.2} GiB", bytes as f64 / (1u64 << 30) as f64)
    } else if bytes >= 1 << 20 {
        format!("{:.1} MiB", bytes as f64 / (1u64 << 20) as f64)
    } else {
        format!("{bytes} B")
    }
}

/// The most memory each domain may hold, by its name (`host`, `cuda:0`) or a backend's
/// (`cuda`, every device of it). Empty: every domain is unlimited.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MemoryLimits(Vec<(String, u64)>);

impl MemoryLimits {
    /// Parses `domain:size` pairs separated by commas, such as `host:12GiB,cuda:0:8GiB`. The
    /// size follows the last `:`.
    pub fn parse(spec: &str) -> Result<Self> {
        let mut limits = Vec::new();
        for pair in spec.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            let Some((domain, size)) = pair.rsplit_once(':') else {
                bail!(
                    "the memory limit `{pair}` has no `:`; write `<domain>:<size>`, as `cuda:0:8GiB`"
                );
            };
            let domain = domain.trim();
            ensure!(
                !domain.is_empty(),
                "the memory limit `{pair}` names no domain; write `<domain>:<size>`, as `host:12GiB`"
            );
            let bytes = parse_size(size).with_context(|| format!("the memory limit `{pair}`"))?;
            limits.push((domain.to_string(), bytes));
        }
        Ok(Self(limits))
    }

    /// The limits in `TEENY_MEMORY`; none when it is unset or empty.
    pub fn from_env() -> Result<Self> {
        match std::env::var("TEENY_MEMORY") {
            Ok(spec) => Self::parse(&spec).context("TEENY_MEMORY"),
            Err(_) => Ok(Self::default()),
        }
    }

    /// Whether no domain has a limit.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The limits, as `(domain, bytes)` pairs, in the order given.
    pub fn pairs(&self) -> &[(String, u64)] {
        &self.0
    }

    /// The limit for domain `domain` (`cuda:0`): its own, else its backend's (`cuda`); the
    /// last given wins. `None`: unlimited.
    pub fn limit(&self, domain: &str) -> Option<u64> {
        let backend = domain.split(':').next().unwrap_or(domain);
        let exact = self.0.iter().rev().find(|(d, _)| d == domain);
        exact
            .or_else(|| self.0.iter().rev().find(|(d, _)| d == backend))
            .map(|&(_, bytes)| bytes)
    }
}

impl fmt::Display for MemoryLimits {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let pairs: Vec<String> = self.0.iter().map(|(d, b)| format!("{d}:{b}B")).collect();
        f.write_str(&pairs.join(","))
    }
}

/// What every live model holds, per domain, by what it is (`weights`, `activations`).
static LEDGER: Mutex<BTreeMap<String, BTreeMap<&'static str, u64>>> = Mutex::new(BTreeMap::new());

fn ledger() -> std::sync::MutexGuard<'static, BTreeMap<String, BTreeMap<&'static str, u64>>> {
    // A panic while holding the lock leaves the counts as they were: still usable.
    LEDGER.lock().unwrap_or_else(|e| e.into_inner())
}

/// The bytes domain `domain` holds now, across every model, overhead included.
pub fn held(domain: &str) -> u64 {
    ledger().get(domain).map_or(0, |parts| parts.values().sum())
}

/// Memory one holder (a model, a capture, an arena) has reserved in a domain, released when
/// it is dropped.
#[derive(Debug, Default)]
pub struct Reservation {
    /// The domain's name; empty for one that counts nothing.
    domain: String,
    /// The domain's limit, `None` for unlimited.
    limit: Option<u64>,
    /// What this holder reserved, by what it is.
    parts: BTreeMap<&'static str, u64>,
}

impl Reservation {
    /// A reservation of nothing yet in `domain`, under `limit`. A GPU domain's
    /// [`DEVICE_OVERHEAD_BYTES`] is counted the first time any reservation names it.
    pub fn new(domain: &str, limit: Option<u64>) -> Self {
        // A device domain is `<backend>:<device>`; `host` has no driver overhead to count.
        if domain.contains(':') {
            ledger()
                .entry(domain.to_string())
                .or_default()
                .entry("overhead")
                .or_insert(DEVICE_OVERHEAD_BYTES);
        }
        Self {
            domain: domain.to_string(),
            limit,
            parts: BTreeMap::new(),
        }
    }

    /// Another reservation of nothing yet, in the same domain under the same limit: for
    /// something that outlives this holder's buffers, or is dropped before them.
    pub fn child(&self) -> Self {
        Self {
            domain: self.domain.clone(),
            limit: self.limit,
            parts: BTreeMap::new(),
        }
    }

    /// The domain's name.
    pub fn domain(&self) -> &str {
        &self.domain
    }

    /// The domain's limit, `None` for unlimited.
    pub fn limit(&self) -> Option<u64> {
        self.limit
    }

    /// The bytes this holder reserved.
    pub fn bytes(&self) -> u64 {
        self.parts.values().sum()
    }

    /// Reserves every `(what, bytes)` in `need`, or none of them if the domain would then
    /// hold more than its limit; the error names the domain, the limit and the need, by
    /// what it is.
    pub fn reserve(&mut self, need: &[(&'static str, u64)]) -> Result<()> {
        let adding: u64 = need.iter().map(|&(_, b)| b).sum();
        if self.domain.is_empty() || adding == 0 {
            return Ok(());
        }
        let mut ledger = ledger();
        let domain = ledger.entry(self.domain.clone()).or_default();
        let total: u64 = domain.values().sum::<u64>() + adding;
        if let Some(limit) = self.limit
            && total > limit
        {
            let mut by_what: BTreeMap<&'static str, u64> = domain.clone();
            for &(what, bytes) in need {
                *by_what.entry(what).or_default() += bytes;
            }
            let breakdown: Vec<String> = by_what
                .iter()
                .filter(|(_, b)| **b > 0)
                .map(|(what, b)| format!("{what} {}", gib(*b)))
                .collect();
            bail!(
                "{} needs {} ({}) but its memory limit (TEENY_MEMORY) allows {}",
                self.domain,
                gib(total),
                breakdown.join(", "),
                gib(limit)
            );
        }
        for &(what, bytes) in need {
            *domain.entry(what).or_default() += bytes;
            *self.parts.entry(what).or_default() += bytes;
        }
        Ok(())
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        if self.domain.is_empty() || self.parts.is_empty() {
            return;
        }
        let mut ledger = ledger();
        if let Some(domain) = ledger.get_mut(&self.domain) {
            for (what, bytes) in &self.parts {
                if let Some(held) = domain.get_mut(what) {
                    *held = held.saturating_sub(*bytes);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sizes_parse_with_binary_suffixes() {
        assert_eq!(parse_size("12GiB").unwrap(), 12 << 30);
        assert_eq!(parse_size("1.5 GiB").unwrap(), 3 << 29);
        assert_eq!(parse_size("512MiB").unwrap(), 512 << 20);
        assert_eq!(parse_size("4096").unwrap(), 4096);
        assert_eq!(parse_size("8B").unwrap(), 8);
        let err = parse_size("8GB").unwrap_err().to_string();
        assert!(err.contains("`GB`"), "{err}");
    }

    #[test]
    fn test_limits_parse_and_fall_back_to_the_backend() {
        let limits = MemoryLimits::parse("host:12GiB, cuda:0:8GiB, cuda:4GiB").unwrap();
        assert_eq!(limits.limit("host"), Some(12 << 30));
        assert_eq!(limits.limit("cuda:0"), Some(8 << 30));
        assert_eq!(limits.limit("cuda:1"), Some(4 << 30));
        assert_eq!(limits.limit("riscv:0"), None);
        assert!(MemoryLimits::parse("").unwrap().is_empty());
        assert!(MemoryLimits::parse("cuda").is_err());
        assert!(MemoryLimits::parse(":8GiB").is_err());
    }

    #[test]
    fn test_reservations_in_one_domain_share_its_limit_and_release_on_drop() {
        // A domain name no other test uses: the ledger is the process's.
        let domain = "host-test-share";
        let mut a = Reservation::new(domain, Some(100));
        let mut b = Reservation::new(domain, Some(100));
        a.reserve(&[("weights", 60)]).unwrap();
        let err = b
            .reserve(&[("weights", 30), ("activations", 20)])
            .unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains(domain) && msg.contains("weights") && msg.contains("activations"),
            "{msg}"
        );
        // A refused reservation takes nothing.
        assert_eq!(held(domain), 60);
        assert_eq!(b.bytes(), 0);
        b.reserve(&[("weights", 40)]).unwrap();
        assert_eq!(held(domain), 100);
        drop(a);
        assert_eq!(held(domain), 40);
        drop(b);
        assert_eq!(held(domain), 0);
    }

    #[test]
    fn test_no_limit_never_refuses() {
        let mut r = Reservation::new("host-test-unlimited", None);
        r.reserve(&[("weights", u64::MAX / 4)]).unwrap();
        assert_eq!(r.bytes(), u64::MAX / 4);
    }

    #[test]
    fn test_a_device_domain_counts_its_overhead_once() {
        let domain = "cuda-test:7";
        let a = Reservation::new(domain, None);
        let b = Reservation::new(domain, None);
        assert_eq!(held(domain), DEVICE_OVERHEAD_BYTES);
        drop((a, b));
        assert_eq!(held(domain), DEVICE_OVERHEAD_BYTES);
    }
}
