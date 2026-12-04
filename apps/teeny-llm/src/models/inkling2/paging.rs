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

//! Attention-aware paging of the full-attention layers' keys and values, so a context
//! far longer than the GPUs hold fits: every key lives in host memory, and the device
//! keeps a fixed **hot buffer** of the pages that matter to the current queries plus
//! the most recent tokens.
//!
//! Inkling-2 makes this cheap to do exactly where it is exact. Its attention has no
//! RoPE: position enters only through a relative bias over the last `rel_extent`
//! keys. A key further back than that contributes `q . k` and its value, whatever its
//! position. So the hot buffer can hold any set of old pages, packed together, followed
//! by the recent tokens in order, and the existing kernels read it as a shorter
//! sequence (a *virtual* length, [`Pager::vlen`]): attention over those keys is exact,
//! and only the choice of keys approximates the whole history. A context that fits
//! the hot buffer is not paged at all.
//!
//! Layout of the hot buffer, in rows:
//!
//! ```text
//! [ selected pages, in logical order | tail: logical tail .. len, contiguous | room ]
//! ```
//!
//! The tail is at least `recent` tokens, more than the bias reaches, so every key the
//! bias touches is where it expects. When the buffer fills, or a new turn's queries
//! arrive, the engine calls [`Pager::relayout`]: the rows not yet in host memory are
//! read back ([`Pager::flush_range`]), the pages are scored against the latest queries
//! and the buffer is rewritten from host memory.
//!
//! **Scoring** follows Quest: for each page, each channel's minimum and maximum key.
//! `sum_d max(q_d * min_d, q_d * max_d)` bounds `q . k` for every key in the page, so a
//! page that could hold a high-scoring key ranks high. Each query head's bounds, scaled
//! as attention scales its logits, become `exp(bound - best)`: the most attention the
//! page could take from that head, relative to the head's best page. A page's score is
//! the sum over every head of every paged layer, since one selection serves them all;
//! a head that sees every page alike adds the same to each, so it does not drown out
//! one that picks a page. The first
//! [`SINK_PAGES`] pages (the system prompt and instructions) are always kept.

/// Tokens a page holds.
pub const PAGE: usize = 256;

/// Leading pages always kept in the hot buffer: the start of the conversation, where
/// the instructions and tool definitions are.
pub const SINK_PAGES: usize = 4;

/// Where the hot buffer's rows come from: the selected pages, then the tail.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Layout {
    /// Selected pages, ascending, each before `tail`.
    pub pages: Vec<usize>,
    /// The first token of the tail, a page boundary.
    pub tail: usize,
}

/// The host side of paging for the full-attention cache slots.
pub struct Pager {
    /// Rows the hot buffer holds.
    pub hot: usize,
    /// Tokens of history the tail keeps after a relayout.
    recent: usize,
    /// Rows a relayout leaves free for the tokens that follow.
    growth: usize,
    /// Words a token's row takes (packed bf16 pairs).
    row_words: usize,
    /// Elements a row holds, `kv_heads * head_dim`.
    kv_row: usize,
    /// Each paged slot's keys and values for tokens `0 .. host_len`.
    host_k: Vec<Vec<f32>>,
    host_v: Vec<Vec<f32>>,
    /// Each paged slot's per-page key bounds: per complete page, `kv_row` minima then
    /// `kv_row` maxima.
    bounds: Vec<Vec<f32>>,
    /// Tokens whose rows are in host memory.
    pub host_len: usize,
    /// The hot buffer's layout, or `None` while it holds the sequence as it is.
    pub layout: Option<Layout>,
}

/// One copy between the hot buffer and the host: `rows` rows from hot row `hot_row`
/// and logical token `token` on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub hot_row: usize,
    pub token: usize,
    pub rows: usize,
}

impl Pager {
    /// A pager for `slots` paged cache slots of `kv_row` elements a row, packed into
    /// `row_words` words, with a hot buffer of `hot` rows.
    pub fn new(slots: usize, hot: usize, kv_row: usize, row_words: usize) -> Self {
        assert!(hot.is_multiple_of(PAGE) && hot >= 16 * PAGE, "hot buffer of {hot} rows");
        Self {
            hot,
            // A quarter for the recent tokens, a quarter for what follows, at most
            // 16K each: the rest holds the selected pages.
            recent: (hot / 4).min(16 * 1024),
            growth: (hot / 4).min(16 * 1024),
            row_words,
            kv_row,
            host_k: vec![Vec::new(); slots],
            host_v: vec![Vec::new(); slots],
            bounds: vec![Vec::new(); slots],
            host_len: 0,
            layout: None,
        }
    }

    /// Rows of the hot buffer a sequence of `len` tokens occupies: what attention
    /// sees as its length.
    pub fn vlen(&self, len: usize) -> usize {
        match &self.layout {
            None => len,
            Some(l) => l.pages.len() * PAGE + (len - l.tail),
        }
    }

    /// Whether `t` more tokens after `len` would overflow the hot buffer.
    pub fn full(&self, len: usize, t: usize) -> bool {
        self.vlen(len) + t > self.hot
    }

    /// The hot row of logical token `token`, which must be in the tail (or anywhere
    /// while unpaged).
    fn hot_row(&self, token: usize) -> usize {
        match &self.layout {
            None => token,
            Some(l) => {
                debug_assert!(token >= l.tail);
                l.pages.len() * PAGE + (token - l.tail)
            }
        }
    }

    /// The rows to read back so host memory holds tokens up to `len`.
    pub fn flush_range(&self, len: usize) -> Option<Span> {
        (len > self.host_len).then(|| Span {
            hot_row: self.hot_row(self.host_len),
            token: self.host_len,
            rows: len - self.host_len,
        })
    }

    /// Takes in what [`Self::flush_range`] asked for: slot `i`'s rows, read back.
    pub fn store(&mut self, i: usize, k: &[f32], v: &[f32]) {
        self.host_k[i].extend_from_slice(k);
        self.host_v[i].extend_from_slice(v);
    }

    /// Records that every slot has stored its rows up to `len`, and bounds the pages
    /// that are now complete.
    pub fn stored(&mut self, len: usize) {
        for i in 0..self.host_k.len() {
            debug_assert_eq!(self.host_k[i].len(), len * self.row_words);
            let done = self.bounds[i].len() / (2 * self.kv_row);
            for p in done..len / PAGE {
                let rows = &self.host_k[i][p * PAGE * self.row_words..(p + 1) * PAGE * self.row_words];
                self.bounds[i].extend(page_bounds(rows, self.row_words, self.kv_row));
            }
        }
        self.host_len = len;
    }

    /// Forgets every token from `len` on: the sequence went back to it.
    pub fn truncate_host(&mut self, len: usize) {
        if len >= self.host_len {
            return;
        }
        for i in 0..self.host_k.len() {
            self.host_k[i].truncate(len * self.row_words);
            self.host_v[i].truncate(len * self.row_words);
            self.bounds[i].truncate(len / PAGE * 2 * self.kv_row);
        }
        self.host_len = len;
    }

    /// Empties everything, for a new conversation.
    pub fn reset(&mut self) {
        self.truncate_host(0);
        self.layout = None;
    }

    /// The layout for a sequence of `len` tokens (all in host memory), choosing pages
    /// by the queries `qs`: per paged slot, `heads * head_dim` values of the latest
    /// token's queries. Short enough to fit whole, the sequence is not paged.
    pub fn choose(&self, len: usize, qs: &[Vec<f32>], heads: usize, head_dim: usize) -> Option<Layout> {
        if len + self.growth <= self.hot {
            return None;
        }
        let tail = len.saturating_sub(self.recent) / PAGE * PAGE;
        let room = self.hot - self.growth - (len - tail);
        let budget = room / PAGE;
        let candidates = tail / PAGE;
        if candidates <= budget {
            return Some(Layout { pages: (0..candidates).collect(), tail });
        }
        let mut pages: Vec<usize> = (0..SINK_PAGES.min(candidates)).collect();
        let mut scored: Vec<(f32, usize)> = self
            .scores(candidates, qs, heads, head_dim)
            .into_iter()
            .enumerate()
            .skip(pages.len())
            .map(|(p, s)| (s, p))
            .collect();
        // Best first; on a tie (no queries yet) the more recent page.
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(b.1.cmp(&a.1)));
        pages.extend(scored.iter().take(budget - pages.len()).map(|&(_, p)| p));
        pages.sort_unstable();
        Some(Layout { pages, tail })
    }

    /// Each of the first `n` pages' score: over every query head of every slot, the sum
    /// of `exp(scale * (bound - best bound))`.
    fn scores(&self, n: usize, qs: &[Vec<f32>], heads: usize, head_dim: usize) -> Vec<f32> {
        let kv_heads = self.kv_row / head_dim;
        let group = heads / kv_heads;
        let scale = (head_dim as f32).powf(-0.5);
        let mut score = vec![0f32; n];
        let mut bound = vec![0f32; n];
        for (i, q) in qs.iter().enumerate() {
            if q.len() != heads * head_dim || q.iter().all(|&x| x == 0.0) {
                continue;
            }
            for h in 0..heads {
                let qh = &q[h * head_dim..(h + 1) * head_dim];
                let at = (h / group) * head_dim;
                for (p, b) in bound.iter_mut().enumerate() {
                    let pb = &self.bounds[i][p * 2 * self.kv_row..(p + 1) * 2 * self.kv_row];
                    let (lo, hi) = (&pb[at..at + head_dim], &pb[self.kv_row + at..self.kv_row + at + head_dim]);
                    *b = qh
                        .iter()
                        .zip(lo.iter().zip(hi))
                        .map(|(&q, (&l, &u))| (q * l).max(q * u))
                        .sum();
                }
                let top = bound.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                for (s, &b) in score.iter_mut().zip(&bound) {
                    *s += ((b - top) * scale).exp();
                }
            }
        }
        score
    }

    /// The copies that put `next` in the hot buffer, from host memory, given what is
    /// there now: a page already at its new row stays.
    pub fn fill(&self, next: &Layout, len: usize) -> Vec<Span> {
        let mut spans: Vec<Span> = Vec::new();
        let mut push = |hot_row: usize, token: usize, rows: usize| match spans.last_mut() {
            Some(s) if s.hot_row + s.rows == hot_row && s.token + s.rows == token => s.rows += rows,
            _ => spans.push(Span { hot_row, token, rows }),
        };
        for (slot, &p) in next.pages.iter().enumerate() {
            let here = match &self.layout {
                None => p == slot,
                Some(l) => l.pages.get(slot) == Some(&p),
            };
            if !here {
                push(slot * PAGE, p * PAGE, PAGE);
            }
        }
        if len > next.tail {
            push(next.pages.len() * PAGE, next.tail, len - next.tail);
        }
        spans
    }

    /// Slot `i`'s host rows for `span`: keys, then values.
    pub fn host_rows(&self, i: usize, span: Span) -> (&[f32], &[f32]) {
        let r = span.token * self.row_words..(span.token + span.rows) * self.row_words;
        (&self.host_k[i][r.clone()], &self.host_v[i][r])
    }

    /// Words a row takes.
    pub fn row_words(&self) -> usize {
        self.row_words
    }
}

/// The copies that put `l` in a hot buffer whatever it holds: every page and the tail.
pub fn fill_all(l: &Layout, len: usize) -> Vec<Span> {
    let mut spans: Vec<Span> = l
        .pages
        .iter()
        .enumerate()
        .map(|(slot, &p)| Span { hot_row: slot * PAGE, token: p * PAGE, rows: PAGE })
        .collect();
    if len > l.tail {
        spans.push(Span { hot_row: l.pages.len() * PAGE, token: l.tail, rows: len - l.tail });
    }
    spans
}

/// Per-channel minima then maxima of a page's keys, from rows of bf16 pairs: word `w`
/// holds element `w` in its high half and element `w + half` in its low half.
fn page_bounds(rows: &[f32], row_words: usize, kv_row: usize) -> Vec<f32> {
    let half = kv_row / 2;
    debug_assert_eq!(row_words, half);
    let mut lo = vec![f32::INFINITY; kv_row];
    let mut hi = vec![f32::NEG_INFINITY; kv_row];
    for row in rows.chunks_exact(row_words) {
        for (w, word) in row.iter().enumerate() {
            let bits = word.to_bits();
            for (e, x) in [(w, f32::from_bits(bits & 0xFFFF_0000)), (w + half, f32::from_bits(bits << 16))] {
                lo[e] = lo[e].min(x);
                hi[e] = hi[e].max(x);
            }
        }
    }
    lo.extend(hi);
    lo
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A row of `kv_row` elements packed as bf16 pairs.
    fn pack(elems: &[f32]) -> Vec<f32> {
        let half = elems.len() / 2;
        (0..half)
            .map(|w| {
                let hi = elems[w].to_bits() & 0xFFFF_0000;
                let lo = elems[w + half].to_bits() >> 16;
                f32::from_bits(hi | lo)
            })
            .collect()
    }

    fn pager_with(len: usize, hot: usize, key: impl Fn(usize) -> Vec<f32>) -> Pager {
        let kv_row = 4;
        let mut p = Pager::new(1, hot, kv_row, kv_row / 2);
        let rows: Vec<f32> = (0..len).flat_map(|t| pack(&key(t))).collect();
        p.store(0, &rows, &rows);
        p.stored(len);
        p
    }

    #[test]
    fn test_a_sequence_that_fits_is_not_paged() {
        let p = pager_with(PAGE * 8, PAGE * 64, |_| vec![1.0; 4]);
        assert_eq!(p.choose(PAGE * 8, &[], 2, 2), None);
        assert_eq!(p.vlen(PAGE * 8), PAGE * 8);
    }

    #[test]
    fn test_bounds_are_per_channel_extremes() {
        let rows: Vec<f32> = [[1.0, -2.0, 3.0, 0.5], [-1.0, 4.0, 2.0, -0.5]]
            .iter()
            .flat_map(|r| pack(r))
            .collect();
        assert_eq!(page_bounds(&rows, 2, 4), vec![-1.0, -2.0, 2.0, -0.5, 1.0, 4.0, 3.0, 0.5]);
    }

    #[test]
    fn test_the_page_holding_the_matching_key_is_chosen() {
        // 64 pages of keys pointing one way, and page 20 with one key the query matches.
        let len = PAGE * 64;
        let p = pager_with(len, PAGE * 32, |t| {
            if t == 20 * PAGE + 7 { vec![0.0, 0.0, 9.0, 9.0] } else { vec![1.0, 1.0, 0.0, 0.0] }
        });
        // Two query heads of width 2, one per kv head; the second looks for channel 2-3.
        let q = vec![0.0, 0.0, 1.0, 1.0];
        let l = p.choose(len, &[q], 2, 2).expect("paged");
        assert!(l.pages.contains(&20), "{:?}", l.pages);
        assert!((0..SINK_PAGES).all(|s| l.pages.contains(&s)));
        assert!(l.pages.iter().all(|&s| s * PAGE < l.tail));
        let mut p = p;
        p.layout = Some(l.clone());
        let v = p.vlen(len);
        assert_eq!(v, l.pages.len() * PAGE + (len - l.tail));
        assert!(v + p.growth <= p.hot, "{v} rows leave room for {} more", p.growth);
    }

    #[test]
    fn test_fill_skips_pages_already_in_place() {
        let len = PAGE * 64;
        let mut p = pager_with(len, PAGE * 32, |_| vec![1.0; 4]);
        let first = p.choose(len, &[], 2, 2).expect("paged");
        let spans = p.fill(&first, len);
        // The sink pages are already where the layout wants them.
        let rows: usize = spans.iter().map(|s| s.rows).sum();
        assert_eq!(rows, p.vlen_of(&first, len) - SINK_PAGES * PAGE);
        p.layout = Some(first.clone());
        // The same layout again moves only the tail.
        let again = p.fill(&first, len);
        assert_eq!(again.len(), 1);
        assert_eq!(again[0].token, first.tail);
    }
}

#[cfg(test)]
impl Pager {
    fn vlen_of(&self, l: &Layout, len: usize) -> usize {
        l.pages.len() * PAGE + (len - l.tail)
    }
}
