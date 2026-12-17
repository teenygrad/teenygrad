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

//! [`Positions`]: how many positions a cache holds.

use crate::{KvCacheError, KvLayout, KvPositions, PastLen, Result};

/// A cache's shape and how many positions it holds, without the keys and values: what a
/// cache in any memory counts with.
#[derive(Debug, Clone)]
pub struct Positions {
    layout: KvLayout,
    len: PastLen,
}

impl Positions {
    /// No positions yet, in a cache of `layout`.
    pub fn new(layout: KvLayout) -> Self {
        Self {
            layout,
            len: PastLen::default(),
        }
    }

    /// Fails if `rows` more positions exceed the capacity: checked before a step that will
    /// [`commit`](KvPositions::commit) them runs.
    pub fn check_room(&self, rows: usize) -> Result<()> {
        let (len, capacity) = (self.len.get(), self.layout.capacity);
        if rows > capacity - len {
            return Err(KvCacheError::Full {
                len,
                adding: rows,
                capacity,
            });
        }
        Ok(())
    }
}

impl KvPositions for Positions {
    fn layout(&self) -> KvLayout {
        self.layout
    }

    fn len(&self) -> usize {
        self.len.get()
    }

    fn past_len(&self) -> PastLen {
        self.len.clone()
    }

    fn truncate(&mut self, len: usize) -> Result<()> {
        let current = self.len();
        if len > current {
            return Err(KvCacheError::Truncate {
                len: current,
                to: len,
            });
        }
        self.len.set(len);
        Ok(())
    }

    fn commit(&mut self, rows: usize) -> Result<()> {
        self.check_room(rows)?;
        self.len.set(self.len() + rows);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_commit_counts_up_to_the_capacity() {
        let mut p = Positions::new(KvLayout {
            layers: 1,
            row: 1,
            capacity: 4,
        });
        let past = p.past_len();
        p.commit(3).unwrap();
        assert_eq!((p.len(), past.get(), p.remaining()), (3, 3, 1));
        assert_eq!(
            p.commit(2),
            Err(KvCacheError::Full {
                len: 3,
                adding: 2,
                capacity: 4
            })
        );
        assert_eq!(past.get(), 3, "a refused commit counts nothing");
        p.truncate(1).unwrap();
        p.commit(3).unwrap();
        assert_eq!(p.remaining(), 0);
    }
}
