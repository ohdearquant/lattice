//! Fixed-capacity table with least-recently-used eviction. Bucket chains and recency links share
//! one key.

use crate::fx::FxHasher;
use std::fmt;
use std::hash::{BuildHasher, BuildHasherDefault, Hash};

// All slots hold links, so even a zero-sized key and value cannot use this index.
const END: usize = usize::MAX;

struct Slot<K, V> {
    key: K,
    value: V,
    prev: usize,
    next: usize,
    collision: usize,
}

/// Each key lives in one slot, linked in both bucket and recency order.
pub struct Slots<K, V> {
    buckets: Vec<usize>,
    slots: Vec<Slot<K, V>>,
    capacity: usize,
    first: usize,
    last: usize,
}

impl<K: Eq + Hash, V> Slots<K, V> {
    /// Zero capacity disables retention.
    pub fn new(capacity: usize) -> Self {
        let slots = Vec::with_capacity(capacity);
        Self {
            buckets: Vec::with_capacity(capacity.next_power_of_two()),
            slots,
            capacity,
            first: END,
            last: END,
        }
    }

    #[inline]
    fn bucket(&self, key: &K) -> usize {
        BuildHasherDefault::<FxHasher>::default().hash_one(key) as usize & (self.buckets.len() - 1)
    }

    #[inline]
    fn find(&self, bucket: usize, key: &K) -> Option<usize> {
        let mut i = self.buckets[bucket];
        while i != END {
            let slot = &self.slots[i];
            if &slot.key == key {
                return Some(i);
            }
            i = slot.collision;
        }
        None
    }

    // The slot is still in its old bucket. Only its incoming edge needs repair.
    fn redirect(&mut self, i: usize, target: usize) {
        let bucket = self.bucket(&self.slots[i].key);
        let mut head = self.buckets[bucket];
        if head == i {
            self.buckets[bucket] = target;
        } else {
            while self.slots[head].collision != i {
                head = self.slots[head].collision;
            }
            self.slots[head].collision = target;
        }
    }

    /// Number of retained entries.
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// Whether the cache retains no entries.
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    fn link(&mut self, prev: usize, next: usize) {
        if prev == END {
            self.first = next;
        } else {
            self.slots[prev].next = next;
        }
        if next == END {
            self.last = prev;
        } else {
            self.slots[next].prev = prev;
        }
    }

    fn promote(&mut self, i: usize) {
        if i != self.last {
            let slot = &self.slots[i];
            self.link(slot.prev, slot.next);
            self.link(self.last, i);
            self.link(i, END);
        }
    }

    /// Find a key without changing the recency order.
    pub fn locate(&self, key: &K) -> Option<(usize, &V)> {
        if self.buckets.is_empty() {
            return None;
        }
        let i = self.find(self.bucket(key), key)?;
        Some((i, &self.slots[i].value))
    }

    /// Mark a slot from [`Self::locate`] as the most recently used. The two steps are separate so
    /// that a caller can reject the value first.
    pub fn touch(&mut self, i: usize) -> &mut V {
        self.promote(i);
        &mut self.slots[i].value
    }

    /// Return only the previous value for the same key. Drop capacity victims.
    pub fn insert(&mut self, key: K, value: V) -> Option<V> {
        if self.capacity == 0 {
            return None;
        }
        // Reserve both arrays up front, but leave unused bucket pages untouched.
        if self.buckets.is_empty() {
            self.buckets.resize(self.capacity.next_power_of_two(), END);
        }
        let bucket = self.bucket(&key);
        if let Some(i) = self.find(bucket, &key) {
            self.promote(i);
            return Some(std::mem::replace(&mut self.slots[i].value, value));
        }
        if self.slots.len() < self.capacity {
            let i = self.slots.len();
            let collision = std::mem::replace(&mut self.buckets[bucket], i);
            self.slots.push(Slot {
                key,
                value,
                prev: self.last,
                next: END,
                collision,
            });
            self.link(self.last, i);
            self.last = i;
        } else {
            // Unlink first, since both keys can land in the same bucket.
            let victim = self.first;
            self.redirect(victim, self.slots[victim].collision);
            self.promote(victim);
            let slot = &mut self.slots[victim];
            slot.collision = std::mem::replace(&mut self.buckets[bucket], victim);
            slot.key = key;
            slot.value = value;
        }
        None
    }

    fn remove_index(&mut self, i: usize) -> V {
        self.redirect(i, self.slots[i].collision);
        let slot = &self.slots[i];
        self.link(slot.prev, slot.next);
        let tail = self.slots.len() - 1;
        if i != tail {
            // The tail can neighbor the victim in either list. Repair only
            // after detaching the victim from both, before moving the tail.
            self.redirect(tail, i);
            let moved = &self.slots[tail];
            let (prev, next) = (moved.prev, moved.next);
            self.link(prev, i);
            self.link(i, next);
        }
        self.slots.swap_remove(i).value
    }

    /// Take the value stored for a key.
    pub fn remove(&mut self, key: &K) -> Option<V> {
        let (i, _) = self.locate(key)?;
        Some(self.remove_index(i))
    }

    /// Take the least recently used value, if any.
    pub fn pop_lru(&mut self) -> Option<V> {
        (self.first != END).then(|| self.remove_index(self.first))
    }

    /// Release keys and values while retaining storage for reuse.
    pub fn clear(&mut self) {
        self.buckets.clear();
        self.slots.clear();
        self.first = END;
        self.last = END;
    }

    fn ordered(&self) -> impl Iterator<Item = &Slot<K, V>> {
        std::iter::successors(self.slots.get(self.first), |s| self.slots.get(s.next))
    }

    /// Keys from least to most recently used.
    pub fn keys(&self) -> impl Iterator<Item = &K> {
        self.ordered().map(|s| &s.key)
    }
}

impl<K: Eq + Hash + fmt::Debug, V: fmt::Debug> fmt::Debug for Slots<K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map()
            .entries(self.ordered().map(|s| (&s.key, &s.value)))
            .finish()
    }
}

#[cfg(test)]
mod tests;
