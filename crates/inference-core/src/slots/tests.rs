use super::Slots;
use std::hash::{Hash, Hasher};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Key(u8, bool);

impl Hash for Key {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u8(if self.1 { 0 } else { self.0 });
    }
}

#[test]
fn colliding_keys_match_an_ordered_list_after_every_operation() {
    for collide in [true, false] {
        for capacity in [0, 1, 2, 3, 7, 16] {
            let mut cache = Slots::<Key, u32>::new(capacity);
            let reserved = (cache.slots.capacity(), cache.buckets.capacity());
            assert!(cache.buckets.is_empty());
            let mut model = Vec::<(Key, u32)>::new();
            let mut seed = 91_u32;
            for value in 0..10_000 {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let key = Key(((seed >> 16) % 19) as u8, collide);
                let pos = model.iter().position(|&(k, _)| k == key);
                match seed >> 27 {
                    0 => {
                        model.clear();
                        cache.clear();
                    }
                    1..=2 => {
                        let victim = (!model.is_empty()).then(|| model.remove(0).1);
                        assert_eq!(cache.pop_lru(), victim);
                    }
                    3..=5 => {
                        assert_eq!(cache.remove(&key), pos.map(|i| model.remove(i).1));
                    }
                    6..=8 => {
                        assert_eq!(cache.locate(&key).map(|(_, v)| v), pos.map(|i| &model[i].1));
                    }
                    9..=15 => {
                        let expected = pos.map(|i| {
                            let mut hit = model.remove(i);
                            hit.1 += 1;
                            model.push(hit);
                            hit.1
                        });
                        assert_eq!(
                            cache.locate(&key).map(|(i, _)| i).map(|i| {
                                let v = cache.touch(i);
                                *v += 1;
                                *v
                            }),
                            expected
                        );
                    }
                    _ => {
                        let old = pos.map(|i| model.remove(i).1);
                        model.push((key, value));
                        if model.len() > capacity {
                            model.remove(0);
                        }
                        assert_eq!(cache.insert(key, value), old);
                    }
                }
                assert_eq!(cache.len(), model.len());
                assert_eq!(reserved, (cache.slots.capacity(), cache.buckets.capacity()));
                assert_eq!(cache.is_empty(), model.is_empty());
                let mut seen = vec![false; model.len()];
                for (b, &head) in cache.buckets.iter().enumerate() {
                    let mut i = head;
                    while i != super::END {
                        assert!(!seen[i]);
                        seen[i] = true;
                        let slot = &cache.slots[i];
                        assert_eq!(cache.bucket(&slot.key), b);
                        i = slot.collision;
                    }
                }
                assert!(seen.iter().all(|v| *v));
                assert!(
                    cache
                        .keys()
                        .take(capacity + 1)
                        .eq(model.iter().map(|p| &p.0))
                );
                for (key, value) in &model {
                    assert_eq!(cache.locate(key).map(|(_, v)| v), Some(value));
                }
            }
        }
    }
}
