//! Decaying `OnlineLfuTracker` + 64-Token Block-Aligned `HybridRadixIndex` (Eviction-Safe).

use std::collections::HashMap;

pub struct OnlineLfuTracker {
    num_layers: usize,
    num_experts: usize,
    decay_interval: u64,
    steps: u64,
    counts: Vec<u32>,
}

impl OnlineLfuTracker {
    pub fn new(num_layers: usize, num_experts: usize, decay_interval: u64) -> Self {
        Self {
            num_layers,
            num_experts,
            decay_interval: decay_interval.max(1),
            steps: 0,
            counts: vec![0u32; num_layers * num_experts],
        }
    }

    pub fn record_layer(&mut self, layer_idx: usize, expert_ids: &[i32]) {
        if layer_idx >= self.num_layers {
            return;
        }
        let base = layer_idx * self.num_experts;
        for &eid in expert_ids {
            if eid >= 0 && (eid as usize) < self.num_experts {
                let slot = base + (eid as usize);
                self.counts[slot] = self.counts[slot].saturating_add(1);
            }
        }
    }

    pub fn step_and_maybe_decay(&mut self) -> bool {
        self.steps += 1;
        if self.steps % self.decay_interval == 0 {
            for c in &mut self.counts {
                *c >>= 1;
            }
            return true;
        }
        false
    }

    pub fn layer_counts(&self, layer_idx: usize) -> &[u32] {
        let base = layer_idx * self.num_experts;
        &self.counts[base..base + self.num_experts]
    }

    /// Compute `(promote_expert_ids, demote_expert_ids)` for `layer_idx` given current hot set
    /// (`is_hot` mask of len `num_experts`) and target `hot_cap`, requiring a candidate's count
    /// to exceed the coldest resident expert by at least `hysteresis` to avoid thrashing.
    pub fn rebalance_diff(
        &self,
        layer_idx: usize,
        is_hot: &[bool],
        hot_cap: usize,
        hysteresis: u32,
    ) -> (Vec<usize>, Vec<usize>) {
        assert_eq!(is_hot.len(), self.num_experts);
        let cnts = self.layer_counts(layer_idx);
        let mut order: Vec<usize> = (0..self.num_experts).collect();
        order.sort_unstable_by(|&a, &b| cnts[b].cmp(&cnts[a]).then_with(|| a.cmp(&b)));

        let cap = hot_cap.min(self.num_experts);
        let mut desired_hot = vec![false; self.num_experts];
        for &e in &order[..cap] {
            desired_hot[e] = true;
        }

        let mut cand_promote: Vec<usize> = Vec::new();
        let mut cand_demote: Vec<usize> = Vec::new();
        for e in 0..self.num_experts {
            if desired_hot[e] && !is_hot[e] {
                cand_promote.push(e);
            } else if !desired_hot[e] && is_hot[e] {
                cand_demote.push(e);
            }
        }

        cand_promote.sort_unstable_by(|&a, &b| cnts[b].cmp(&cnts[a]));
        cand_demote.sort_unstable_by(|&a, &b| cnts[a].cmp(&cnts[b]));

        let pairs = cand_promote.len().min(cand_demote.len());
        let mut promote = Vec::new();
        let mut demote = Vec::new();
        for i in 0..pairs {
            let p = cand_promote[i];
            let d = cand_demote[i];
            if cnts[p] > cnts[d].saturating_add(hysteresis) {
                promote.push(p);
                demote.push(d);
            }
        }
        // If current hot count < cap (cold start fill), also promote remaining free capacity
        let current_hot_count = is_hot.iter().filter(|&&b| b).count();
        if current_hot_count < cap {
            let free_room = cap - current_hot_count;
            for &p in cand_promote.iter().skip(promote.len()).take(free_room) {
                promote.push(p);
            }
        }
        (promote, demote)
    }
}

struct RadixNode {
    parent: Option<usize>,
    chunk_key: Vec<u32>,
    slot_id: Option<u32>,
    last_tick: u64,
    ref_count: u32,
    children: HashMap<Vec<u32>, usize>,
}

/// 64-token block-aligned Radix Tree managing `(KV/QSA page + GatedDeltaNet recurrent snapshot)` slots.
/// Pinned nodes (`ref_count > 0`) are strictly immune to `evict_lru`.
pub struct HybridRadixIndex {
    block_size: usize,
    nodes: Vec<RadixNode>,
    free_slots: Vec<u32>,
    tick: u64,
}

impl HybridRadixIndex {
    pub fn new(block_size: usize, max_slots: u32) -> Self {
        assert!(block_size > 0 && max_slots > 0);
        let root = RadixNode {
            parent: None,
            chunk_key: Vec::new(),
            slot_id: None,
            last_tick: 0,
            ref_count: 1, // root is permanently pinned
            children: HashMap::new(),
        };
        let free_slots = (0..max_slots).rev().collect();
        Self {
            block_size,
            nodes: vec![root],
            free_slots,
            tick: 1,
        }
    }

    #[inline]
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    #[inline]
    pub fn free_slot_count(&self) -> usize {
        self.free_slots.len()
    }

    /// Match as many full `block_size` chunks of `tokens` as exist in the Radix Tree.
    /// Returns `(matched_slot_ids, matched_token_count)`.
    pub fn match_prefix(&mut self, tokens: &[u32]) -> (Vec<u32>, usize) {
        self.tick += 1;
        let full_chunks = tokens.len() / self.block_size;
        let mut cur = 0usize;
        let mut slots = Vec::with_capacity(full_chunks);

        for c in 0..full_chunks {
            let slice = &tokens[c * self.block_size..(c + 1) * self.block_size];
            if let Some(&nxt) = self.nodes[cur].children.get(slice) {
                if let Some(sid) = self.nodes[nxt].slot_id {
                    self.nodes[nxt].last_tick = self.tick;
                    slots.push(sid);
                    cur = nxt;
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        let matched_toks = slots.len() * self.block_size;
        (slots, matched_toks)
    }

    fn alloc_slot(&mut self) -> Option<u32> {
        if let Some(s) = self.free_slots.pop() {
            return Some(s);
        }
        self.evict_one_unpinned_lru_leaf()
    }

    fn evict_one_unpinned_lru_leaf(&mut self) -> Option<u32> {
        let mut victim: Option<usize> = None;
        let mut oldest = u64::MAX;
        for (idx, node) in self.nodes.iter().enumerate().skip(1) {
            if node.slot_id.is_some()
                && node.children.is_empty()
                && node.ref_count == 0
                && node.last_tick < oldest
            {
                oldest = node.last_tick;
                victim = Some(idx);
            }
        }
        let v_idx = victim?;
        let freed_slot = self.nodes[v_idx].slot_id.take()?;
        let key = self.nodes[v_idx].chunk_key.clone();
        if let Some(p_idx) = self.nodes[v_idx].parent {
            self.nodes[p_idx].children.remove(&key);
        }
        Some(freed_slot)
    }

    /// Insert all full `block_size` chunks of `tokens`, returning `(slot_id, is_cache_hit)` per chunk.
    /// Increments `ref_count` on every returned node when `pin=true`.
    pub fn insert_prefix(&mut self, tokens: &[u32], pin: bool) -> Result<Vec<(u32, bool)>, &'static str> {
        self.tick += 1;
        let full_chunks = tokens.len() / self.block_size;
        let mut cur = 0usize;
        let mut out = Vec::with_capacity(full_chunks);

        for c in 0..full_chunks {
            let chunk = tokens[c * self.block_size..(c + 1) * self.block_size].to_vec();
            if let Some(&nxt) = self.nodes[cur].children.get(&chunk) {
                if let Some(sid) = self.nodes[nxt].slot_id {
                    self.nodes[nxt].last_tick = self.tick;
                    if pin {
                        self.nodes[nxt].ref_count += 1;
                    }
                    out.push((sid, true));
                    cur = nxt;
                    continue;
                }
            }
            let sid = self
                .alloc_slot()
                .ok_or("HybridRadixIndex out of unpinned cache slots")?;
            let new_idx = self.nodes.len();
            self.nodes.push(RadixNode {
                parent: Some(cur),
                chunk_key: chunk.clone(),
                slot_id: Some(sid),
                last_tick: self.tick,
                ref_count: if pin { 1 } else { 0 },
                children: HashMap::new(),
            });
            self.nodes[cur].children.insert(chunk, new_idx);
            out.push((sid, false));
            cur = new_idx;
        }
        Ok(out)
    }

    /// Decrement `ref_count` along the prefix path when an active request finishes or unlocks.
    pub fn unpin_prefix(&mut self, tokens: &[u32]) {
        let full_chunks = tokens.len() / self.block_size;
        let mut cur = 0usize;
        for c in 0..full_chunks {
            let slice = &tokens[c * self.block_size..(c + 1) * self.block_size];
            if let Some(&nxt) = self.nodes[cur].children.get(slice) {
                self.nodes[nxt].ref_count = self.nodes[nxt].ref_count.saturating_sub(1);
                cur = nxt;
            } else {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_radix_branching_and_pin_safe_lru_eviction() {
        let mut radix = HybridRadixIndex::new(4, 3);
        // Agent turn 1: 8 tokens (2 chunks: [1,2,3,4], [5,6,7,8]), pinned!
        let r1 = radix.insert_prefix(&[1, 2, 3, 4, 5, 6, 7, 8], true).unwrap();
        assert_eq!(r1.len(), 2);
        assert!(!r1[0].1 && !r1[1].1);

        // Subagent fork sharing first chunk [1,2,3,4] + new second chunk [9,10,11,12], unpinned
        let r2 = radix.insert_prefix(&[1, 2, 3, 4, 9, 10, 11, 12], false).unwrap();
        assert!(r2[0].1); // chunk 0 was a HIT!
        assert_eq!(r2[0].0, r1[0].0);
        assert!(!r2[1].1); // chunk 1 allocated the 3rd (last) slot

        // Now all 3 slots are full: 2 pinned from r1, 1 unpinned leaf from r2.
        // Allocating 1 more leaf [1,2,3,4, 99,99,99,99] MUST evict r2's unpinned leaf, NEVER r1!
        let r3 = radix.insert_prefix(&[1, 2, 3, 4, 99, 99, 99, 99], false).unwrap();
        assert!(r3[0].1);
        assert_eq!(r3[1].0, r2[1].0); // recycled r2's unpinned slot!

        // Verify r1 is still 100% intact
        let (m_slots, m_len) = radix.match_prefix(&[1, 2, 3, 4, 5, 6, 7, 8, 42]);
        assert_eq!(m_len, 8);
        assert_eq!(m_slots, vec![r1[0].0, r1[1].0]);

        radix.unpin_prefix(&[1, 2, 3, 4, 5, 6, 7, 8]);
    }

    #[test]
    fn test_online_lfu_rebalance_with_hysteresis() {
        let mut lfu = OnlineLfuTracker::new(2, 8, 4);
        for _ in 0..10 {
            lfu.record_layer(0, &[5, 6, 5]);
        }
        lfu.record_layer(0, &[0, 1]);
        let is_hot = vec![true, true, true, false, false, false, false, false];
        let (prom, dem) = lfu.rebalance_diff(0, &is_hot, 3, 2);
        assert_eq!(prom, vec![5, 6]);
        assert_eq!(dem.len(), 2);
        assert!(dem.contains(&2));
    }
}
