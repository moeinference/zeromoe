//! Frequency-decayed `OnlineLfuTracker` (periodic-halving LFU / SLRU admission tracker with `<0.4 MB`
//! 4-Way Markov `t -> t+1` transitions + Belady Pinning) and 64-Token Block-Aligned `HybridRadixIndex`
//! (Eviction-Safe).

use std::collections::HashMap;

pub struct OnlineLfuTracker {
    num_layers: usize,
    num_experts: usize,
    decay_interval: u64,
    steps: u64,
    counts: Vec<u32>,
    next_ids: Vec<[u16; 4]>,
    next_cnts: Vec<[u16; 4]>,
    last_active: Vec<Vec<u16>>,
    belady_pinned: Vec<bool>,
}

impl OnlineLfuTracker {
    pub fn new(num_layers: usize, num_experts: usize, decay_interval: u64) -> Self {
        let total = num_layers * num_experts;
        Self {
            num_layers,
            num_experts,
            decay_interval: decay_interval.max(1),
            steps: 0,
            counts: vec![0u32; total],
            next_ids: vec![[u16::MAX; 4]; total],
            next_cnts: vec![[0u16; 4]; total],
            last_active: vec![Vec::new(); num_layers],
            belady_pinned: vec![false; total],
        }
    }

    #[inline]
    fn record_transition(&mut self, src_slot: usize, dst_eid: u16) {
        let ids = &mut self.next_ids[src_slot];
        let cnts = &mut self.next_cnts[src_slot];
        for w in 0..4 {
            if ids[w] == dst_eid && cnts[w] > 0 {
                cnts[w] = cnts[w].saturating_add(1);
                return;
            }
        }
        for w in 0..4 {
            if cnts[w] == 0 {
                ids[w] = dst_eid;
                cnts[w] = 1;
                return;
            }
        }
        let mut min_w = 0usize;
        let mut min_c = cnts[0];
        for w in 1..4 {
            if cnts[w] < min_c {
                min_c = cnts[w];
                min_w = w;
            }
        }
        ids[min_w] = dst_eid;
        cnts[min_w] = min_c.saturating_add(1);
    }

    pub fn record_layer(&mut self, layer_idx: usize, expert_ids: &[i32]) {
        self.record_layer_mode(layer_idx, expert_ids, false);
    }

    pub fn record_access(&mut self, layer_idx: usize, expert_id: i32, is_prefill: bool) {
        self.record_layer_mode(layer_idx, &[expert_id], is_prefill);
    }

    pub fn record_layer_mode(&mut self, layer_idx: usize, expert_ids: &[i32], is_prefill: bool) {
        if layer_idx >= self.num_layers {
            return;
        }
        let base = layer_idx * self.num_experts;
        if is_prefill {
            // Prefill probation insertion: cold prompt burst experts enter at probation weight `1`
            // without inflating frequency from repeated prompt hits or polluting decode Markov transitions.
            for &eid in expert_ids {
                if eid >= 0 && (eid as usize) < self.num_experts {
                    let slot = base + (eid as usize);
                    if self.counts[slot] == 0 {
                        self.counts[slot] = 1;
                    }
                }
            }
            return;
        }
        let mut cur_small: Vec<u16> = Vec::new();
        let track_markov = !expert_ids.is_empty() && expert_ids.len() <= 32 && self.num_experts <= (u16::MAX as usize);
        for &eid in expert_ids {
            if eid >= 0 && (eid as usize) < self.num_experts {
                let eu = eid as usize;
                let slot = base + eu;
                self.counts[slot] = self.counts[slot].saturating_add(1);
                if track_markov && cur_small.len() < 4 {
                    let eu16 = eu as u16;
                    if !cur_small.contains(&eu16) {
                        cur_small.push(eu16);
                    }
                }
            }
        }
        if track_markov && !cur_small.is_empty() {
            let prev = self.last_active[layer_idx].clone();
            for &p_e in prev.iter().take(4) {
                let src_slot = base + (p_e as usize);
                for &c_e in &cur_small {
                    self.record_transition(src_slot, c_e);
                }
            }
            self.last_active[layer_idx] = cur_small;
        }
    }

    pub fn ingest_histogram_and_pair(
        &mut self,
        layer_idx: usize,
        hist_counts: &[u32],
        prev_eids: &[i32],
        cur_eids: &[i32],
    ) {
        if layer_idx >= self.num_layers {
            return;
        }
        let base = layer_idx * self.num_experts;
        let n = hist_counts.len().min(self.num_experts);
        for (e, &add_c) in hist_counts.iter().take(n).enumerate() {
            if add_c > 0 {
                self.counts[base + e] = self.counts[base + e].saturating_add(add_c);
            }
        }
        if self.num_experts <= (u16::MAX as usize) {
            let mut prev_small: Vec<u16> = Vec::new();
            for &eid in prev_eids {
                if eid >= 0 && (eid as usize) < self.num_experts {
                    let eu16 = eid as u16;
                    if !prev_small.contains(&eu16) && prev_small.len() < 4 {
                        prev_small.push(eu16);
                    }
                }
            }
            let mut cur_small: Vec<u16> = Vec::new();
            for &eid in cur_eids {
                if eid >= 0 && (eid as usize) < self.num_experts {
                    let eu16 = eid as u16;
                    if !cur_small.contains(&eu16) && cur_small.len() < 4 {
                        cur_small.push(eu16);
                    }
                }
            }
            if !prev_small.is_empty() && !cur_small.is_empty() {
                for &p_e in &prev_small {
                    let src_slot = base + (p_e as usize);
                    for &c_e in &cur_small {
                        self.record_transition(src_slot, c_e);
                    }
                }
            }
            if !cur_small.is_empty() {
                self.last_active[layer_idx] = cur_small;
            }
        }
    }

    pub fn predict_markov_next(&self, layer_idx: usize, top_m: usize) -> Vec<usize> {
        if layer_idx >= self.num_layers || top_m == 0 {
            return Vec::new();
        }
        let prev = &self.last_active[layer_idx];
        if prev.is_empty() {
            return Vec::new();
        }
        let base = layer_idx * self.num_experts;
        let mut scores = vec![0u32; self.num_experts];
        for &p_e in prev {
            let slot = base + (p_e as usize);
            let ids = &self.next_ids[slot];
            let cnts = &self.next_cnts[slot];
            for w in 0..4 {
                let c = cnts[w] as u32;
                let dst = ids[w] as usize;
                if c > 0 && dst < self.num_experts {
                    scores[dst] = scores[dst].saturating_add(c);
                }
            }
        }
        let mut cands: Vec<usize> = (0..self.num_experts).filter(|&e| scores[e] > 0).collect();
        cands.sort_unstable_by(|&a, &b| scores[b].cmp(&scores[a]).then_with(|| a.cmp(&b)));
        cands.truncate(top_m.min(self.num_experts));
        cands
    }

    pub fn set_belady_pins(&mut self, layer_idx: usize, expert_ids: &[i32]) {
        if layer_idx >= self.num_layers {
            return;
        }
        let base = layer_idx * self.num_experts;
        for e in 0..self.num_experts {
            self.belady_pinned[base + e] = false;
        }
        for &eid in expert_ids {
            if eid >= 0 && (eid as usize) < self.num_experts {
                self.belady_pinned[base + (eid as usize)] = true;
            }
        }
    }

    pub fn clear_belady_pins(&mut self) {
        self.belady_pinned.fill(false);
    }

    pub fn is_belady_pinned(&self, layer_idx: usize, expert_id: usize) -> bool {
        if layer_idx >= self.num_layers || expert_id >= self.num_experts {
            return false;
        }
        self.belady_pinned[layer_idx * self.num_experts + expert_id]
    }

    pub fn step_and_maybe_decay(&mut self) -> bool {
        self.steps += 1;
        if self.steps % self.decay_interval == 0 {
            for c in &mut self.counts {
                *c >>= 1;
            }
            for arr in &mut self.next_cnts {
                for w in arr.iter_mut() {
                    *w >>= 1;
                }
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
    /// (`is_hot` mask of len `num_experts`) and target `hot_cap`, combining decayed LFU frequency
    /// with Markov `t -> t+1` transition scores and protecting `belady_pinned` upcoming experts.
    pub fn rebalance_diff(
        &self,
        layer_idx: usize,
        is_hot: &[bool],
        hot_cap: usize,
        hysteresis: u32,
    ) -> (Vec<usize>, Vec<usize>) {
        assert_eq!(is_hot.len(), self.num_experts);
        let base = layer_idx * self.num_experts;
        let cnts = self.layer_counts(layer_idx);
        let mut eff_scores: Vec<u32> = cnts.to_vec();

        // Add Markov t -> t+1 transition protection bonus for imminent next-token experts
        for &p_e in &self.last_active[layer_idx] {
            let slot = base + (p_e as usize);
            let ids = &self.next_ids[slot];
            let m_cnts = &self.next_cnts[slot];
            for w in 0..4 {
                let c = m_cnts[w] as u32;
                let dst = ids[w] as usize;
                if c > 0 && dst < self.num_experts {
                    eff_scores[dst] = eff_scores[dst].saturating_add(c);
                }
            }
        }
        for e in 0..self.num_experts {
            if self.belady_pinned[base + e] {
                eff_scores[e] = eff_scores[e].saturating_add(1_000_000);
            }
        }

        let mut order: Vec<usize> = (0..self.num_experts).collect();
        order.sort_unstable_by(|&a, &b| eff_scores[b].cmp(&eff_scores[a]).then_with(|| a.cmp(&b)));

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
            } else if !desired_hot[e] && is_hot[e] && !self.belady_pinned[base + e] {
                cand_demote.push(e);
            }
        }

        cand_promote.sort_unstable_by(|&a, &b| eff_scores[b].cmp(&eff_scores[a]));
        cand_demote.sort_unstable_by(|&a, &b| eff_scores[a].cmp(&eff_scores[b]));

        let pairs = cand_promote.len().min(cand_demote.len());
        let mut promote = Vec::new();
        let mut demote = Vec::new();
        for i in 0..pairs {
            let p = cand_promote[i];
            let d = cand_demote[i];
            if eff_scores[p] > eff_scores[d].saturating_add(hysteresis) {
                promote.push(p);
                demote.push(d);
            }
        }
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
        let r1 = radix.insert_prefix(&[1, 2, 3, 4, 5, 6, 7, 8], true).unwrap();
        assert_eq!(r1.len(), 2);
        assert!(!r1[0].1 && !r1[1].1);

        let r2 = radix.insert_prefix(&[1, 2, 3, 4, 9, 10, 11, 12], false).unwrap();
        assert!(r2[0].1);
        assert_eq!(r2[0].0, r1[0].0);
        assert!(!r2[1].1);

        let r3 = radix.insert_prefix(&[1, 2, 3, 4, 99, 99, 99, 99], false).unwrap();
        assert!(r3[0].1);
        assert_eq!(r3[1].0, r2[1].0);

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

    #[test]
    fn test_markov_transition_and_belady_pin_protection() {
        let mut lfu = OnlineLfuTracker::new(1, 8, 64);
        // Repeating alternating Markov chain: [1] -> [4, 7]
        for _ in 0..6 {
            lfu.record_layer(0, &[1]);
            lfu.record_layer(0, &[4, 7]);
        }
        // Now token t activates expert [1]; Markov must predict [4, 7] as top-2 next experts!
        lfu.record_layer(0, &[1]);
        let pred = lfu.predict_markov_next(0, 2);
        assert_eq!(pred, vec![4, 7]);

        // Pin expert 2 (cold count=0) via Belady ELB pin: rebalance MUST NOT demote expert 2!
        lfu.set_belady_pins(0, &[2]);
        assert!(lfu.is_belady_pinned(0, 2));
        let is_hot = vec![true, true, true, false, false, false, false, false];
        let (_prom, dem) = lfu.rebalance_diff(0, &is_hot, 3, 1);
        assert!(!dem.contains(&2));
    }

    #[test]
    fn test_ingest_histogram_and_pair_accumulates_counts_and_markov() {
        let mut lfu = OnlineLfuTracker::new(1, 8, 64);
        let hist = vec![1, 2, 0, 0, 9, 0, 0, 0];
        lfu.ingest_histogram_and_pair(0, &hist, &[1], &[4]);
        assert_eq!(lfu.layer_counts(0)[4], 9);
        lfu.record_layer(0, &[1]);
        assert_eq!(lfu.predict_markov_next(0, 1), vec![4]);
    }

    #[test]
    fn test_prefill_probation_caps_cold_weight_at_one() {
        let mut lfu = OnlineLfuTracker::new(1, 8, 64);
        for _ in 0..5 {
            lfu.record_layer_mode(0, &[0, 1], false);
        }
        // Heavy prefill burst repeating cold experts 4, 5, 6 many times
        lfu.record_layer_mode(0, &[4, 5, 6, 4, 5, 6, 4, 5, 6, 4, 5, 6], true);
        lfu.record_layer_mode(0, &[4, 5, 6], true);
        assert_eq!(lfu.layer_counts(0)[0], 5);
        assert_eq!(lfu.layer_counts(0)[1], 5);
        assert_eq!(lfu.layer_counts(0)[4], 1);
        assert_eq!(lfu.layer_counts(0)[5], 1);
        assert_eq!(lfu.layer_counts(0)[6], 1);
    }
}
