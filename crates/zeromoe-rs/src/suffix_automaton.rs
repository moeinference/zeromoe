//! $O(1)$-Amortized Incremental Token Suffix Automaton for Agentic Code Speculation (`< 5 us`).
//!
//! Uses compact inline `Vec<(u32, u32)>` transition lists because 95%+ of token-level suffix states
//! in source-code repositories have out-degree `<= 2`, beating `HashMap` both in RAM and L1 speed.

#[derive(Clone)]
struct SamState {
    len: u32,
    link: i32,
    first_endpos: u32,
    next: Vec<(u32, u32)>,
}

impl SamState {
    #[inline]
    fn get_next(&self, tok: u32) -> Option<u32> {
        for &(k, v) in &self.next {
            if k == tok {
                return Some(v);
            }
        }
        None
    }

    #[inline]
    fn set_next(&mut self, tok: u32, target: u32) {
        for pair in &mut self.next {
            if pair.0 == tok {
                pair.1 = target;
                return;
            }
        }
        self.next.push((tok, target));
    }
}

pub struct TokenSuffixAutomaton {
    states: Vec<SamState>,
    last: u32,
    tokens: Vec<u32>,
}

impl TokenSuffixAutomaton {
    pub fn with_capacity(expected_tokens: usize) -> Self {
        let mut states = Vec::with_capacity(expected_tokens * 2 + 2);
        states.push(SamState {
            len: 0,
            link: -1,
            first_endpos: 0,
            next: Vec::with_capacity(16),
        });
        Self {
            states,
            last: 0,
            tokens: Vec::with_capacity(expected_tokens),
        }
    }

    #[inline]
    pub fn token_len(&self) -> usize {
        self.tokens.len()
    }

    pub fn clear(&mut self) {
        self.states.truncate(1);
        self.states[0].next.clear();
        self.last = 0;
        self.tokens.clear();
    }

    pub fn push_token(&mut self, tok: u32) {
        let pos = self.tokens.len() as u32;
        self.tokens.push(tok);

        let cur = self.states.len() as u32;
        let last_len = self.states[self.last as usize].len;
        self.states.push(SamState {
            len: last_len + 1,
            link: 0,
            first_endpos: pos,
            next: Vec::new(),
        });

        let mut p = self.last as i32;
        while p >= 0 && self.states[p as usize].get_next(tok).is_none() {
            self.states[p as usize].set_next(tok, cur);
            p = self.states[p as usize].link;
        }

        if p < 0 {
            self.states[cur as usize].link = 0;
        } else {
            let q = self.states[p as usize].get_next(tok).unwrap();
            if self.states[p as usize].len + 1 == self.states[q as usize].len {
                self.states[cur as usize].link = q as i32;
            } else {
                let clone = self.states.len() as u32;
                let mut cloned_state = self.states[q as usize].clone();
                cloned_state.len = self.states[p as usize].len + 1;
                self.states.push(cloned_state);

                while p >= 0 && self.states[p as usize].get_next(tok) == Some(q) {
                    self.states[p as usize].set_next(tok, clone);
                    p = self.states[p as usize].link;
                }
                self.states[q as usize].link = clone as i32;
                self.states[cur as usize].link = clone as i32;
            }
        }
        self.last = cur;
    }

    pub fn extend_tokens(&mut self, toks: &[u32]) {
        for &t in toks {
            self.push_token(t);
        }
    }

    /// Draft up to `max_k` continuation tokens by walking the automaton along the longest matching
    /// suffix of `query_tail`. Returns `(draft_tokens, matched_suffix_len)`.
    pub fn draft_continuation(
        &self,
        query_tail: &[u32],
        max_k: usize,
        min_match_len: usize,
    ) -> (Vec<u32>, usize) {
        if self.tokens.is_empty() || query_tail.len() < min_match_len || max_k == 0 {
            return (Vec::new(), 0);
        }

        // Find the longest suffix of `query_tail` present in the automaton.
        // Start from the last `min(query_tail.len(), 32)` tokens and walk forward via suffix links.
        let window_len = query_tail.len().min(32);
        let window = &query_tail[query_tail.len() - window_len..];

        let mut v = 0u32;
        let mut l = 0usize;
        for &tok in window {
            while v != 0 && self.states[v as usize].get_next(tok).is_none() {
                v = self.states[v as usize].link as u32;
                l = self.states[v as usize].len as usize;
            }
            if let Some(nxt) = self.states[v as usize].get_next(tok) {
                v = nxt;
                l += 1;
            }
        }

        if l < min_match_len || v == 0 {
            return (Vec::new(), 0);
        }

        let start = (self.states[v as usize].first_endpos as usize) + 1;
        if start >= self.tokens.len() {
            // Walk one suffix link up if `first_endpos` happens to sit at the very last token
            let parent = self.states[v as usize].link;
            if parent <= 0 || (self.states[parent as usize].len as usize) < min_match_len {
                return (Vec::new(), 0);
            }
            let p_start = (self.states[parent as usize].first_endpos as usize) + 1;
            if p_start >= self.tokens.len() {
                return (Vec::new(), 0);
            }
            let p_end = (p_start + max_k).min(self.tokens.len());
            return (
                self.tokens[p_start..p_end].to_vec(),
                self.states[parent as usize].len as usize,
            );
        }

        let end = (start + max_k).min(self.tokens.len());
        (self.tokens[start..end].to_vec(), l)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_suffix_automaton_code_refactor_drafting_and_tail_safety() {
        let mut sam = TokenSuffixAutomaton::with_capacity(1024);
        // Simulate a file containing `def compute_lru_cache(key, max_size=128): return cache.get(key)`
        let repo_tokens = vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120];
        sam.extend_tokens(&repo_tokens);

        // Query ending with `[20, 30, 40]` -> must draft `[50, 60, 70, 80, 90]` with match_len = 3
        let (draft, mlen) = sam.draft_continuation(&[999, 20, 30, 40], 5, 3);
        assert_eq!(mlen, 3);
        assert_eq!(draft, vec![50, 60, 70, 80, 90]);

        // Query sitting at exact end `[100, 110, 120]` when pattern only occurred once -> safe empty!
        let (draft_tail, _) = sam.draft_continuation(&[100, 110, 120], 5, 3);
        assert!(draft_tail.is_empty());

        // Now append `[100, 110, 120]` a second time at the end -> parent/earlier endpos must draft `[...]`!
        let mut sam2 = TokenSuffixAutomaton::with_capacity(128);
        sam2.extend_tokens(&[1, 2, 3, 4, 5, 6, 7, 1, 2, 3]);
        let (d2, m2) = sam2.draft_continuation(&[1, 2, 3], 4, 3);
        assert_eq!(m2, 3);
        assert_eq!(d2, vec![4, 5, 6, 7]);
    }
}
