"""`<10 us` Grammar-Assisted Lossless JSON Pushdown Automaton Draft Masker (`JsonPdaDraftMasker`).

Pre-indexes vocabulary token strings by character-class transition buckets so valid next-token masks
and top-`B` speculative draft candidate filters execute in `<50 us` cold and `<10 us` cached without
altering lossless target distribution verification when unchecked.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

# Flat PDA control modes
ROOT_START = 0
ROOT_DONE = 1
OBJ_START = 2
OBJ_EXPECT_KEY = 3
OBJ_AFTER_KEY = 4
OBJ_AFTER_VAL = 5
ARR_START = 6
ARR_AFTER_VAL = 7
VALUE_START = 8

KEY_STR = 9
KEY_ESC = 10
KEY_U1 = 11
KEY_U2 = 12
KEY_U3 = 13
KEY_U4 = 14

VAL_STR = 15
VAL_ESC = 16
VAL_U1 = 17
VAL_U2 = 18
VAL_U3 = 19
VAL_U4 = 20

NUM_SIGN = 21
NUM_ZERO = 22
NUM_INT = 23
NUM_DOT = 24
NUM_FRAC = 25
NUM_EXP_SIGN = 26
NUM_EXP_REQ = 27
NUM_EXP = 28

LIT_T1 = 29
LIT_T2 = 30
LIT_T3 = 31
LIT_F1 = 32
LIT_F2 = 33
LIT_F3 = 34
LIT_F4 = 35
LIT_N1 = 36
LIT_N2 = 37
LIT_N3 = 38

_WS_CHARS = frozenset(" \t\n\r")
_DIGITS = frozenset("0123456789")
_NONZERO_DIGITS = frozenset("123456789")
_HEX_CHARS = frozenset("0123456789abcdefABCDEF")
_SIMPLE_ESCAPES = frozenset('"\\/bfnrt')
_COMPLETABLE_NUM_MODES = frozenset((NUM_ZERO, NUM_INT, NUM_FRAC, NUM_EXP))
_WS_PASSTHROUGH_MODES = frozenset(
    (
        ROOT_START,
        ROOT_DONE,
        OBJ_START,
        OBJ_EXPECT_KEY,
        OBJ_AFTER_KEY,
        OBJ_AFTER_VAL,
        ARR_START,
        ARR_AFTER_VAL,
        VALUE_START,
    )
)
_LIT_EXPECTED: dict[int, tuple[str, int | None]] = {
    LIT_T1: ("r", LIT_T2),
    LIT_T2: ("u", LIT_T3),
    LIT_T3: ("e", None),
    LIT_F1: ("a", LIT_F2),
    LIT_F2: ("l", LIT_F3),
    LIT_F3: ("s", LIT_F4),
    LIT_F4: ("e", None),
    LIT_N1: ("u", LIT_N2),
    LIT_N2: ("l", LIT_N3),
    LIT_N3: ("l", None),
}

PdaState = tuple[int, tuple[str, ...]]


def _complete_value_mode(stack: tuple[str, ...]) -> int:
    if not stack:
        return ROOT_DONE
    return OBJ_AFTER_VAL if stack[-1] == "{" else ARR_AFTER_VAL


def _step_value_start_char(ch: str, stack: tuple[str, ...]) -> PdaState | None:
    if ch == "{":
        return (OBJ_START, (*stack, "{"))
    if ch == "[":
        return (ARR_START, (*stack, "["))
    if ch == '"':
        return (VAL_STR, stack)
    if ch == "-":
        return (NUM_SIGN, stack)
    if ch == "0":
        return (NUM_ZERO, stack)
    if ch in _NONZERO_DIGITS:
        return (NUM_INT, stack)
    if ch == "t":
        return (LIT_T1, stack)
    if ch == "f":
        return (LIT_F1, stack)
    if ch == "n":
        return (LIT_N1, stack)
    return None


def advance_pda_text(text: str, state: PdaState, *, require_root_object: bool = True) -> PdaState | None:
    """Advance `(mode, stack)` character-by-character across `text`, or return `None` on syntax error."""
    mode, stack = state
    idx = 0
    n = len(text)
    while idx < n:
        ch = text[idx]

        # Fast inner-string scan for consecutive printable chars
        if mode == KEY_STR or mode == VAL_STR:
            if ch == '"':
                mode = OBJ_AFTER_KEY if mode == KEY_STR else _complete_value_mode(stack)
                idx += 1
                continue
            if ch == "\\":
                mode = KEY_ESC if mode == KEY_STR else VAL_ESC
                idx += 1
                continue
            if ord(ch) < 0x20:
                return None
            idx += 1
            continue

        if mode in _COMPLETABLE_NUM_MODES:
            if mode == NUM_ZERO:
                if ch == ".":
                    mode = NUM_DOT
                    idx += 1
                    continue
                if ch == "e" or ch == "E":
                    mode = NUM_EXP_SIGN
                    idx += 1
                    continue
            elif mode == NUM_INT:
                if ch in _DIGITS:
                    idx += 1
                    continue
                if ch == ".":
                    mode = NUM_DOT
                    idx += 1
                    continue
                if ch == "e" or ch == "E":
                    mode = NUM_EXP_SIGN
                    idx += 1
                    continue
            elif mode == NUM_FRAC:
                if ch in _DIGITS:
                    idx += 1
                    continue
                if ch == "e" or ch == "E":
                    mode = NUM_EXP_SIGN
                    idx += 1
                    continue
            else:  # NUM_EXP
                if ch in _DIGITS:
                    idx += 1
                    continue
            # Delimiter or whitespace terminates the number; re-process `ch` in completed mode
            if ch in _WS_CHARS or ch in ",}]":
                mode = _complete_value_mode(stack)
                continue
            return None

        if mode in _WS_PASSTHROUGH_MODES and ch in _WS_CHARS:
            idx += 1
            continue

        if mode == ROOT_START:
            if require_root_object:
                if ch != "{":
                    return None
                mode, stack = OBJ_START, (*stack, "{")
            else:
                nxt = _step_value_start_char(ch, stack)
                if nxt is None:
                    return None
                mode, stack = nxt
        elif mode == ROOT_DONE:
            return None
        elif mode == OBJ_START:
            if ch == "}":
                if not stack or stack[-1] != "{":
                    return None
                stack = stack[:-1]
                mode = _complete_value_mode(stack)
            elif ch == '"':
                mode = KEY_STR
            else:
                return None
        elif mode == OBJ_EXPECT_KEY:
            if ch != '"':
                return None
            mode = KEY_STR
        elif mode == OBJ_AFTER_KEY:
            if ch != ":":
                return None
            mode = VALUE_START
        elif mode == OBJ_AFTER_VAL:
            if ch == ",":
                mode = OBJ_EXPECT_KEY
            elif ch == "}":
                if not stack or stack[-1] != "{":
                    return None
                stack = stack[:-1]
                mode = _complete_value_mode(stack)
            else:
                return None
        elif mode == ARR_START:
            if ch == "]":
                if not stack or stack[-1] != "[":
                    return None
                stack = stack[:-1]
                mode = _complete_value_mode(stack)
            else:
                nxt = _step_value_start_char(ch, stack)
                if nxt is None:
                    return None
                mode, stack = nxt
        elif mode == ARR_AFTER_VAL:
            if ch == ",":
                mode = VALUE_START
            elif ch == "]":
                if not stack or stack[-1] != "[":
                    return None
                stack = stack[:-1]
                mode = _complete_value_mode(stack)
            else:
                return None
        elif mode == VALUE_START:
            nxt = _step_value_start_char(ch, stack)
            if nxt is None:
                return None
            mode, stack = nxt
        elif mode == KEY_ESC or mode == VAL_ESC:
            is_k = mode == KEY_ESC
            if ch in _SIMPLE_ESCAPES:
                mode = KEY_STR if is_k else VAL_STR
            elif ch == "u":
                mode = KEY_U1 if is_k else VAL_U1
            else:
                return None
        elif KEY_U1 <= mode <= KEY_U4:
            if ch not in _HEX_CHARS:
                return None
            mode = KEY_STR if mode == KEY_U4 else (mode + 1)
        elif VAL_U1 <= mode <= VAL_U4:
            if ch not in _HEX_CHARS:
                return None
            mode = VAL_STR if mode == VAL_U4 else (mode + 1)
        elif mode == NUM_SIGN:
            if ch == "0":
                mode = NUM_ZERO
            elif ch in _NONZERO_DIGITS:
                mode = NUM_INT
            else:
                return None
        elif mode == NUM_DOT:
            if ch not in _DIGITS:
                return None
            mode = NUM_FRAC
        elif mode == NUM_EXP_SIGN:
            if ch == "+" or ch == "-":
                mode = NUM_EXP_REQ
            elif ch in _DIGITS:
                mode = NUM_EXP
            else:
                return None
        elif mode == NUM_EXP_REQ:
            if ch not in _DIGITS:
                return None
            mode = NUM_EXP
        elif mode in _LIT_EXPECTED:
            exp_ch, next_m = _LIT_EXPECTED[mode]
            if ch != exp_ch:
                return None
            mode = _complete_value_mode(stack) if next_m is None else next_m
        else:  # pragma: no cover
            return None

        idx += 1

    return (mode, stack)


class JsonPdaDraftMasker:
    """Pre-indexed RFC 8259 JSON Pushdown Automaton draft-token masker (`<10 us` cached state lookup)."""

    def __init__(
        self,
        vocab_tokens: Sequence[str],
        *,
        eos_token_ids: Iterable[int] = (),
        require_root_object: bool = True,
        max_cached_states: int = 2048,
    ) -> None:
        self.vocab_tokens: tuple[str, ...] = tuple(str(t) for t in vocab_tokens)
        self.vocab_size: int = len(self.vocab_tokens)
        self.eos_token_ids: frozenset[int] = frozenset(
            int(t) for t in eos_token_ids if 0 <= int(t) < self.vocab_size
        )
        self.require_root_object: bool = bool(require_root_object)
        self.max_cached_states: int = max(64, int(max_cached_states))
        self.initial_state: PdaState = (ROOT_START, ())

        # Pre-indexed vocabulary buckets
        self._eos_arr = np.array(sorted(self.eos_token_ids), dtype=np.int32)
        ws_only: list[int] = []
        nw_buckets: dict[str, list[int]] = {
            k: [] for k in ("{", "}", "[", "]", ":", ",", '"', "-", "digit", "t", "f", "n")
        }
        c0_digit: list[int] = []
        c0_dot: list[int] = []
        c0_exp: list[int] = []
        c0_sign: list[int] = []
        c0_hex: list[int] = []
        c0_esc: list[int] = []
        c0_lit: dict[str, list[int]] = {ch: [] for ch in "rualse"}

        str_safe_mask = np.zeros(self.vocab_size, dtype=bool)
        str_boundary: list[int] = []

        for tid, tok_s in enumerate(self.vocab_tokens):
            if tid in self.eos_token_ids or not tok_s:
                continue

            c0 = tok_s[0]
            if c0 in _DIGITS:
                c0_digit.append(tid)
            elif c0 == ".":
                c0_dot.append(tid)
            elif c0 in "eE":
                c0_exp.append(tid)
            if c0 in "+-":
                c0_sign.append(tid)
            if c0 in _HEX_CHARS:
                c0_hex.append(tid)
            if c0 in _SIMPLE_ESCAPES or c0 == "u":
                c0_esc.append(tid)
            if c0 in c0_lit:
                c0_lit[c0].append(tid)

            # String interior fast-path classification
            if all(ord(c) >= 0x20 and c != '"' and c != "\\" for c in tok_s):
                str_safe_mask[tid] = True
            else:
                q_pos = tok_s.find('"')
                prefix_before_quote = tok_s if q_pos == -1 else tok_s[:q_pos]
                if all(ord(c) >= 0x20 for c in prefix_before_quote):
                    str_boundary.append(tid)

            # Whitespace + first non-whitespace dispatch classification
            stripped = tok_s.lstrip(" \t\n\r")
            if not stripped:
                ws_only.append(tid)
                continue
            cnw = stripped[0]
            if cnw in _DIGITS:
                nw_buckets["digit"].append(tid)
            elif cnw in nw_buckets:
                nw_buckets[cnw].append(tid)

        self._ws_only_arr = np.array(ws_only, dtype=np.int32)
        self._nw_buckets: dict[str, tuple[int, ...]] = {k: tuple(v) for k, v in nw_buckets.items()}
        self._value_starter_ids: tuple[int, ...] = tuple(
            tid
            for k in ("{", "[", '"', "-", "digit", "t", "f", "n")
            for tid in nw_buckets[k]
        )
        self._delim_nw_ids: tuple[int, ...] = (
            *nw_buckets[","],
            *nw_buckets["}"],
            *nw_buckets["]"],
        )
        self._c0_digit = tuple(c0_digit)
        self._c0_dot = tuple(c0_dot)
        self._c0_exp = tuple(c0_exp)
        self._c0_sign = tuple(c0_sign)
        self._c0_hex = tuple(c0_hex)
        self._c0_esc = tuple(c0_esc)
        self._c0_lit = {ch: tuple(ids) for ch, ids in c0_lit.items()}
        self._str_safe_mask = str_safe_mask
        self._str_boundary = tuple(str_boundary)

        self._mask_cache: dict[PdaState, np.ndarray] = {}
        self._allowed_ids_cache: dict[PdaState, np.ndarray] = {}
        self._tok_step_cache: dict[tuple[PdaState, int], PdaState | None] = {}

    def clear_cache(self) -> None:
        self._mask_cache.clear()
        self._allowed_ids_cache.clear()
        self._tok_step_cache.clear()

    def is_complete(self, state: PdaState) -> bool:
        mode, stack = state
        return len(stack) == 0 and (mode == ROOT_DONE or mode in _COMPLETABLE_NUM_MODES)

    def advance_text(self, text: str, state: PdaState | None = None) -> PdaState | None:
        cur = self.initial_state if state is None else state
        return advance_pda_text(text, cur, require_root_object=self.require_root_object)

    def advance_token_id(self, token_id: int, state: PdaState | None = None) -> PdaState | None:
        cur = self.initial_state if state is None else state
        tid = int(token_id)
        if tid < 0 or tid >= self.vocab_size:
            return None
        key = (cur, tid)
        if key in self._tok_step_cache:
            return self._tok_step_cache[key]
        if tid in self.eos_token_ids:
            nxt: PdaState | None = (ROOT_DONE, ()) if self.is_complete(cur) else None
        else:
            tok_s = self.vocab_tokens[tid]
            if not tok_s:
                nxt = None
            elif (cur[0] == KEY_STR or cur[0] == VAL_STR) and self._str_safe_mask[tid]:
                nxt = cur
            else:
                nxt = advance_pda_text(tok_s, cur, require_root_object=self.require_root_object)
        if len(self._tok_step_cache) < self.max_cached_states * 16:
            self._tok_step_cache[key] = nxt
        return nxt

    def advance_tokens(self, token_ids: Iterable[int], state: PdaState | None = None) -> PdaState | None:
        cur: PdaState | None = self.initial_state if state is None else state
        for tid in token_ids:
            if cur is None:
                return None
            cur = self.advance_token_id(tid, cur)
        return cur

    def _candidate_buckets_for_mode(self, mode: int) -> tuple[Sequence[int], ...]:
        nb = self._nw_buckets
        if mode == ROOT_START:
            return (nb["{"] if self.require_root_object else self._value_starter_ids,)
        if mode == ROOT_DONE:
            return ()
        if mode == OBJ_START:
            return (nb['"'], nb["}"])
        if mode == OBJ_EXPECT_KEY:
            return (nb['"'],)
        if mode == OBJ_AFTER_KEY:
            return (nb[":"],)
        if mode == OBJ_AFTER_VAL:
            return (nb[","], nb["}"])
        if mode == ARR_START:
            return (nb["]"], self._value_starter_ids)
        if mode == ARR_AFTER_VAL:
            return (nb[","], nb["]"])
        if mode == VALUE_START:
            return (self._value_starter_ids,)
        if mode == KEY_ESC or mode == VAL_ESC:
            return (self._c0_esc,)
        if KEY_U1 <= mode <= KEY_U4 or VAL_U1 <= mode <= VAL_U4:
            return (self._c0_hex,)
        if mode == NUM_SIGN or mode == NUM_DOT or mode == NUM_EXP_REQ:
            return (self._c0_digit,)
        if mode == NUM_ZERO:
            return (self._c0_dot, self._c0_exp, self._delim_nw_ids)
        if mode == NUM_INT:
            return (self._c0_digit, self._c0_dot, self._c0_exp, self._delim_nw_ids)
        if mode == NUM_FRAC:
            return (self._c0_digit, self._c0_exp, self._delim_nw_ids)
        if mode == NUM_EXP_SIGN:
            return (self._c0_sign, self._c0_digit)
        if mode == NUM_EXP:
            return (self._c0_digit, self._delim_nw_ids)
        if mode in _LIT_EXPECTED:
            exp_ch, _ = _LIT_EXPECTED[mode]
            return (self._c0_lit[exp_ch],)
        return ()

    def valid_token_mask(self, state: PdaState | None = None) -> np.ndarray:
        """Return cached read-only boolean `[vocab_size]` mask of valid next tokens for `state`."""
        cur = self.initial_state if state is None else state
        cached = self._mask_cache.get(cur)
        if cached is not None:
            return cached

        mode, stack = cur
        if mode == KEY_STR or mode == VAL_STR:
            mask = self._str_safe_mask.copy()
            req_obj = self.require_root_object
            vocab = self.vocab_tokens
            for tid in self._str_boundary:
                if advance_pda_text(vocab[tid], cur, require_root_object=req_obj) is not None:
                    mask[tid] = True
        else:
            mask = np.zeros(self.vocab_size, dtype=bool)
            if (mode in _WS_PASSTHROUGH_MODES or mode in _COMPLETABLE_NUM_MODES) and self._ws_only_arr.size > 0:
                mask[self._ws_only_arr] = True
            if self.is_complete(cur) and self._eos_arr.size > 0:
                mask[self._eos_arr] = True

            req_obj = self.require_root_object
            vocab = self.vocab_tokens
            for bucket in self._candidate_buckets_for_mode(mode):
                for tid in bucket:
                    if advance_pda_text(vocab[tid], cur, require_root_object=req_obj) is not None:
                        mask[tid] = True

        mask.flags.writeable = False
        if len(self._mask_cache) >= self.max_cached_states:
            self._mask_cache.pop(next(iter(self._mask_cache)))
        self._mask_cache[cur] = mask
        return mask

    def allowed_token_ids(self, state: PdaState | None = None) -> np.ndarray:
        cur = self.initial_state if state is None else state
        cached = self._allowed_ids_cache.get(cur)
        if cached is not None:
            return cached
        ids = np.flatnonzero(self.valid_token_mask(cur)).astype(np.int32)
        ids.flags.writeable = False
        if len(self._allowed_ids_cache) >= self.max_cached_states:
            self._allowed_ids_cache.pop(next(iter(self._allowed_ids_cache)))
        self._allowed_ids_cache[cur] = ids
        return ids

    def filter_candidates(
        self,
        candidate_ids: Sequence[int],
        *,
        state: PdaState | None = None,
    ) -> list[int]:
        """Filter top-`B` candidate token IDs in `<3 us` without materializing a full vocab mask."""
        cur = self.initial_state if state is None else state
        cached_mask = self._mask_cache.get(cur)
        if cached_mask is not None:
            return [
                int(tid) for tid in candidate_ids if 0 <= int(tid) < self.vocab_size and bool(cached_mask[int(tid)])
            ]
        return [int(tid) for tid in candidate_ids if self.advance_token_id(int(tid), cur) is not None]

    def filter_topk_grid(
        self,
        toks_2d: list[list[int]],
        probs_2d: list[list[float]],
        *,
        state: PdaState | None = None,
    ) -> tuple[list[list[int]], list[list[float]]]:
        """Prune syntax-invalid draft branches across a `[depth, top_b]` speculative draft grid.

        Advances along the highest-probability valid branch at each depth; stops extending once
        the root JSON object completes or if no top-`B` candidate at depth `d` is valid JSON.
        """
        cur: PdaState | None = self.initial_state if state is None else state
        out_toks: list[list[int]] = []
        out_probs: list[list[float]] = []
        for row_t, row_p in zip(toks_2d, probs_2d, strict=False):
            if cur is None or self.is_complete(cur):
                break
            valid_t: list[int] = []
            valid_p: list[float] = []
            next_state_primary: PdaState | None = None
            for tid, prob in zip(row_t, row_p, strict=False):
                nxt = self.advance_token_id(int(tid), cur)
                if nxt is not None:
                    valid_t.append(int(tid))
                    valid_p.append(float(prob))
                    if next_state_primary is None:
                        next_state_primary = nxt
            if not valid_t:
                break
            pad_n = len(row_t) - len(valid_t)
            if pad_n > 0:
                valid_t.extend([valid_t[-1]] * pad_n)
                valid_p.extend([0.0] * pad_n)
            out_toks.append(valid_t)
            out_probs.append(valid_p)
            cur = next_state_primary
        return out_toks, out_probs

    def mask_draft_logits_numpy(self, logits_1d: np.ndarray, state: PdaState | None = None) -> np.ndarray:
        """Apply `-1e9` syntax mask to 1D NumPy draft logits if at least one valid token exists."""
        valid = self.valid_token_mask(state)
        if not np.any(valid):
            return logits_1d
        out = np.array(logits_1d, dtype=np.float32, copy=True)
        out[~valid] = -1e9
        return out

    def truncate_draft_sequence(self, draft_ids: Sequence[int], state: PdaState | None = None) -> list[int]:
        """Keep the longest valid JSON prefix of `draft_ids` starting from `state`."""
        cur: PdaState | None = self.initial_state if state is None else state
        accepted: list[int] = []
        for tid in draft_ids:
            if cur is None or self.is_complete(cur):
                break
            nxt = self.advance_token_id(int(tid), cur)
            if nxt is None:
                break
            accepted.append(int(tid))
            cur = nxt
        return accepted


__all__ = ["JsonPdaDraftMasker", "PdaState", "advance_pda_text"]
