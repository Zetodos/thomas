# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: RUF001
"""Pure-Python Factored PBSMT coverage-vector stack decoder & CPU neural rescorer.

Decodes Coptic chunks via coverage-vector stack search with:
- 4 standard Moses phrase features (direct/inverse phrase & lexical weights)
- Lexicalized MSD reordering (left-to-right + right-to-left) + distortion penalty
- Fast inner-loop 3-gram LM (`model-v1`'s `KoineNgramLM`)
- Factored lemma+morph realization and morph-template generalization (`GreekInflector`)
- Exact backward A* top-K N-best extraction over the recombination DAG
- Zero-retrain CPU-only neural N-best rescoring with frozen `model-v5`'s
  6-layer `koine-lm.safetensors`, `reverse.safetensors`, and `KoineAgreementCritic`
- Export to shared `ChunkTrace` / `ScoredCandidate` JSONL format.

Never imports `eval` or `fragments`; keeps MPS completely free (CPU-only).
"""

from __future__ import annotations

import heapq
import json
import math
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from zetodos_thomas.align.lemma_aligner import (
    LexicalTranslationModel,
    extract_coptic_right_context,
)
from zetodos_thomas.experiments.pbsmt.phrase_extractor import (
    CONTENT_OR_NEG_COPTIC_POS,
    ORIENT_DISC,
    ORIENT_MONO,
    ORIENT_SWAP,
    CopticFactoredToken,
    FactoredPhraseTable,
    coptic_source_tokens,
)
from zetodos_thomas.lexicon.ccl_lexicon import CclLexicon
from zetodos_thomas.morphology.agreement import KoineAgreementCritic
from zetodos_thomas.morphology.greek_inflector import (
    GreekInflector,
    realize_greek_tokens,
)
from zetodos_thomas.neural.constrained_beam import (
    CONTENT_COPTIC_POS,
    bipartite_lexicon_coverage,
    build_coptic_content_candidate_sets,
    count_greek_negations,
    extract_coptic_negation_events,
    negation_count_penalty,
)
from zetodos_thomas.neural.corpus import (
    greekify_coptic,
    normalize_greek_target,
    resolve_morpheme_loan_hint,
    serialize_coptic_morphemes,
    split_coptic_unit_for_neural,
)
from zetodos_thomas.neural.tokenizer import BilingualTokenizer
from zetodos_thomas.neural.transformer import (
    KoineCausalLM,
    KoineCausalLMConfig,
    KoineSeq2SeqTransformer,
    Seq2SeqConfig,
)
from zetodos_thomas.reconstruct.koine_lm import KoineNgramLM, morph_lm_key
from zetodos_thomas.schemas.candidate_trace import ChunkTrace, ScoredCandidate
from zetodos_thomas.schemas.generated import (
    GeneratedToken,
    GeneratedUnit,
    TokenAlternative,
)
from zetodos_thomas.schemas.linguistic import (
    CopticMorpheme,
    CopticUnit,
    GreekMorphFeatures,
)

# Complete Greek definite article table indexed by (case, number, gender)
_ARTICLE_BY_CNG: dict[tuple[str, str, str], str] = {
    ("N", "S", "M"): "ὁ",
    ("N", "S", "F"): "ἡ",
    ("N", "S", "N"): "τό",
    ("G", "S", "M"): "τοῦ",
    ("G", "S", "F"): "τῆς",
    ("G", "S", "N"): "τοῦ",
    ("D", "S", "M"): "τῷ",
    ("D", "S", "F"): "τῇ",
    ("D", "S", "N"): "τῷ",
    ("A", "S", "M"): "τόν",
    ("A", "S", "F"): "τήν",
    ("A", "S", "N"): "τό",
    ("N", "P", "M"): "οἱ",
    ("N", "P", "F"): "αἱ",
    ("N", "P", "N"): "τά",
    ("G", "P", "M"): "τῶν",
    ("G", "P", "F"): "τῶν",
    ("G", "P", "N"): "τῶν",
    ("D", "P", "M"): "τοῖς",
    ("D", "P", "F"): "ταῖς",
    ("D", "P", "N"): "τοῖς",
    ("A", "P", "M"): "τούς",
    ("A", "P", "F"): "τάς",
    ("A", "P", "N"): "τά",
}

_TEMPLATE_SLOT_CPOS: frozenset[str] = frozenset({"N", "V", "VSTAT", "VIMP", "ADV"})
_CONTENT_GREEK_POS: frozenset[str] = frozenset({"N-", "V-", "A-", "D-"})
_CONTENT_SRC_CPOS: frozenset[str] = frozenset(
    {"N", "V", "VSTAT", "VIMP", "VBD", "ADV", "NUM"}
)
_EXPLICIT_NEG_POS: frozenset[str] = frozenset(
    {"ANEGPST", "ANEGAOR", "ANEGJUS", "ANEGOPT"}
)
_NO_NULL_CONJ_LEMMAS: frozenset[str] = frozenset(
    {
        "ⲁⲩⲱ",
        "ⲁⲗⲗⲁ",
        "ϩⲟⲧⲁⲛ",
        "ⲉϣⲱⲡⲉ",
        "ⲉϣϫⲉ",
        "ϩⲓⲛⲁ",
        "ϫⲉⲕⲁⲥ",
        "ⲟⲩⲇⲉ",
        "ⲟⲩⲧⲉ",
        "ⲏ",
        "ⲙⲏ",
        "ⲙⲏⲡⲱⲥ",
        "ⲡⲗⲏⲛ",
        "ϣⲁⲛⲧⲉ",
    }
)
_GREEK_NEG_LEMMAS: frozenset[str] = frozenset(
    {
        "οὐ",
        "οὔ",
        "μή",
        "οὐδείς",
        "μηδείς",
        "οὐδέ",
        "μηδέ",
        "οὔτε",
        "μήτε",
        "οὐχί",
        "μήτι",
        "οὐκέτι",
        "μηκέτι",
        "οὔπω",
        "μήπω",
        "οὐδέποτε",
        "μηδέποτε",
        "μήποτε",
        "οὐδαμῶς",
        "χωρίς",
        "ἄνευ",
    }
)
_GREEK_NEG_SURFS: frozenset[str] = _GREEK_NEG_LEMMAS | frozenset(
    {
        "οὐκ",
        "οὐχ",
        "οὐδέν",
        "μηδέν",
        "οὐδένα",
        "μηδένα",
        "οὐδενί",
        "μηδενί",
        "οὐδενός",
        "μηδενός",
        "οὐδεμία",
        "μηδεμία",
        "οὐδεμίαν",
        "μηδεμίαν",
        "οὐθείς",
        "οὐθέν",
    }
)


def _span_requires_negation(span_tokens: Sequence[CopticFactoredToken]) -> bool:
    """Return True if a source span carries an explicit Coptic polarity marker."""
    for tok in span_tokens:
        if tok.pos in _EXPLICIT_NEG_POS:
            return True
        if tok.pos == "NEG" and tok.lemma != "ⲛ":
            return True
        if tok.pos == "EXIST" and tok.lemma == "ⲙⲛ":
            return True
    return False


def _target_has_negation(surfaces: Sequence[str], lemmas: Sequence[str]) -> bool:
    for s, lem in zip(surfaces, lemmas, strict=True):
        if lem in _GREEK_NEG_LEMMAS or s.lower() in _GREEK_NEG_SURFS:
            return True
    return False


def _has_malformed_diacritics(word: str) -> bool:
    """Reject synthetic inflections with invalid combining-mark ordering."""
    nfd = unicodedata.normalize("NFD", word)
    # Valid Greek vowel order places breathing before accent; accent-then-breathing
    # indicates a malformed synthetic combination (e.g. `ά̓`).
    prev_accent = False
    for ch in nfd:
        if ch in {"\u0301", "\u0300", "\u0342"}:
            prev_accent = True
        elif ch in {"\u0313", "\u0314"} and prev_accent:
            return True
        elif not unicodedata.combining(ch):
            prev_accent = False
    return False


def _strip_bare(word: str) -> str:
    nfd = unicodedata.normalize("NFD", word)
    return (
        "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
        .lower()
        .replace("ς", "σ")
    )


@dataclass(frozen=True)
class PbsmtWeights:
    """Log-linear inner-loop stack decoding feature weights."""

    w_p_ef: float = 0.85
    w_p_fe: float = 0.35
    w_lex_ef: float = 0.30
    w_lex_fe: float = 0.15
    w_lm: float = 0.38
    w_msd: float = 0.25
    w_dist: float = 0.22
    w_word: float = 1.30
    w_phrase: float = -0.35
    w_nt: float = 0.30
    w_loan: float = 1.40
    w_factored: float = -0.20
    beam_size: int = 32
    distortion_limit: int = 4
    max_phrase_len: int = 5
    max_options_per_span: int = 10
    nbest_size: int = 20

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RescoreWeights:
    """CPU neural N-best rescoring weights (tuned strictly on 51-verse NT dev)."""

    w_pbsmt: float = 0.30
    w_neural_lm: float = 0.45
    w_neural_rev: float = 1.15
    w_agree: float = 0.55
    w_loan: float = 1.20
    w_bipartite_cov: float = 0.90
    w_under_len: float = 0.80
    w_neg_pen: float = 1.00
    len_alpha: float = 0.90

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class _PhraseOption:
    """One instantiated translation option covering source span ``[f_start, f_end]``."""

    f_start: int
    f_end: int
    surfaces: tuple[str, ...]
    lemmas: tuple[str, ...]
    morph_sigs: tuple[str, ...]
    lm_keys: tuple[str, ...]
    surf_lowers: tuple[str, ...]
    internal_links: tuple[tuple[int, int], ...]
    log_p_ef: float
    log_p_fe: float
    log_lex_ef: float
    log_lex_fe: float
    msd_lr: tuple[float, float, float]
    msd_rl: tuple[float, float, float]
    nt_bonus: float
    loan_bonus: float
    is_factored: float
    base_score: float
    est_lm_score: float


@dataclass(slots=True)
class _StackHyp:
    """One stack hypothesis node with recombination backpointers for k-best."""

    g_score: float
    f_score: float
    cov_mask: int
    first_uncov: int
    max_cov: int
    last_src_start: int
    last_src_end: int
    last_msd_rl: tuple[float, float, float]
    k0: str
    k1: str
    s1: str
    parent: _StackHyp | None
    option: _PhraseOption | None
    step_score: float
    alt_edges: list[tuple[_StackHyp, _PhraseOption, float]] = field(
        default_factory=list
    )


@dataclass(frozen=True)
class PbsmtTokenInfo:
    """Per-token provenance produced by a PBSMT hypothesis."""

    surface: str
    lemma: str
    morph: GreekMorphFeatures
    coptic_seqs: tuple[int, ...]
    provenance: str


@dataclass(frozen=True)
class PbsmtHypothesis:
    """One complete PBSMT chunk hypothesis with full feature decomposition."""

    text: str
    tokens: tuple[PbsmtTokenInfo, ...]
    pbsmt_score: float
    features: dict[str, float]


def _parse_factor_cached(
    factor: str,
    cache: dict[str, tuple[str, str, GreekMorphFeatures, str]],
) -> tuple[str, str, GreekMorphFeatures, str]:
    """Parse ``lemma|pos:slots`` -> ``(lemma, sig, GreekMorphFeatures, lm_key)``."""
    hit = cache.get(factor)
    if hit is not None:
        return hit
    lem, _, sig = factor.partition("|")
    if ":" not in sig:
        mf = GreekMorphFeatures(pos=sig or "N-")
        sig = mf.signature()
    else:
        mf = GreekInflector.parse_signature(sig)
    lm_k = morph_lm_key(lem, mf)
    val = (lem, sig, mf, lm_k)
    cache[factor] = val
    return val


def _score_phrase_lm_internal(
    lm: KoineNgramLM,
    lm_keys: tuple[str, ...],
    surf_lowers: tuple[str, ...],
) -> float:
    """Approximate standalone LM score for future-cost estimation & option pruning."""
    if not lm_keys:
        return 0.0
    k0, k1, s1 = "<s>", "<s>", "<s>"
    tot = 0.0
    for k2, s2 in zip(lm_keys, surf_lowers, strict=True):
        tot += lm.score_step(k0=k0, k1=k1, k2=k2, s1=s1, s2=s2)
        k0, k1, s1 = k1, k2, s2
    return tot


def _compute_future_cost(
    n: int,
    options_by_span: dict[tuple[int, int], list[_PhraseOption]],
    w_lm: float,
) -> list[list[float]]:
    """Standard Koehn (2004) O(N^2) future-cost DP table ``cost[i][j]``."""
    neg_inf = -1e9
    cost = [[neg_inf] * (n + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        cost[i][i] = 0.0
    for (f_s, f_e), opts in options_by_span.items():
        if not opts:
            continue
        best = max(opt.base_score + w_lm * opt.est_lm_score for opt in opts)
        j = f_e + 1
        if best > cost[f_s][j]:
            cost[f_s][j] = best
    for length in range(2, n + 1):
        for i in range(0, n - length + 1):
            j = i + length
            best = cost[i][j]
            for k in range(i + 1, j):
                cand = cost[i][k] + cost[k][j]
                if cand > best:
                    best = cand
            cost[i][j] = best
    return cost


def _future_estimate(
    cov_mask: int,
    first_uncov: int,
    max_cov: int,
    n: int,
    future_cost: list[list[float]],
) -> float:
    """Compute O(distortion_limit) future cost for uncovered runs in ``cov_mask``."""
    if first_uncov >= n:
        return 0.0
    if max_cov < first_uncov:
        return future_cost[first_uncov][n]
    tot = 0.0
    pos = first_uncov
    limit = min(max_cov + 1, n)
    while pos < limit:
        if not ((cov_mask >> pos) & 1):
            start = pos
            while pos < limit and not ((cov_mask >> pos) & 1):
                pos += 1
            tot += future_cost[start][pos]
        else:
            pos += 1
    if limit < n:
        tot += future_cost[limit][n]
    return tot


class CpuNeuralRescorer:
    """Zero-retrain CPU-only rescorer using frozen model-v5 LM, Reverse, & Critic."""

    def __init__(
        self,
        *,
        tokenizer: BilingualTokenizer,
        koine_lm: KoineCausalLM | None,
        reverse_model: KoineSeq2SeqTransformer | None,
        agreement_critic: KoineAgreementCritic,
        analyzer_inflector: GreekInflector,
        paradigm_inflector: GreekInflector,
        ccl_lexicon: CclLexicon,
        lexical_model: LexicalTranslationModel | None = None,
        native_gloss_hints: dict[str, str] | None = None,
        seq2seq_cfg: Seq2SeqConfig | None = None,
        weights: RescoreWeights | None = None,
    ) -> None:
        self.device = torch.device("cpu")
        self.tokenizer = tokenizer
        self.koine_lm = koine_lm
        self.reverse_model = reverse_model
        self.agreement_critic = agreement_critic
        self.analyzer_inflector = analyzer_inflector
        self.paradigm_inflector = paradigm_inflector
        self.ccl_lexicon = ccl_lexicon
        self.lexical_model = lexical_model
        self.native_gloss_hints = native_gloss_hints
        self.weights = weights or RescoreWeights()

        # Match exact model-v5 reverse-model serialization flags
        self._greekify = bool(getattr(seq2seq_cfg, "greekify_source", True))
        self._canonicalize_preps = bool(
            getattr(seq2seq_cfg, "canonicalize_preps", True)
        )
        self._explicit_morph_cues = bool(
            getattr(seq2seq_cfg, "explicit_morph_cues", True)
        )
        self._decompose_compounds = bool(
            getattr(seq2seq_cfg, "decompose_compounds", True)
        )
        self._reverse_pure_coptic = bool(
            getattr(seq2seq_cfg, "reverse_pure_coptic", True)
        )
        self._known_coptic_lemmas: frozenset[str] = (
            frozenset(lexical_model._by_lemma.keys())
            if lexical_model is not None
            else frozenset()
        )

        if self.koine_lm is not None:
            self.koine_lm.to(self.device)
            self.koine_lm.eval()
        if self.reverse_model is not None:
            self.reverse_model.to(self.device)
            self.reverse_model.eval()

    @classmethod
    def from_model_v5_dir(
        cls,
        model_v5_dir: Path,
        *,
        weights: RescoreWeights | None = None,
        load_reverse: bool = True,
        load_lm: bool = True,
    ) -> CpuNeuralRescorer:
        """Load frozen model-v5 LM + reverse + critic strictly on CPU."""
        cpu = torch.device("cpu")
        tokenizer = BilingualTokenizer.load(model_v5_dir / "tokenizer.model")
        cfg = Seq2SeqConfig.model_validate(
            json.loads(
                (model_v5_dir / "seq2seq-config.json").read_text(encoding="utf-8")
            )
        )

        koine_lm: KoineCausalLM | None = None
        lm_path = model_v5_dir / "koine-lm.safetensors"
        lm_cfg_p = model_v5_dir / "koine-lm-config.json"
        if load_lm and lm_path.is_file() and lm_cfg_p.is_file():
            lm_cfg = KoineCausalLMConfig.model_validate(
                json.loads(lm_cfg_p.read_text(encoding="utf-8"))
            )
            koine_lm = KoineCausalLM.load_safetensors(lm_path, lm_cfg, device=cpu)

        reverse_model: KoineSeq2SeqTransformer | None = None
        rev_path = model_v5_dir / "reverse.safetensors"
        if load_reverse and rev_path.is_file():
            reverse_model = KoineSeq2SeqTransformer.load_safetensors(
                rev_path, cfg, device=cpu
            )

        from zetodos_thomas.neural.decoder_v2 import load_analyzer_inflector

        analyzer_inf = load_analyzer_inflector(model_v5_dir)
        paradigm_inf = GreekInflector.load_shards(model_v5_dir)
        analyzer_inf.engine_generation = "v5"
        paradigm_inf.engine_generation = "v5"
        ccl_lex = CclLexicon.load_json(model_v5_dir / "ccl-loanwords.json")
        lex_model = (
            LexicalTranslationModel.load_shards(model_v5_dir)
            if any(model_v5_dir.glob("lemma-align-*.json"))
            else None
        )
        gloss_p = model_v5_dir / "native-gloss-hints.json"
        native_gloss: dict[str, str] | None = None
        if gloss_p.is_file():
            raw_g = json.loads(gloss_p.read_text(encoding="utf-8"))
            if isinstance(raw_g, dict):
                native_gloss = {str(k): str(v) for k, v in raw_g.items()}

        critic = KoineAgreementCritic(
            analyzer_inf,
            paradigm_inf,
            contract_participles=True,
            extended_predicates=True,
        )
        return cls(
            tokenizer=tokenizer,
            koine_lm=koine_lm,
            reverse_model=reverse_model,
            agreement_critic=critic,
            analyzer_inflector=analyzer_inf,
            paradigm_inflector=paradigm_inf,
            ccl_lexicon=ccl_lex,
            lexical_model=lex_model,
            native_gloss_hints=native_gloss,
            seq2seq_cfg=cfg,
            weights=weights,
        )

    @torch.no_grad()
    def _score_reverse_batch(
        self,
        cands_txt: Sequence[str],
        c_tgt_ids: list[int],
    ) -> list[float]:
        """Batched CPU reverse log-likelihood ``log P_rev(Coptic | Greek)``."""
        if self.reverse_model is None or not cands_txt:
            return [0.0 for _ in cands_txt]
        pad_id = self.tokenizer.pad_id
        c_len_norm = max(len(c_tgt_ids) - 1, 1) ** self.weights.len_alpha
        scores = [-20.0 for _ in cands_txt]
        valid_idxs: list[int] = []
        src_seqs: list[list[int]] = []
        for idx, g_txt in enumerate(cands_txt):
            if not g_txt:
                continue
            valid_idxs.append(idx)
            src_seqs.append(self.tokenizer.encode(f"<REV_COPTIC> {g_txt}"))
        if not valid_idxs:
            return scores
        bsz = len(src_seqs)
        max_s = max(len(s) for s in src_seqs)
        src_batch = torch.full(
            (bsz, max_s), pad_id, dtype=torch.long, device=self.device
        )
        for row_i, seq in enumerate(src_seqs):
            src_batch[row_i, : len(seq)] = torch.tensor(
                seq, dtype=torch.long, device=self.device
            )
        tgt_in = torch.tensor(
            [c_tgt_ids[:-1]], dtype=torch.long, device=self.device
        ).expand(bsz, -1)
        tgt_out = torch.tensor(
            [c_tgt_ids[1:]], dtype=torch.long, device=self.device
        ).expand(bsz, -1)
        mem, src_pad_mask = self.reverse_model.encode(src_batch)
        logits, _ = self.reverse_model.decode(
            tgt_in, mem, src_pad_mask, return_cross_attn=False
        )
        lp = F.log_softmax(logits, dim=-1)
        tok_lp = lp.gather(2, tgt_out.unsqueeze(-1)).squeeze(-1)
        mask = tgt_out.ne(pad_id).float()
        totals = (tok_lp * mask).sum(dim=1).cpu().tolist()
        for row_i, orig_idx in enumerate(valid_idxs):
            scores[orig_idx] = float(totals[row_i]) / c_len_norm
        return scores

    @torch.no_grad()
    def score_candidates(
        self,
        morphemes: Sequence[CopticMorpheme],
        hypotheses: Sequence[PbsmtHypothesis],
    ) -> list[tuple[PbsmtHypothesis, list[int], dict[str, float], float]]:
        """Compute CPU neural LM + reverse + agreement features and total score."""
        if not hypotheses:
            return []
        w = self.weights
        cands_txt = [normalize_greek_target(h.text) for h in hypotheses]
        cands_ids = [
            self.tokenizer.encode(txt)
            if txt
            else [self.tokenizer.bos_id, self.tokenizer.eos_id]
            for txt in cands_txt
        ]

        # 1. Standalone 6-layer Koine Causal LM on CPU
        lm_scores = [0.0 for _ in hypotheses]
        if self.koine_lm is not None:
            raw_lm = self.koine_lm.score_token_seqs(cands_ids, device=self.device)
            for idx, (seq, val) in enumerate(zip(cands_ids, raw_lm, strict=True)):
                lm_scores[idx] = val / (max(len(seq) - 1, 1) ** w.len_alpha)

        # 2. Reverse noisy-channel model P_rev(pure Coptic | Greek) on CPU
        rev_scores = [0.0 for _ in hypotheses]
        if self.reverse_model is not None:
            coptic_only, _ = serialize_coptic_morphemes(
                morphemes,
                ccl_lexicon=None if self._reverse_pure_coptic else self.ccl_lexicon,
                domain_tag="<DOM_NT>",
                greekify=self._greekify,
                unaccented_hints=False,
                native_gloss_hints=(
                    None if self._reverse_pure_coptic else self.native_gloss_hints
                ),
                canonicalize_preps=self._canonicalize_preps,
                explicit_morph_cues=self._explicit_morph_cues,
                decompose_compounds=self._decompose_compounds,
                known_coptic_lemmas=self._known_coptic_lemmas or None,
                legacy_engine=False,
            )
            c_tgt_ids = self.tokenizer.encode(coptic_only)
            rev_scores = self._score_reverse_batch(cands_txt, c_tgt_ids)

        # 3. Expected CCL loanwords & bilingual lexicon coverage
        expected_loans: Counter[str] = Counter()
        for m in morphemes:
            g_hint = resolve_morpheme_loan_hint(m, self.ccl_lexicon, legacy=False)
            if g_hint:
                expected_loans[_strip_bare(g_hint)] += 1
        n_exp_loans = sum(expected_loans.values())

        coptic_cand_sets = build_coptic_content_candidate_sets(
            morphemes,
            ccl_lexicon=self.ccl_lexicon,
            lexical_model=self.lexical_model,
            native_gloss_hints=self.native_gloss_hints,
        )
        n_cop_content = sum(1 for m in morphemes if m.pos in CONTENT_COPTIC_POS)
        n_cop_negs = len(extract_coptic_negation_events(morphemes))

        scored: list[tuple[PbsmtHypothesis, list[int], dict[str, float], float]] = []
        for idx, (hyp, g_txt, seq) in enumerate(
            zip(hypotheses, cands_txt, cands_ids, strict=True)
        ):
            words = g_txt.split() if g_txt else []
            n_toks = max(len(seq) - 1, 1)
            pbsmt_norm = hyp.pbsmt_score / max(len(morphemes), 1)
            agree_pen = self.agreement_critic.agreement_penalty(words) if words else 0.0
            g_negs = count_greek_negations(words) if words else 0
            neg_pen = negation_count_penalty(n_cop_negs, g_negs)

            gl_counts: Counter[str] = Counter()
            p_content_lems: list[str] = []
            for wd in words:
                parses = self.analyzer_inflector.analyze_surface(wd)
                if parses:
                    lem, mf, _ = parses[0]
                else:
                    lem, mf = wd.lower(), GreekMorphFeatures(pos="UNK")
                bl = _strip_bare(lem)
                bs = _strip_bare(wd)
                gl_counts[bl] += 1
                if bs != bl:
                    gl_counts[bs] += 1
                if mf.pos in {"N-", "V-", "A-", "D-", "X-"}:
                    p_content_lems.append(bl)

            loan_cov = (
                sum(min(cnt, gl_counts[el]) for el, cnt in expected_loans.items())
                / n_exp_loans
                if n_exp_loans > 0
                else 0.0
            )
            bip_cov = (
                bipartite_lexicon_coverage(coptic_cand_sets, p_content_lems)
                if coptic_cand_sets
                else 0.0
            )
            under_pen = 0.0
            if n_cop_content > 0:
                min_exp = max(1.0, 0.80 * n_cop_content)
                max_exp = max(n_cop_content + 3.0, 1.35 * n_cop_content)
                if len(p_content_lems) < min_exp:
                    under_pen = (min_exp - len(p_content_lems)) / n_cop_content
                elif len(p_content_lems) > max_exp:
                    under_pen = (len(p_content_lems) - max_exp) / n_cop_content

            total = (
                w.w_pbsmt * pbsmt_norm
                + w.w_neural_lm * lm_scores[idx]
                + w.w_neural_rev * rev_scores[idx]
                - w.w_agree * agree_pen
                + w.w_loan * loan_cov
                + w.w_bipartite_cov * bip_cov
                - w.w_under_len * under_pen
                - w.w_neg_pen * neg_pen
            )
            feats: dict[str, float] = {
                **hyp.features,
                "pbsmt_norm": round(pbsmt_norm, 4),
                "neural_lm": round(lm_scores[idx], 4),
                "neural_rev": round(rev_scores[idx], 4),
                "agree_pen": round(agree_pen, 4),
                "loan_cov": round(loan_cov, 4),
                "bipartite_cov": round(bip_cov, 4),
                "under_len_pen": round(under_pen, 4),
                "neg_pen": round(neg_pen, 4),
                "bpe_len": float(n_toks),
            }
            scored.append((hyp, seq, feats, round(total, 4)))

        scored.sort(key=lambda row: (-row[3], -row[0].pbsmt_score, row[0].text))
        return scored


class FactoredPbsmtDecoder:
    """Factored PBSMT stack decoder with optional CPU neural N-best rescoring."""

    def __init__(
        self,
        *,
        phrase_table: FactoredPhraseTable,
        ngram_lm: KoineNgramLM,
        paradigm_inflector: GreekInflector,
        analyzer_inflector: GreekInflector | None = None,
        ccl_lexicon: CclLexicon | None = None,
        lexical_model: LexicalTranslationModel | None = None,
        weights: PbsmtWeights | None = None,
        rescorer: CpuNeuralRescorer | None = None,
        use_rescorer: bool = True,
        max_morphemes: int = 72,
        min_tail_morphemes: int = 10,
    ) -> None:
        self.phrase_table = phrase_table
        self.ngram_lm = ngram_lm
        self.paradigm_inflector = paradigm_inflector
        self.analyzer_inflector = analyzer_inflector or paradigm_inflector
        self.ccl_lexicon = ccl_lexicon
        self.lexical_model = lexical_model
        self.weights = weights or PbsmtWeights()
        self.rescorer = rescorer
        self.use_rescorer = use_rescorer and rescorer is not None
        self.max_morphemes = max_morphemes
        self.min_tail_morphemes = min_tail_morphemes

        self._factor_cache: dict[str, tuple[str, str, GreekMorphFeatures, str]] = {}
        self._inflect_cache: dict[tuple[str, str], str] = {}

    @classmethod
    def from_model_dirs(
        cls,
        *,
        phrase_table: FactoredPhraseTable,
        model_v1_dir: Path,
        model_v5_dir: Path,
        weights: PbsmtWeights | None = None,
        rescore_weights: RescoreWeights | None = None,
        load_neural_rescorer: bool = True,
    ) -> FactoredPbsmtDecoder:
        """Load offline PBSMT decoder with v1 n-gram LM and optional v5 CPU rescorer."""
        ngram_lm = KoineNgramLM.load_shards(model_v1_dir)
        paradigm_inf = GreekInflector.load_shards(model_v5_dir)
        paradigm_inf.engine_generation = "v5"
        from zetodos_thomas.neural.decoder_v2 import load_analyzer_inflector

        analyzer_inf = load_analyzer_inflector(model_v5_dir)
        analyzer_inf.engine_generation = "v5"
        ccl_lex = CclLexicon.load_json(model_v5_dir / "ccl-loanwords.json")
        lex_model = LexicalTranslationModel.load_shards(model_v5_dir)

        rescorer: CpuNeuralRescorer | None = None
        if load_neural_rescorer:
            rescorer = CpuNeuralRescorer.from_model_v5_dir(
                model_v5_dir,
                weights=rescore_weights,
            )

        return cls(
            phrase_table=phrase_table,
            ngram_lm=ngram_lm,
            paradigm_inflector=paradigm_inf,
            analyzer_inflector=analyzer_inf,
            ccl_lexicon=ccl_lex,
            lexical_model=lex_model,
            weights=weights,
            rescorer=rescorer,
            use_rescorer=load_neural_rescorer,
        )

    def _inflect_cached(self, lemma: str, sig: str, mf: GreekMorphFeatures) -> str:
        key = (lemma, sig)
        hit = self._inflect_cache.get(key)
        if hit is not None:
            return hit
        surf = normalize_greek_target(self.paradigm_inflector.inflect(lemma, mf))
        if not surf:
            surf = normalize_greek_target(lemma) or lemma
        self._inflect_cache[key] = surf
        return surf

    def _resolve_gender(self, lemma: str, fallback: str | None = None) -> str:
        g = self.paradigm_inflector.lemma_gender(lemma)
        if g:
            return g
        if self.ccl_lexicon is not None:
            cg = self.ccl_lexicon.greek_gender(lemma)
            if cg:
                return cg
        return fallback or "M"

    def _make_option(
        self,
        *,
        f_start: int,
        f_end: int,
        surfaces: tuple[str, ...],
        lemmas: tuple[str, ...],
        morph_sigs: tuple[str, ...],
        lm_keys: tuple[str, ...],
        internal_links: tuple[tuple[int, int], ...],
        log_p_ef: float,
        log_p_fe: float,
        log_lex_ef: float,
        log_lex_fe: float,
        msd_lr: tuple[float, float, float],
        msd_rl: tuple[float, float, float],
        nt_bonus: float,
        loan_bonus: float,
        is_factored: float,
    ) -> _PhraseOption:
        w = self.weights
        surf_lowers = tuple(s.lower() for s in surfaces)
        base_score = (
            w.w_p_ef * log_p_ef
            + w.w_p_fe * log_p_fe
            + w.w_lex_ef * log_lex_ef
            + w.w_lex_fe * log_lex_fe
            + w.w_word * len(surfaces)
            + w.w_phrase
            + w.w_nt * nt_bonus
            + w.w_loan * loan_bonus
            + w.w_factored * is_factored
        )
        est_lm = _score_phrase_lm_internal(self.ngram_lm, lm_keys, surf_lowers)
        return _PhraseOption(
            f_start=f_start,
            f_end=f_end,
            surfaces=surfaces,
            lemmas=lemmas,
            morph_sigs=morph_sigs,
            lm_keys=lm_keys,
            surf_lowers=surf_lowers,
            internal_links=internal_links,
            log_p_ef=log_p_ef,
            log_p_fe=log_p_fe,
            log_lex_ef=log_lex_ef,
            log_lex_fe=log_lex_fe,
            msd_lr=msd_lr,
            msd_rl=msd_rl,
            nt_bonus=nt_bonus,
            loan_bonus=loan_bonus,
            is_factored=is_factored,
            base_score=base_score,
            est_lm_score=est_lm,
        )

    def _lexical_candidates_for_token(
        self,
        tok: CopticFactoredToken,
        morphemes: Sequence[CopticMorpheme],
    ) -> list[tuple[str, str, float, float, float]]:
        """Return ``(g_lem, g_pos, log_p_ef, log_p_fe, loan_flag)`` for one token."""
        merged: dict[tuple[str, str], tuple[float, float, float]] = {}

        # 1. CCL/DDGLC loanword resolution
        m_orig = morphemes[tok.orig_idx]
        if self.ccl_lexicon is not None:
            g_hint = resolve_morpheme_loan_hint(m_orig, self.ccl_lexicon, legacy=False)
            if g_hint:
                g_pos = (
                    "V-"
                    if tok.pos in {"V", "VSTAT", "VIMP", "VBD"}
                    else "D-"
                    if tok.pos in {"ADV", "IMOD"}
                    else "N-"
                )
                merged[(g_hint, g_pos)] = (-0.15, -0.30, 1.0)
            for seed_lem, seed_pos in self.phrase_table.ccl_seeds.get(tok.key, [])[:2]:
                if tok.lang == "Greek" or len(tok.lemma) >= 4:
                    merged.setdefault((seed_lem, seed_pos), (-0.45, -0.60, 0.8))

        # 2. eflomal word alignment table from phrase table
        for g_lem, g_pos, l_ef, l_fe in self.phrase_table.word_lex_ef.get(tok.key, [])[
            :5
        ]:
            key = (g_lem, g_pos)
            prev = merged.get(key)
            if prev is None:
                merged[key] = (l_ef, l_fe, 0.0)
            else:
                merged[key] = (max(prev[0], l_ef), max(prev[1], l_fe), prev[2])

        # 3. LexicalTranslationModel fallback (handles orth/ao/ae + right context;
        #    pass ccl_lexicon=None because step 1 already applies guarded CCL lookup)
        if self.lexical_model is not None:
            r_ctx = extract_coptic_right_context(morphemes, tok.orig_idx)
            lex_hits = self.lexical_model.lookup(
                coptic_lemma=tok.lemma,
                coptic_pos=tok.pos,
                coptic_norm=tok.norm,
                lang=tok.lang,
                ccl_lexicon=None,
                right_ctx=r_ctx,
            )
            for cand in lex_hits[:5]:
                l_ef = math.log(max(cand.prob_g_given_c, 1e-4))
                l_fe = math.log(max(cand.prob_c_given_g, 1e-4))
                loan_f = 1.0 if cand.provenance == "L" else 0.0
                key = (cand.greek_lemma, cand.greek_pos)
                prev = merged.get(key)
                if prev is None:
                    merged[key] = (l_ef, l_fe, loan_f)
                else:
                    merged[key] = (
                        max(prev[0], l_ef),
                        max(prev[1], l_fe),
                        max(prev[2], loan_f),
                    )

        ranked = [
            (gl, gp, lef, lfe, lf) for (gl, gp), (lef, lfe, lf) in merged.items() if gl
        ]
        ranked.sort(key=lambda r: -(r[2] + 0.35 * r[3] + 1.5 * r[4]))
        return ranked[:6]

    def _realize_morph_variants(
        self,
        g_lem: str,
        g_pos: str,
        tok: CopticFactoredToken,
        left_tok: CopticFactoredToken | None,
    ) -> list[tuple[str, str, GreekMorphFeatures, str]]:
        """Generate top 2-4 plausible Koine inflections for an OOV / loanword lemma."""
        variants: list[GreekMorphFeatures] = []
        if g_pos in {"N-", "A-", "NPROP"}:
            gnd = self._resolve_gender(g_lem)
            num = "P" if (left_tok and "_pl" in left_tok.key) else "S"
            cases: tuple[str, ...]
            if left_tok and left_tok.pos == "PREP":
                cases = ("D", "G", "A")
            else:
                cases = ("N", "A", "G", "D")
            for c in cases[:3]:
                variants.append(
                    GreekMorphFeatures(
                        pos="A-" if g_pos == "A-" else "N-",
                        case=c,
                        number=num,
                        gender=gnd,
                    )
                )
        elif g_pos == "V-":
            if tok.pos == "VIMP":
                variants.extend(
                    [
                        GreekMorphFeatures(
                            pos="V-",
                            person="2",
                            tense="A",
                            voice="A",
                            mood="D",
                            number="S",
                        ),
                        GreekMorphFeatures(
                            pos="V-",
                            person="2",
                            tense="P",
                            voice="A",
                            mood="D",
                            number="P",
                        ),
                    ]
                )
            elif tok.pos == "VSTAT":
                variants.extend(
                    [
                        GreekMorphFeatures(
                            pos="V-",
                            tense="X",
                            voice="P",
                            mood="P",
                            case="N",
                            number="S",
                            gender="M",
                        ),
                        GreekMorphFeatures(
                            pos="V-",
                            tense="P",
                            voice="A",
                            mood="P",
                            case="N",
                            number="S",
                            gender="M",
                        ),
                    ]
                )
            else:
                variants.extend(
                    [
                        GreekMorphFeatures(
                            pos="V-",
                            person="3",
                            tense="A",
                            voice="A",
                            mood="I",
                            number="S",
                        ),
                        GreekMorphFeatures(
                            pos="V-",
                            person="3",
                            tense="P",
                            voice="A",
                            mood="I",
                            number="S",
                        ),
                        GreekMorphFeatures(
                            pos="V-",
                            tense="A",
                            voice="A",
                            mood="N",
                        ),
                        GreekMorphFeatures(
                            pos="V-",
                            tense="P",
                            voice="A",
                            mood="P",
                            case="N",
                            number="S",
                            gender="M",
                        ),
                    ]
                )
        else:
            variants.append(GreekMorphFeatures(pos=g_pos or "D-"))

        out: list[tuple[str, str, GreekMorphFeatures, str]] = []
        seen_s: set[str] = set()
        for mf in variants:
            sig = mf.signature()
            surf = self._inflect_cached(g_lem, sig, mf)
            if surf and surf not in seen_s:
                seen_s.add(surf)
                out.append((surf, sig, mf, morph_lm_key(g_lem, mf)))
        return out

    def _collect_span_options(
        self,
        src_tokens: Sequence[CopticFactoredToken],
        morphemes: Sequence[CopticMorpheme],
    ) -> dict[tuple[int, int], list[_PhraseOption]]:
        """Collect & prune surface, factored, template, CCL, and NULL phrase options."""
        n = len(src_tokens)
        w = self.weights
        pt = self.phrase_table
        options_by_span: dict[tuple[int, int], list[_PhraseOption]] = {}

        # Precompute expected CCL loanword bare Greek lemmas per source token
        loan_bare_at: list[str | None] = []
        for tok in src_tokens:
            if self.ccl_lexicon is not None:
                gh = resolve_morpheme_loan_hint(
                    morphemes[tok.orig_idx], self.ccl_lexicon, legacy=False
                )
                loan_bare_at.append(_strip_bare(gh) if gh else None)
            else:
                loan_bare_at.append(None)

        # Precompute lexical candidates per content token (used by templates & OOV)
        lex_cands_at: list[list[tuple[str, str, float, float, float]]] = [
            self._lexical_candidates_for_token(tok, morphemes)
            if tok.pos in CONTENT_OR_NEG_COPTIC_POS or not pt.lookup_surface((tok.key,))
            else []
            for tok in src_tokens
        ]

        for f_s in range(n):
            max_e = min(n - 1, f_s + w.max_phrase_len - 1)
            for f_e in range(f_s, max_e + 1):
                span_toks = src_tokens[f_s : f_e + 1]
                span_len = f_e - f_s + 1
                f_keys = tuple(tok.key for tok in span_toks)
                span_loans = {
                    lb for k in range(f_s, f_e + 1) if (lb := loan_bare_at[k])
                }
                req_neg = _span_requires_negation(span_toks)
                n_src_content = sum(
                    1 for tok in span_toks if tok.cpos in _CONTENT_SRC_CPOS
                )
                by_surf: dict[tuple[str, ...], _PhraseOption] = {}

                def _add_opt(
                    opt: _PhraseOption,
                    target_map: dict[tuple[str, ...], _PhraseOption] = by_surf,
                ) -> None:
                    prev = target_map.get(opt.surfaces)
                    if prev is None or (
                        opt.base_score + w.w_lm * opt.est_lm_score
                        > prev.base_score + w.w_lm * prev.est_lm_score
                    ):
                        target_map[opt.surfaces] = opt

                # (a) Attested surface Greek phrases
                raw_surf_hits = pt.lookup_surface(f_keys)
                has_non_ot_hapax = any(
                    pe.count_nt > 0.0 or pe.count_ot > 1.0 for pe in raw_surf_hits
                )
                for pe in raw_surf_hits:
                    # Drop single-occurrence Swete OT noise when cleaner hits exist
                    if (
                        span_len == 1
                        and pe.count_nt == 0.0
                        and pe.count_ot <= 1.0
                        and (has_non_ot_hapax or bool(lex_cands_at[f_s]))
                    ):
                        continue
                    lems: list[str] = []
                    sigs: list[str] = []
                    lm_ks: list[str] = []
                    n_trg_content = 0
                    for fac in pe.target_factors:
                        lem, sig, mf, lmk = _parse_factor_cached(
                            fac, self._factor_cache
                        )
                        lems.append(lem)
                        sigs.append(sig)
                        lm_ks.append(lmk)
                        if mf.pos in _CONTENT_GREEK_POS:
                            n_trg_content += 1
                    # Never allow a phrase to swallow an explicit Coptic negation
                    if req_neg and not _target_has_negation(pe.target_surfaces, lems):
                        continue
                    # Guard against multiword phrases dropping ALL content words
                    if (
                        span_len >= 2
                        and n_src_content >= 1
                        and pe.count_nt < 5.0
                        and n_trg_content == 0
                    ):
                        continue
                    loan_b = (
                        1.0
                        if span_loans
                        and any(_strip_bare(l_it) in span_loans for l_it in lems)
                        else 0.0
                    )
                    _add_opt(
                        self._make_option(
                            f_start=f_s,
                            f_end=f_e,
                            surfaces=pe.target_surfaces,
                            lemmas=tuple(lems),
                            morph_sigs=tuple(sigs),
                            lm_keys=tuple(lm_ks),
                            internal_links=pe.internal_links,
                            log_p_ef=pe.log_p_ef,
                            log_p_fe=pe.log_p_fe,
                            log_lex_ef=pe.log_lex_ef,
                            log_lex_fe=pe.log_lex_fe,
                            msd_lr=pe.msd_lr,
                            msd_rl=pe.msd_rl,
                            nt_bonus=1.0 if pe.count_nt > 0.0 else 0.0,
                            loan_bonus=loan_b,
                            is_factored=0.0,
                        )
                    )

                # (b) Factored lemma+morph phrases realized via GreekInflector
                for fe in pt.lookup_factored(f_keys):
                    if (
                        span_len == 1
                        and fe.count_nt == 0.0
                        and fe.count_ot <= 1.0
                        and (has_non_ot_hapax or bool(lex_cands_at[f_s]))
                    ):
                        continue
                    surfs_f: list[str] = []
                    lems_f: list[str] = []
                    sigs_f: list[str] = []
                    lm_ks_f: list[str] = []
                    n_trg_content_f = 0
                    malformed = False
                    for fac in fe.target_factors:
                        lem, sig, mf, lmk = _parse_factor_cached(
                            fac, self._factor_cache
                        )
                        surf = self._inflect_cached(lem, sig, mf)
                        if _has_malformed_diacritics(surf):
                            malformed = True
                            break
                        surfs_f.append(surf)
                        lems_f.append(lem)
                        sigs_f.append(sig)
                        lm_ks_f.append(lmk)
                        if mf.pos in _CONTENT_GREEK_POS:
                            n_trg_content_f += 1
                    if malformed or not surfs_f:
                        continue
                    if req_neg and not _target_has_negation(surfs_f, lems_f):
                        continue
                    if (
                        span_len >= 2
                        and n_src_content >= 1
                        and fe.count_nt < 5.0
                        and n_trg_content_f == 0
                    ):
                        continue
                    # Preserve already-attested exact surface realization
                    if tuple(surfs_f) in by_surf:
                        continue
                    loan_b = (
                        1.0
                        if span_loans
                        and any(_strip_bare(l_it) in span_loans for l_it in lems_f)
                        else 0.0
                    )
                    _add_opt(
                        self._make_option(
                            f_start=f_s,
                            f_end=f_e,
                            surfaces=tuple(surfs_f),
                            lemmas=tuple(lems_f),
                            morph_sigs=tuple(sigs_f),
                            lm_keys=tuple(lm_ks_f),
                            internal_links=fe.internal_links,
                            log_p_ef=fe.log_p_ef,
                            log_p_fe=fe.log_p_fe,
                            log_lex_ef=fe.log_lex_ef,
                            log_lex_fe=fe.log_lex_fe,
                            msd_lr=fe.msd_lr,
                            msd_rl=fe.msd_rl,
                            nt_bonus=1.0 if fe.count_nt > 0.0 else 0.0,
                            loan_bonus=loan_b,
                            is_factored=0.5,
                        )
                    )

                # (c) Factored 1-content-slot morph templates (spans length 2..4)
                if 2 <= span_len <= 4:
                    content_idxs = [
                        k - f_s
                        for k in range(f_s, f_e + 1)
                        if src_tokens[k].cpos in _TEMPLATE_SLOT_CPOS
                    ]
                    if len(content_idxs) == 1:
                        s_rel = content_idxs[0]
                        slot_tok = src_tokens[f_s + s_rel]
                        pat = tuple(
                            f"<{slot_tok.cpos}>"
                            if j == s_rel
                            else src_tokens[f_s + j].key
                            for j in range(span_len)
                        )
                        tmpls = pt.lookup_templates(pat)
                        cands = lex_cands_at[f_s + s_rel]
                        if tmpls and cands:
                            for g_lem, g_pos, l_ef, l_fe, loan_f in cands[:3]:
                                head_gnd = self._resolve_gender(g_lem)
                                for tmpl in tmpls[:3]:
                                    t_surfs: list[str] = []
                                    t_lems: list[str] = []
                                    t_sigs: list[str] = []
                                    t_lmks: list[str] = []
                                    t_links: list[tuple[int, int]] = []
                                    ok = True
                                    for t_idx, item in enumerate(tmpl.template_tokens):
                                        if item.startswith("<SLOT>|"):
                                            raw_sig = item.split("|", 1)[1]
                                            mf_t = GreekInflector.parse_signature(
                                                raw_sig
                                            )
                                            # Strict POS check (no N- on A-)
                                            pos_ok = mf_t.pos == g_pos or (
                                                mf_t.pos == "N-" and g_pos == "NPROP"
                                            )
                                            if not pos_ok:
                                                ok = False
                                                break
                                            if mf_t.pos == "N-" and head_gnd:
                                                mf_t = mf_t.model_copy(
                                                    update={"gender": head_gnd}
                                                )
                                            sig_t = mf_t.signature()
                                            surf_t = self._inflect_cached(
                                                g_lem, sig_t, mf_t
                                            )
                                            if _has_malformed_diacritics(surf_t):
                                                ok = False
                                                break
                                            t_surfs.append(surf_t)
                                            t_lems.append(g_lem)
                                            t_sigs.append(sig_t)
                                            t_lmks.append(morph_lm_key(g_lem, mf_t))
                                            t_links.append((s_rel, t_idx))
                                        elif item.startswith("<ART>|"):
                                            parts = item.split("|")
                                            a_case, a_num = parts[1], parts[2]
                                            art_s = _ARTICLE_BY_CNG.get(
                                                (a_case, a_num, head_gnd), "ὁ"
                                            )
                                            art_mf = GreekMorphFeatures(
                                                pos="RA",
                                                case=a_case,
                                                number=a_num,
                                                gender=head_gnd,
                                            )
                                            t_surfs.append(art_s)
                                            t_lems.append("ὁ")
                                            t_sigs.append(art_mf.signature())
                                            t_lmks.append(morph_lm_key("ὁ", art_mf))
                                        else:
                                            parts = item.split("|", 2)
                                            if len(parts) < 3:
                                                ok = False
                                                break
                                            lit_s, lit_l, lit_sig = (
                                                parts[0],
                                                parts[1],
                                                parts[2],
                                            )
                                            lit_mf = GreekInflector.parse_signature(
                                                lit_sig
                                            )
                                            t_surfs.append(lit_s)
                                            t_lems.append(lit_l)
                                            t_sigs.append(lit_sig)
                                            t_lmks.append(morph_lm_key(lit_l, lit_mf))
                                    if not ok or not t_surfs:
                                        continue
                                    if req_neg and not _target_has_negation(
                                        t_surfs, t_lems
                                    ):
                                        continue
                                    _add_opt(
                                        self._make_option(
                                            f_start=f_s,
                                            f_end=f_e,
                                            surfaces=tuple(t_surfs),
                                            lemmas=tuple(t_lems),
                                            morph_sigs=tuple(t_sigs),
                                            lm_keys=tuple(t_lmks),
                                            internal_links=tuple(t_links),
                                            log_p_ef=round(tmpl.log_prob + l_ef, 4),
                                            log_p_fe=round(
                                                tmpl.log_prob * 0.5 + l_fe, 4
                                            ),
                                            log_lex_ef=round(l_ef, 4),
                                            log_lex_fe=round(l_fe, 4),
                                            msd_lr=pt.global_msd_lr,
                                            msd_rl=pt.global_msd_rl,
                                            nt_bonus=1.0 if tmpl.count_nt > 0 else 0.0,
                                            loan_bonus=loan_f,
                                            is_factored=1.0,
                                        )
                                    )

                # (d) Length-1 enrichment: CCL loanwords, LexicalTranslationModel OOV,
                #     functional NULL deletions, and hard safety fallback.
                if span_len == 1:
                    tok = src_tokens[f_s]
                    left_tok = src_tokens[f_s - 1] if f_s > 0 else None

                    # Inject CCL loanword / OOV lexical candidates realized by inflector
                    need_lex = (
                        bool(span_loans)
                        or len(by_surf) < 3
                        or tok.pos in CONTENT_OR_NEG_COPTIC_POS
                    )
                    if need_lex:
                        for g_lem, g_pos, l_ef, l_fe, loan_f in lex_cands_at[f_s][:4]:
                            # Skip low-priority backoff if surface hits are rich
                            if loan_f <= 0.0 and len(by_surf) >= 5:
                                continue
                            for (
                                surf_v,
                                sig_v,
                                _mf_v,
                                lmk_v,
                            ) in self._realize_morph_variants(
                                g_lem, g_pos, tok, left_tok
                            ):
                                if _has_malformed_diacritics(surf_v):
                                    continue
                                if req_neg and not _target_has_negation(
                                    (surf_v,), (g_lem,)
                                ):
                                    continue
                                _add_opt(
                                    self._make_option(
                                        f_start=f_s,
                                        f_end=f_s,
                                        surfaces=(surf_v,),
                                        lemmas=(g_lem,),
                                        morph_sigs=(sig_v,),
                                        lm_keys=(lmk_v,),
                                        internal_links=((0, 0),),
                                        log_p_ef=round(l_ef, 4),
                                        log_p_fe=round(l_fe, 4),
                                        log_lex_ef=round(l_ef, 4),
                                        log_lex_fe=round(l_fe, 4),
                                        msd_lr=pt.global_msd_lr,
                                        msd_rl=pt.global_msd_rl,
                                        nt_bonus=0.5 if loan_f > 0.0 else 0.0,
                                        loan_bonus=loan_f,
                                        is_factored=1.0,
                                    )
                                )

                    # Functional NULL deletion (NEVER content, negation, or core CONJ)
                    can_null = tok.pos not in CONTENT_OR_NEG_COPTIC_POS and not (
                        tok.pos == "CONJ" and tok.lemma in _NO_NULL_CONJ_LEMMAS
                    )
                    if can_null or (tok.pos == "NEG" and tok.lemma == "ⲛ"):
                        null_lp = pt.null_logprob(tok.key)
                        if null_lp is not None or not by_surf:
                            nlp = null_lp if null_lp is not None else -2.5
                            if tok.pos == "CONJ":
                                nlp -= 1.2
                            _add_opt(
                                self._make_option(
                                    f_start=f_s,
                                    f_end=f_s,
                                    surfaces=(),
                                    lemmas=(),
                                    morph_sigs=(),
                                    lm_keys=(),
                                    internal_links=(),
                                    log_p_ef=nlp,
                                    log_p_fe=-1.5,
                                    log_lex_ef=nlp,
                                    log_lex_fe=-1.5,
                                    msd_lr=pt.global_msd_lr,
                                    msd_rl=pt.global_msd_rl,
                                    nt_bonus=0.0,
                                    loan_bonus=0.0,
                                    is_factored=0.0,
                                )
                            )

                    # Guaranteed polarity fallback if neg token had no option
                    if req_neg and not by_surf:
                        neg_s = "μή" if tok.lemma in {"ⲙⲡⲣ", "ⲧⲙ"} else "οὐ"
                        neg_mf = GreekMorphFeatures(pos="D-")
                        _add_opt(
                            self._make_option(
                                f_start=f_s,
                                f_end=f_s,
                                surfaces=(neg_s,),
                                lemmas=(neg_s,),
                                morph_sigs=(neg_mf.signature(),),
                                lm_keys=(morph_lm_key(neg_s, neg_mf),),
                                internal_links=((0, 0),),
                                log_p_ef=-1.0,
                                log_p_fe=-1.0,
                                log_lex_ef=-1.0,
                                log_lex_fe=-1.0,
                                msd_lr=pt.global_msd_lr,
                                msd_rl=pt.global_msd_rl,
                                nt_bonus=1.0,
                                loan_bonus=0.0,
                                is_factored=0.0,
                            )
                        )

                    # Hard OOV safety net so stack search never stalls
                    if not by_surf:
                        g_fb = greekify_coptic(tok.lemma or tok.norm) or tok.lemma
                        if tok.pos == "NPROP" and g_fb:
                            g_fb = g_fb[0].upper() + g_fb[1:]
                        fb_mf = GreekMorphFeatures(pos="N-")
                        _add_opt(
                            self._make_option(
                                f_start=f_s,
                                f_end=f_s,
                                surfaces=(g_fb,),
                                lemmas=(g_fb,),
                                morph_sigs=(fb_mf.signature(),),
                                lm_keys=(morph_lm_key(g_fb, fb_mf),),
                                internal_links=((0, 0),),
                                log_p_ef=-6.0,
                                log_p_fe=-6.0,
                                log_lex_ef=-6.0,
                                log_lex_fe=-6.0,
                                msd_lr=pt.global_msd_lr,
                                msd_rl=pt.global_msd_rl,
                                nt_bonus=0.0,
                                loan_bonus=0.0,
                                is_factored=1.0,
                            )
                        )

                if by_surf:
                    opts_sorted = sorted(
                        by_surf.values(),
                        key=lambda o: (
                            -(o.base_score + w.w_lm * o.est_lm_score),
                            o.surfaces,
                        ),
                    )
                    kept = opts_sorted[: w.max_options_per_span]
                    # Always preserve best loanword and NULL options if present
                    if () in by_surf and by_surf[()] not in kept:
                        kept.append(by_surf[()])
                    if span_loans and not any(o.loan_bonus > 0.0 for o in kept):
                        loan_opts = [o for o in opts_sorted if o.loan_bonus > 0.0]
                        if loan_opts:
                            kept.append(loan_opts[0])
                    options_by_span[(f_s, f_e)] = kept

        return options_by_span

    def _build_hypothesis_from_path(
        self,
        path_opts: Sequence[_PhraseOption],
        total_score: float,
        src_tokens: Sequence[CopticFactoredToken],
        loan_bare_set: set[str],
    ) -> PbsmtHypothesis:
        """Materialize a complete ``PbsmtHypothesis`` with full feature breakdown."""
        n = len(src_tokens)
        p_ef = p_fe = lex_ef = lex_fe = 0.0
        lm_tot = msd_tot = dist_tot = 0.0
        nt_cnt = loan_cnt = fact_cnt = 0.0
        k0, k1, s1 = "<s>", "<s>", "<s>"
        last_s = -1
        last_e = -1
        last_rl = self.phrase_table.global_msd_rl

        tokens: list[PbsmtTokenInfo] = []
        surfaces: list[str] = []

        for opt in path_opts:
            p_ef += opt.log_p_ef
            p_fe += opt.log_p_fe
            lex_ef += opt.log_lex_ef
            lex_fe += opt.log_lex_fe
            nt_cnt += opt.nt_bonus
            loan_cnt += opt.loan_bonus
            fact_cnt += opt.is_factored

            dist = abs(opt.f_start - (last_e + 1))
            dist_tot += float(dist)
            if last_e < 0:
                orient = ORIENT_MONO if opt.f_start == 0 else ORIENT_DISC
                msd_tot += opt.msd_lr[orient]
            else:
                if opt.f_start == last_e + 1:
                    orient = ORIENT_MONO
                elif opt.f_end + 1 == last_s:
                    orient = ORIENT_SWAP
                else:
                    orient = ORIENT_DISC
                msd_tot += opt.msd_lr[orient] + last_rl[orient]

            for lmk, sl in zip(opt.lm_keys, opt.surf_lowers, strict=True):
                lm_tot += self.ngram_lm.score_step(k0=k0, k1=k1, k2=lmk, s1=s1, s2=sl)
                k0, k1, s1 = k1, lmk, sl

            last_s = opt.f_start
            last_e = opt.f_end
            last_rl = opt.msd_rl

            # Per-target-word Coptic seq provenance using internal phrase links
            span_seqs = tuple(
                src_tokens[k].seq for k in range(opt.f_start, opt.f_end + 1)
            )
            by_t: dict[int, list[int]] = {}
            for si, ti in opt.internal_links:
                if 0 <= opt.f_start + si < n:
                    by_t.setdefault(ti, []).append(src_tokens[opt.f_start + si].seq)

            for t_idx, (surf, lem, sig) in enumerate(
                zip(opt.surfaces, opt.lemmas, opt.morph_sigs, strict=True)
            ):
                t_seqs = tuple(sorted(set(by_t.get(t_idx) or span_seqs)))
                mf = GreekInflector.parse_signature(sig)
                prov = (
                    "L"
                    if _strip_bare(lem) in loan_bare_set or opt.loan_bonus > 0.0
                    else "N"
                    if opt.nt_bonus > 0.0
                    else "P"
                )
                tokens.append(
                    PbsmtTokenInfo(
                        surface=surf,
                        lemma=lem,
                        morph=mf,
                        coptic_seqs=t_seqs,
                        provenance=prov,
                    )
                )
                surfaces.append(surf)

        if path_opts:
            lm_tot += 0.25 * self.ngram_lm.score_step(
                k0=k0, k1=k1, k2="</s>", s1=s1, s2="</s>"
            )
            msd_tot += last_rl[ORIENT_MONO if last_e == n - 1 else ORIENT_DISC]

        text = normalize_greek_target(realize_greek_tokens(surfaces))
        features: dict[str, float] = {
            "pbsmt_score": round(total_score, 4),
            "log_p_ef": round(p_ef, 4),
            "log_p_fe": round(p_fe, 4),
            "log_lex_ef": round(lex_ef, 4),
            "log_lex_fe": round(lex_fe, 4),
            "ngram_lm": round(lm_tot, 4),
            "msd": round(msd_tot, 4),
            "distortion": round(dist_tot, 4),
            "word_count": float(len(surfaces)),
            "phrase_count": float(len(path_opts)),
            "nt_phrases": round(nt_cnt, 2),
            "loan_phrases": round(loan_cnt, 2),
            "factored_phrases": round(fact_cnt, 2),
        }
        return PbsmtHypothesis(
            text=text,
            tokens=tuple(tokens),
            pbsmt_score=round(total_score, 4),
            features=features,
        )

    def decode_chunk_nbest(
        self,
        morphemes: Sequence[CopticMorpheme],
        *,
        nbest_size: int | None = None,
    ) -> list[PbsmtHypothesis]:
        """Run coverage-vector stack decoding and extract top-K distinct N-best."""
        src_tokens = coptic_source_tokens(morphemes)
        if not src_tokens:
            return []

        n = len(src_tokens)
        w = self.weights
        k_want = nbest_size or w.nbest_size
        options_by_span = self._collect_span_options(src_tokens, morphemes)
        future_cost = _compute_future_cost(n, options_by_span, w.w_lm)

        # Precompute bitmasks for contiguous spans [f_s, f_e]
        span_masks: dict[tuple[int, int], int] = {}
        for f_s in range(n):
            mask = 0
            for f_e in range(f_s, min(n, f_s + w.max_phrase_len)):
                mask |= 1 << f_e
                span_masks[(f_s, f_e)] = mask

        root_hyp = _StackHyp(
            g_score=0.0,
            f_score=future_cost[0][n],
            cov_mask=0,
            first_uncov=0,
            max_cov=-1,
            last_src_start=-1,
            last_src_end=-1,
            last_msd_rl=self.phrase_table.global_msd_rl,
            k0="<s>",
            k1="<s>",
            s1="<s>",
            parent=None,
            option=None,
            step_score=0.0,
        )

        # stacks[c]: dict keyed by exact recombination signature
        stacks: list[dict[tuple[int, int, int, str, str, str], _StackHyp]] = [
            {} for _ in range(n + 1)
        ]
        stacks[0][(0, -1, -1, "<s>", "<s>", "<s>")] = root_hyp

        lm_step = self.ngram_lm.score_step
        w_lm = w.w_lm
        w_msd = w.w_msd
        w_dist = w.w_dist
        d_lim = w.distortion_limit
        max_plen = w.max_phrase_len
        beam_sz = w.beam_size

        for c in range(n):
            cur_stack = stacks[c]
            if not cur_stack:
                continue
            hyps = sorted(cur_stack.values(), key=lambda h: -h.f_score)[:beam_sz]

            for h in hyps:
                fu = h.first_uncov
                cov = h.cov_mask
                prev_s = h.last_src_start
                prev_e = h.last_src_end
                prev_rl = h.last_msd_rl
                end_window = min(n - 1, fu + d_lim)

                for f_s in range(fu, end_window + 1):
                    if (cov >> f_s) & 1:
                        continue
                    dist = abs(f_s - (prev_e + 1))
                    if dist > d_lim:
                        continue

                    max_f_e = min(n - 1, f_s + max_plen - 1)
                    for f_e in range(f_s, max_f_e + 1):
                        if (cov >> f_e) & 1:
                            break
                        span_opts = options_by_span.get((f_s, f_e))
                        if not span_opts:
                            continue

                        new_cov = cov | span_masks[(f_s, f_e)]
                        new_c = c + (f_e - f_s + 1)
                        new_fu = fu
                        while new_fu < n and ((new_cov >> new_fu) & 1):
                            new_fu += 1
                        new_max_cov = f_e if f_e > h.max_cov else h.max_cov
                        h_fut = _future_estimate(
                            new_cov, new_fu, new_max_cov, n, future_cost
                        )

                        if prev_e < 0:
                            orient = ORIENT_MONO if f_s == 0 else ORIENT_DISC
                            prev_rl_sc = 0.0
                        else:
                            if f_s == prev_e + 1:
                                orient = ORIENT_MONO
                            elif f_e + 1 == prev_s:
                                orient = ORIENT_SWAP
                            else:
                                orient = ORIENT_DISC
                            prev_rl_sc = prev_rl[orient]

                        dist_pen = w_dist * dist
                        is_complete = new_c == n
                        tgt_stack = stacks[new_c]

                        for opt in span_opts:
                            nk0, nk1, ns1 = h.k0, h.k1, h.s1
                            lm_d = 0.0
                            for lmk, sl in zip(
                                opt.lm_keys, opt.surf_lowers, strict=True
                            ):
                                lm_d += lm_step(k0=nk0, k1=nk1, k2=lmk, s1=ns1, s2=sl)
                                nk0, nk1, ns1 = nk1, lmk, sl

                            msd_d = opt.msd_lr[orient] + prev_rl_sc
                            if is_complete:
                                lm_d += 0.25 * lm_step(
                                    k0=nk0, k1=nk1, k2="</s>", s1=ns1, s2="</s>"
                                )
                                msd_d += opt.msd_rl[
                                    ORIENT_MONO if f_e == n - 1 else ORIENT_DISC
                                ]

                            edge_delta = (
                                opt.base_score + w_lm * lm_d + w_msd * msd_d - dist_pen
                            )
                            new_g = h.g_score + edge_delta
                            new_f = new_g + h_fut
                            r_key = (new_cov, f_s, f_e, nk0, nk1, ns1)
                            existing = tgt_stack.get(r_key)
                            if existing is None:
                                tgt_stack[r_key] = _StackHyp(
                                    g_score=new_g,
                                    f_score=new_f,
                                    cov_mask=new_cov,
                                    first_uncov=new_fu,
                                    max_cov=new_max_cov,
                                    last_src_start=f_s,
                                    last_src_end=f_e,
                                    last_msd_rl=opt.msd_rl,
                                    k0=nk0,
                                    k1=nk1,
                                    s1=ns1,
                                    parent=h,
                                    option=opt,
                                    step_score=edge_delta,
                                )
                            elif new_g > existing.g_score:
                                if (
                                    existing.parent is not None
                                    and existing.option is not None
                                ):
                                    existing.alt_edges.append(
                                        (
                                            existing.parent,
                                            existing.option,
                                            existing.step_score,
                                        )
                                    )
                                    if len(existing.alt_edges) > 6:
                                        existing.alt_edges.sort(
                                            key=lambda e: -(e[0].g_score + e[2])
                                        )
                                        del existing.alt_edges[6:]
                                existing.g_score = new_g
                                existing.f_score = new_f
                                existing.parent = h
                                existing.option = opt
                                existing.step_score = edge_delta
                                existing.last_msd_rl = opt.msd_rl
                            else:
                                existing.alt_edges.append((h, opt, edge_delta))
                                if len(existing.alt_edges) > 6:
                                    existing.alt_edges.sort(
                                        key=lambda e: -(e[0].g_score + e[2])
                                    )
                                    del existing.alt_edges[6:]

        final_hyps = list(stacks[n].values())
        if not final_hyps:
            return []

        # Exact backward A* k-best extraction over the recombination DAG.
        # Entry: (-exact_upper_bound, tie_idx, cur_node, rev_opts, suf_score)
        heap: list[tuple[float, int, _StackHyp, tuple[_PhraseOption, ...], float]] = []
        counter = 0
        for fh in sorted(final_hyps, key=lambda h: -h.g_score)[: max(beam_sz * 2, 40)]:
            heapq.heappush(heap, (-fh.g_score, counter, fh, (), 0.0))
            counter += 1

        loan_bare_set: set[str] = set()
        if self.ccl_lexicon is not None:
            for tok in src_tokens:
                gh = resolve_morpheme_loan_hint(
                    morphemes[tok.orig_idx], self.ccl_lexicon, legacy=False
                )
                if gh:
                    loan_bare_set.add(_strip_bare(gh))

        nbest: list[PbsmtHypothesis] = []
        seen_texts: set[str] = set()
        pops = 0
        max_pops = max(1500, k_want * 80)

        while heap and len(nbest) < k_want and pops < max_pops:
            neg_est, _cnt, node, rev_opts, suf_sc = heapq.heappop(heap)
            pops += 1
            if node.parent is None:
                path = tuple(reversed(rev_opts))
                hyp = self._build_hypothesis_from_path(
                    path, -neg_est, src_tokens, loan_bare_set
                )
                if hyp.text and hyp.text not in seen_texts:
                    seen_texts.add(hyp.text)
                    nbest.append(hyp)
                continue

            # Expand primary incoming edge + recombined alternatives
            if node.option is not None:
                p_node = node.parent
                new_suf = suf_sc + node.step_score
                heapq.heappush(
                    heap,
                    (
                        -(p_node.g_score + new_suf),
                        counter,
                        p_node,
                        (*rev_opts, node.option),
                        new_suf,
                    ),
                )
                counter += 1
            for alt_p, alt_opt, alt_delta in node.alt_edges:
                new_suf = suf_sc + alt_delta
                heapq.heappush(
                    heap,
                    (
                        -(alt_p.g_score + new_suf),
                        counter,
                        alt_p,
                        (*rev_opts, alt_opt),
                        new_suf,
                    ),
                )
                counter += 1

        return nbest

    def _decode_chunk(
        self,
        morphemes: Sequence[CopticMorpheme],
        *,
        unit_id: str,
        chunk_idx: int,
        trace_out: list[ChunkTrace] | None = None,
    ) -> tuple[list[GeneratedToken], list[str]]:
        """Decode one Coptic chunk (with optional CPU neural rescoring & tracing)."""
        nbest = self.decode_chunk_nbest(morphemes)
        if not nbest:
            fallback_seqs = [m.seq for m in morphemes[:1]] or [0]
            return (
                [
                    GeneratedToken(
                        seq=0,
                        surface="λόγος",
                        lemma="λόγος",
                        morph=GreekMorphFeatures(pos="N-"),
                        coptic_seqs=fallback_seqs,
                        provenance="N",
                        confidence=0.1,
                    )
                ],
                ["λόγος"],
            )

        raw_winner_txt = nbest[0].text
        stage_winners: dict[str, str] = {"pbsmt_raw": raw_winner_txt}
        selected_stage = "pbsmt_raw"
        ranked_hyps: list[PbsmtHypothesis] = list(nbest)
        trace_cands: list[ScoredCandidate] = []

        if self.use_rescorer and self.rescorer is not None:
            rescored = self.rescorer.score_candidates(morphemes, nbest)
            ranked_hyps = [row[0] for row in rescored]
            stage_winners["pbsmt_rescored"] = ranked_hyps[0].text
            selected_stage = "pbsmt_rescored"
            if trace_out is not None:
                for hyp, tok_ids, feats, tot_sc in rescored:
                    trace_cands.append(
                        ScoredCandidate(
                            text=hyp.text,
                            token_ids=tok_ids,
                            source_generator="pbsmt",
                            stage="pbsmt_rescored",
                            features=feats,
                            total_score=tot_sc,
                        )
                    )
        elif trace_out is not None:
            for hyp in nbest:
                tok_ids = (
                    self.rescorer.tokenizer.encode(hyp.text)
                    if self.rescorer is not None and hyp.text
                    else None
                )
                trace_cands.append(
                    ScoredCandidate(
                        text=hyp.text,
                        token_ids=tok_ids,
                        source_generator="pbsmt",
                        stage="pbsmt_raw",
                        features=hyp.features,
                        total_score=hyp.pbsmt_score,
                    )
                )

        if trace_out is not None:
            hard_loans: list[str] = []
            if self.ccl_lexicon is not None:
                for m in morphemes:
                    gh = resolve_morpheme_loan_hint(m, self.ccl_lexicon, legacy=False)
                    if gh:
                        hard_loans.append(gh)
            trace_out.append(
                ChunkTrace(
                    unit_id=unit_id,
                    chunk_idx=chunk_idx,
                    coptic_seqs=[m.seq for m in morphemes],
                    coptic_text=" ".join(m.norm for m in morphemes if m.norm),
                    selected_text=ranked_hyps[0].text,
                    selected_stage=selected_stage,
                    stage_winners=stage_winners,
                    hard_loan_labels=hard_loans,
                    candidates=trace_cands,
                )
            )

        best = ranked_hyps[0]
        alt_hyps = ranked_hyps[1:6]
        n_toks = max(len(best.tokens), 1)

        out_tokens: list[GeneratedToken] = []
        for idx, tok in enumerate(best.tokens):
            rel_pos = idx / n_toks
            alts: list[TokenAlternative] = []
            seen_alt = {_strip_bare(tok.lemma)}
            for ah in alt_hyps:
                an = max(len(ah.tokens), 1)
                for a_i, a_tok in enumerate(ah.tokens):
                    if abs((a_i / an) - rel_pos) <= 0.25:
                        bl = _strip_bare(a_tok.lemma)
                        if bl not in seen_alt and a_tok.morph.pos in _CONTENT_GREEK_POS:
                            seen_alt.add(bl)
                            alts.append(
                                TokenAlternative(
                                    surface=a_tok.surface,
                                    lemma=a_tok.lemma,
                                    morph_sig=a_tok.morph.signature(),
                                    score=ah.pbsmt_score,
                                    provenance=a_tok.provenance,
                                )
                            )
                            if len(alts) >= 3:
                                break
                if len(alts) >= 3:
                    break

            # Refresh lemma/morph with analyzer if unknown
            lem = tok.lemma
            mf = tok.morph
            if mf.pos == "UNK" and self.analyzer_inflector is not None:
                parses = self.analyzer_inflector.analyze_surface(tok.surface)
                if parses and parses[0][1].pos != "UNK":
                    lem, mf = parses[0][0], parses[0][1]

            out_tokens.append(
                GeneratedToken(
                    seq=idx,
                    surface=tok.surface,
                    lemma=lem,
                    morph=mf,
                    coptic_seqs=list(tok.coptic_seqs),
                    provenance=tok.provenance,
                    confidence=round(
                        1.0
                        / (
                            1.0
                            + math.exp(
                                -max(
                                    -10.0,
                                    min(
                                        10.0,
                                        best.pbsmt_score / max(len(morphemes), 1),
                                    ),
                                )
                            )
                        ),
                        4,
                    ),
                    alternatives=alts,
                )
            )

        alt_strings = [h.text for h in ranked_hyps[:3] if h.text]
        return out_tokens, alt_strings

    def decode_unit(
        self,
        unit: CopticUnit,
        *,
        trace_out: list[ChunkTrace] | None = None,
    ) -> GeneratedUnit:
        """Decode a full ``CopticUnit`` using v5-compatible chunking."""
        chunks = split_coptic_unit_for_neural(
            unit,
            max_morphemes=self.max_morphemes,
            min_tail_morphemes=self.min_tail_morphemes,
            legacy_clause_split=False,
        )
        all_tokens: list[GeneratedToken] = []
        all_alts: list[str] = []
        for ch_idx, ch_ms in enumerate(chunks):
            ch_toks, ch_alts = self._decode_chunk(
                ch_ms,
                unit_id=unit.unit_id,
                chunk_idx=ch_idx,
                trace_out=trace_out,
            )
            for tok in ch_toks:
                all_tokens.append(tok.model_copy(update={"seq": len(all_tokens)}))
            if ch_alts:
                all_alts.append(ch_alts[0])

        if not all_tokens:
            all_tokens = [
                GeneratedToken(
                    seq=0,
                    surface="καί",
                    lemma="καί",
                    morph=GreekMorphFeatures(pos="C-"),
                    coptic_seqs=[0] if unit.morphemes else [],
                    provenance="N",
                    confidence=0.1,
                )
            ]

        greek_text = normalize_greek_target(
            realize_greek_tokens([t.surface for t in all_tokens])
        )
        return GeneratedUnit(
            unit_id=unit.unit_id,
            coptic_source_id=unit.source_id,
            coptic_text=unit.normalized_text,
            greek_text=greek_text,
            tokens=all_tokens,
            clause_alternatives=all_alts[:3],
        )


def write_chunk_traces_jsonl(traces: Sequence[ChunkTrace], path: Path) -> Path:
    """Write ``ChunkTrace`` records in canonical JSONL format for Wave 2 pooling."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for tr in traces:
            fh.write(tr.model_dump_json() + "\n")
    return path
