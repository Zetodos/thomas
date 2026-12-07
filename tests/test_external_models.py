# SPDX-License-Identifier: Apache-2.0
"""Tests for external offline classical model provenance policy & fluency scorers."""

from __future__ import annotations

import builtins
import importlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import Tensor

from zetodos_thomas.experiments.external_models.audit import (
    PROVENANCE_REGISTRY,
    AuditVerdict,
    ExposureStatus,
    ModelTask,
    ProvenancePolicyError,
    assert_model_permitted,
    export_provenance_audit,
    inspect_local_hf_environment,
    resolve_model_record,
)
from zetodos_thomas.experiments.external_models.greek_fluency import (
    GreekFluencyScorer,
    HFSeq2SeqPseudoPPLScorer,
    LocalKoineLMScorer,
    benchmark_chunk_traces_jsonl,
    score_chunk_traces,
)
from zetodos_thomas.neural.s4_selector import _is_lfs_pointer
from zetodos_thomas.schemas.candidate_trace import ChunkTrace, ScoredCandidate

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_V5_DIR = REPO_ROOT / "data" / "mappings" / "model-v5"
HOLDOUT_TRACES_PATH = (
    REPO_ROOT / "data" / "experiments" / "pbsmt" / "candidates_nt_holdout.jsonl"
)


class _MockT5Tokenizer:
    """Minimal deterministic T5-style tokenizer for unit tests (no HF dependency)."""

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {
            "<pad>": 0,
            "</s>": 1,
            "<unk>": 2,
            "<extra_id_0>": 3,
            "<extra_id_1>": 4,
            "μακάριοι": 5,
            "οἱ": 6,
            "πτωχοί": 7,
            "τῷ": 8,
            "πνεύματι": 9,
            "κακός": 10,
            "θόρυβος": 11,
        }
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.unk_token_id = 2

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.vocab.get(token, self.unk_token_id)

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        ids = [self.vocab.get(tok, self.unk_token_id) for tok in text.split()]
        if add_special_tokens:
            ids.append(self.eos_token_id)
        return ids


class _MockT5Seq2SeqModel:
    """Deterministic T5 mock recording encoder/label tensors and returning logits."""

    def __init__(self, vocab_size: int = 16, preferred_tokens: set[int] | None = None):
        self.vocab_size = vocab_size
        self.preferred_tokens = preferred_tokens or {5, 6, 7, 8, 9}
        self.calls: list[dict[str, Tensor]] = []
        self.config = SimpleNamespace(pad_token_id=0, eos_token_id=1)

    def to(self, _device: Any) -> _MockT5Seq2SeqModel:
        return self

    def eval(self) -> _MockT5Seq2SeqModel:
        return self

    def __call__(
        self,
        *,
        input_ids: Tensor,
        attention_mask: Tensor,
        labels: Tensor,
    ) -> SimpleNamespace:
        self.calls.append(
            {
                "input_ids": input_ids.clone(),
                "attention_mask": attention_mask.clone(),
                "labels": labels.clone(),
            }
        )
        bsz, dec_len = labels.shape
        logits = torch.zeros((bsz, dec_len, self.vocab_size), dtype=torch.float32)
        for row in range(bsz):
            for pos in range(dec_len):
                tok = int(labels[row, pos].item())
                if tok < 0:
                    continue
                # Assign sharply higher logit to preferred fluent Koine tokens
                # and intentionally weird logits at sentinel/eos positions to
                # prove boilerplate positions are excluded from PLL scoring.
                if tok in {3, 4, 1}:
                    logits[row, pos, tok] = -10.0
                elif tok in self.preferred_tokens:
                    logits[row, pos, tok] = 4.0
                else:
                    logits[row, pos, tok] = -2.0
        return SimpleNamespace(logits=logits)


def test_registry_contains_all_required_audited_models() -> None:
    expected = {
        "local/model-v5-koine-lm",
        "bowphs/GreTa",
        "bowphs/PhilTa",
        "pranaydeeps/Ancient-Greek-BERT",
        "bowphs/SPhilBerta",
        "cis-lmu/glot500-base",
        "UBC-NLP/CopticMT",
        "bowphs/PhilBerta",
        "bowphs/GreBerta",
        "google/byt5-base",
        "google/mt5-base",
        "princeton-logion/logion-bert-base",
        "chcaa/grc_odycy_joint_trf",
        "greCy",
        "CopticScriptorium/coptic-nlp",
    }
    assert expected.issubset(PROVENANCE_REGISTRY.keys())
    for rec in PROVENANCE_REGISTRY.values():
        assert rec.paper_citation.strip()
        assert rec.pretraining_corpora
        assert rec.leakage.notes.strip()


@pytest.mark.parametrize(
    "bad_model",
    (
        "UBC-NLP/CopticMT",
        "UBC-NLP/copticmt",
        "pranaydeeps/Ancient-Greek-BERT",
        "cis-lmu/glot500-base",
        "google/byt5-base",
        "google/mt5-base",
        "princeton-logion/logion-bert-base",
        "chcaa/grc_odycy_joint_trf",
        "greCy",
        "CopticScriptorium/coptic-nlp",
        "meta-llama/Llama-3-8B",
    ),
)
@pytest.mark.parametrize(
    "task",
    (
        ModelTask.BLIND_NT_FLUENCY,
        ModelTask.THOMAS_FLUENCY,
        ModelTask.SEQ2SEQ_BACKBONE,
        ModelTask.SEMANTIC_RETRIEVAL,
    ),
)
def test_policy_gate_unconditionally_refuses_contaminated_or_unaudited_models(
    bad_model: str, task: ModelTask
) -> None:
    with pytest.raises(ProvenancePolicyError):
        assert_model_permitted(bad_model, task=task, allow_conditional=True)


def test_copticmt_and_ancient_greek_bert_specific_leakage_flags() -> None:
    copticmt = resolve_model_record("UBC-NLP/CopticMT")
    assert copticmt.leakage.wells_sahidica is ExposureStatus.EXPOSED
    assert copticmt.leakage.dilley_thomas is ExposureStatus.EXPOSED
    assert copticmt.leakage.ud_coptic is ExposureStatus.EXPOSED
    assert copticmt.fluency_verdict is AuditVerdict.DISQUALIFY
    assert copticmt.backbone_verdict is AuditVerdict.DISQUALIFY

    agb = resolve_model_record("pranaydeeps/Ancient-Greek-BERT")
    assert agb.license_permissive is False
    assert "GPL-3.0" in agb.license_spdx
    assert agb.leakage.proiel_nc is ExposureStatus.EXPOSED
    assert agb.leakage.nt_holdout is ExposureStatus.EXPOSED
    assert agb.preserves_polytonic_greek is False


def test_nt_blind_vs_thomas_blind_policy_separation() -> None:
    # Local zero-leakage Koine LM passes both blind NT and Thomas fluency
    local_rec = assert_model_permitted(
        "local/model-v5-koine-lm",
        task=ModelTask.BLIND_NT_FLUENCY,
        require_nt_blind=True,
    )
    assert local_rec.nt_exposed is False
    assert local_rec.thomas_blind is True

    # PhilTa is Thomas-blind PASS, but strictly REFUSED for blind NT holdout
    philta = assert_model_permitted("bowphs/PhilTa", task=ModelTask.THOMAS_FLUENCY)
    assert philta.nt_exposed is True
    assert philta.thomas_blind is True
    assert philta.license_spdx == "Apache-2.0"

    with pytest.raises(ProvenancePolicyError, match="NT-exposed"):
        assert_model_permitted("bowphs/PhilTa", task=ModelTask.BLIND_NT_FLUENCY)
    with pytest.raises(ProvenancePolicyError, match="NT-exposed"):
        assert_model_permitted(
            "bowphs/PhilTa",
            task=ModelTask.THOMAS_FLUENCY,
            require_nt_blind=True,
        )

    # PhilTa for Phase 8 seq2seq backbone requires explicit conditional opt-in
    with pytest.raises(ProvenancePolicyError, match="CONDITIONAL_PASS"):
        assert_model_permitted("bowphs/PhilTa", task=ModelTask.SEQ2SEQ_BACKBONE)
    philta_bb = assert_model_permitted(
        "bowphs/PhilTa",
        task=ModelTask.SEQ2SEQ_BACKBONE,
        allow_conditional=True,
    )
    assert philta_bb.backbone_verdict is AuditVerdict.CONDITIONAL_PASS

    # GreTa has IA-OCR P.Oxy. caveat -> requires allow_conditional=True for Thomas
    with pytest.raises(ProvenancePolicyError, match="CONDITIONAL_PASS"):
        assert_model_permitted("bowphs/GreTa", task=ModelTask.THOMAS_FLUENCY)
    greta = assert_model_permitted(
        "bowphs/GreTa",
        task=ModelTask.THOMAS_FLUENCY,
        allow_conditional=True,
    )
    assert greta.leakage.poxy_fragments is ExposureStatus.UNVERIFIED_RISK
    with pytest.raises(ProvenancePolicyError, match="NT-exposed"):
        assert_model_permitted(
            "bowphs/GreTa",
            task=ModelTask.BLIND_NT_FLUENCY,
            allow_conditional=True,
        )

    # SPhilBerta is refused for fluency/backbone, permitted only for retrieval
    with pytest.raises(ProvenancePolicyError):
        assert_model_permitted(
            "SPhilBERTa", task=ModelTask.THOMAS_FLUENCY, allow_conditional=True
        )
    sphil = assert_model_permitted(
        "SPhilBERTa",
        task=ModelTask.SEMANTIC_RETRIEVAL,
        allow_conditional=True,
    )
    assert sphil.model_id == "bowphs/SPhilBerta"


def test_hf_seq2seq_scorer_mock_t5_span_corruption_and_chunk_trace() -> None:
    tok = _MockT5Tokenizer()
    mock_model = _MockT5Seq2SeqModel(vocab_size=16, preferred_tokens={5, 6, 7, 8, 9})
    scorer = HFSeq2SeqPseudoPPLScorer(
        model_id="bowphs/PhilTa",
        tokenizer=tok,
        model=mock_model,
        task=ModelTask.THOMAS_FLUENCY,
        span_size=1,
        batch_size=4,
    )
    assert isinstance(scorer, GreekFluencyScorer)
    assert scorer.model_id == "bowphs/PhilTa"

    good_text = "μακάριοι οἱ πτωχοί"
    bad_text = "κακός θόρυβος"
    good_sc, bad_sc, empty_sc = scorer.score_batch([good_text, bad_text, "   "])

    # Exact token counts and analytic log-probs (excluding sentinel & eos positions)
    assert good_sc.num_scored_tokens == 3
    assert bad_sc.num_scored_tokens == 2
    assert empty_sc.num_scored_tokens == 0

    expected_good_tok_lp = math.log(math.exp(4.0) / (math.exp(4.0) + 15.0))
    expected_bad_tok_lp = math.log(math.exp(-2.0) / (math.exp(-2.0) + 15.0))
    assert good_sc.mean_log_prob == pytest.approx(expected_good_tok_lp, rel=1e-5)
    assert bad_sc.mean_log_prob == pytest.approx(expected_bad_tok_lp, rel=1e-5)
    assert good_sc.mean_log_prob > bad_sc.mean_log_prob
    assert good_sc.pseudo_ppl < bad_sc.pseudo_ppl

    # Verify encoder input and label sentinel framing on first span of good_text
    first_call = mock_model.calls[0]
    assert first_call["input_ids"][0].tolist()[:4] == [3, 6, 7, 1]
    assert first_call["labels"][0].tolist()[:4] == [3, 5, 4, 1]

    # Test span_size=2 non-overlapping span partitioning
    scorer_s2 = HFSeq2SeqPseudoPPLScorer(
        model_id="bowphs/PhilTa",
        tokenizer=tok,
        model=_MockT5Seq2SeqModel(),
        task=ModelTask.THOMAS_FLUENCY,
        span_size=2,
        batch_size=4,
    )
    sc_s2 = scorer_s2.score_text("μακάριοι οἱ πτωχοί τῷ πνεύματι")
    assert sc_s2.num_scored_tokens == 5
    assert sc_s2.mean_log_prob == pytest.approx(expected_good_tok_lp, rel=1e-5)

    # Test ChunkTrace scoring integration
    trace = ChunkTrace(
        unit_id="thomas.1",
        chunk_idx=0,
        coptic_text="ⲡⲉϫⲉ ⲓⲥ",
        selected_text=bad_text,
        candidates=[
            ScoredCandidate(text=bad_text, source_generator="pbsmt"),
            ScoredCandidate(text=good_text, source_generator="pbsmt"),
        ],
    )
    annotated, summaries = score_chunk_traces([trace], scorer)
    assert len(annotated) == 1
    assert len(summaries) == 1
    assert summaries[0].top_fluency_text == good_text
    assert summaries[0].selected_rank_by_fluency == 2
    assert "fluency_mean_lp:bowphs/PhilTa" in annotated[0].candidates[1].features
    assert (
        annotated[0].candidates[1].features["fluency_mean_lp:bowphs/PhilTa"]
        > annotated[0].candidates[0].features["fluency_mean_lp:bowphs/PhilTa"]
    )


def test_hf_seq2seq_offline_loader_gates_and_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Provenance policy runs BEFORE checking transformers install
    with pytest.raises(ProvenancePolicyError):
        HFSeq2SeqPseudoPPLScorer.from_pretrained_offline(
            "UBC-NLP/CopticMT",
            task=ModelTask.THOMAS_FLUENCY,
        )
    with pytest.raises(ProvenancePolicyError, match="NT-exposed"):
        HFSeq2SeqPseudoPPLScorer.from_pretrained_offline(
            "bowphs/PhilTa",
            task=ModelTask.BLIND_NT_FLUENCY,
        )
    with pytest.raises(ValueError, match="strictly offline"):
        HFSeq2SeqPseudoPPLScorer.from_pretrained_offline(
            "bowphs/PhilTa",
            task=ModelTask.THOMAS_FLUENCY,
            local_files_only=False,
        )

    # Simulate missing optional transformers dependency
    real_import_module = importlib.import_module

    def _no_transformers(name: str, package: str | None = None) -> Any:
        if name == "transformers":
            raise ImportError("No module named 'transformers'")
        return real_import_module(name, package)

    monkeypatch.setattr(importlib, "import_module", _no_transformers)
    with pytest.raises(ImportError, match="transformers"):
        HFSeq2SeqPseudoPPLScorer.from_pretrained_offline(
            "bowphs/PhilTa",
            task=ModelTask.THOMAS_FLUENCY,
        )

    # Simulate transformers present but offline cache missing
    class _MissingAuto:
        @staticmethod
        def from_pretrained(*_args: Any, **_kwargs: Any) -> Any:
            raise OSError("Local entry not found")

    fake_tf = SimpleNamespace(
        AutoTokenizer=_MissingAuto,
        AutoModelForSeq2SeqLM=_MissingAuto,
    )

    def _fake_transformers(name: str, package: str | None = None) -> Any:
        if name == "transformers":
            return fake_tf
        return real_import_module(name, package)

    monkeypatch.setattr(importlib, "import_module", _fake_transformers)
    with pytest.raises(FileNotFoundError, match="bowphs/PhilTa"):
        HFSeq2SeqPseudoPPLScorer.from_pretrained_offline(
            "bowphs/PhilTa",
            task=ModelTask.THOMAS_FLUENCY,
        )
    monkeypatch.undo()
    assert builtins is not None


def test_local_koine_lm_scorer_synthetic_and_real_holdout_traces(
    tmp_path: Path,
) -> None:
    lm_path = MODEL_V5_DIR / "koine-lm.safetensors"
    tok_path = MODEL_V5_DIR / "tokenizer.model"
    if (
        not lm_path.is_file()
        or not tok_path.is_file()
        or _is_lfs_pointer(lm_path)
        or _is_lfs_pointer(tok_path)
    ):
        pytest.skip("model-v5 koine-lm.safetensors not materialized locally")

    scorer = LocalKoineLMScorer.from_model_dir(MODEL_V5_DIR, device="cpu")
    assert isinstance(scorer, GreekFluencyScorer)
    assert scorer.model_id == "local/model-v5-koine-lm"
    assert scorer.audit_record.nt_exposed is False

    # Syntactic Koine Greek phrase should score better than scrambled noise
    fluent = scorer.score_text("μακάριοι οἱ πτωχοὶ τῷ πνεύματι")
    garbled = scorer.score_text("τῷ τῷ πνεύματι οἱ οἱ τῶν")
    empty = scorer.score_text("")
    assert fluent.num_scored_tokens > 0
    assert math.isfinite(fluent.mean_log_prob)
    assert fluent.pseudo_ppl > 1.0
    assert fluent.mean_log_prob > garbled.mean_log_prob
    assert empty.num_scored_tokens == 0

    # End-to-end benchmark on PBSMT NT holdout ChunkTrace JSONL (CPU-only)
    if HOLDOUT_TRACES_PATH.is_file():
        out_jsonl = tmp_path / "rescored_holdout.jsonl"
        summary = benchmark_chunk_traces_jsonl(
            HOLDOUT_TRACES_PATH,
            scorer,
            out_path=out_jsonl,
        )
        assert summary["num_traces"] == 41
        assert summary["num_candidates"] > 0
        assert summary["nt_exposed"] is False
        assert math.isfinite(summary["mean_selected_ppl"])
        assert out_jsonl.is_file()


def test_export_provenance_audit_outputs_valid_json_and_md(tmp_path: Path) -> None:
    env = inspect_local_hf_environment()
    assert "packages" in env
    assert "transformers_installed" in env

    json_path, md_path = export_provenance_audit(tmp_path)
    assert json_path.is_file()
    assert md_path.is_file()

    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["schema_version"] == "1"
    assert "bowphs/PhilTa" in data["models"]
    assert "UBC-NLP/CopticMT" in data["models"]
    assert data["models"]["UBC-NLP/CopticMT"]["fluency_verdict"] == "DISQUALIFY"

    md_text = md_path.read_text(encoding="utf-8")
    assert "bowphs/PhilTa" in md_text
    assert "UBC-NLP/CopticMT" in md_text
    assert "pranaydeeps/Ancient-Greek-BERT" in md_text
