# SPDX-License-Identifier: Apache-2.0
"""Fast unit tests for pure-PyTorch T5-Koine (PhilTa/GreTa) engine & leakage guards."""

from __future__ import annotations

from pathlib import Path

import torch

from zetodos_thomas.neural.t5_koine.corpus_builder import (
    _is_open_license,
    load_open_scriptorium_literary_pairs,
    restore_greek_casing_and_acute,
)
from zetodos_thomas.neural.t5_koine.decoder import (
    interleave_model_candidates,
    split_glued_greek_words,
)
from zetodos_thomas.neural.t5_koine.model import PhilTaConfig, PhilTaT5Model
from zetodos_thomas.neural.t5_koine.tokenizer import (
    PhilTaTokenizer,
    normalize_philta_text,
)


def test_t5_koine_tiny_model_rebalance_and_kv_cache_exact() -> None:
    """Output-head rebalancing and KV-cached decoding match full forward."""
    torch.manual_seed(0)
    cfg = PhilTaConfig(
        vocab_size=64,
        d_model=32,
        d_kv=8,
        d_ff=64,
        num_layers=2,
        num_decoder_layers=2,
        num_heads=4,
        dropout_rate=0.0,
    )
    model = PhilTaT5Model(cfg).eval()
    # Simulate Flax Adafactor 60,000x final_ln / lm_head ratio
    with torch.no_grad():
        model.decoder.final_layer_norm.weight.mul_(0.0037)
        model.lm_head.weight.mul_(220.0)

    inp = torch.tensor([[3, 12, 7, 1]], dtype=torch.long)
    dec = torch.tensor([[0, 5, 9, 14]], dtype=torch.long)
    with torch.no_grad():
        logits_before, _ = model(input_ids=inp, decoder_input_ids=dec)
        scale = model.rebalance_output_head()
        assert scale > 100.0
        logits_after, _ = model(input_ids=inp, decoder_input_ids=dec)
    assert float((logits_before - logits_after).abs().max()) < 1e-4

    # Verify incremental KV-cache step matches full decoder forward
    with torch.no_grad():
        enc = model.encode(inp)
        past = None
        step_logits = []
        for t in range(dec.shape[1]):
            l_t, past = model(
                input_ids=inp,
                decoder_input_ids=dec[:, t : t + 1],
                encoder_outputs=enc,
                past_key_values=past,
                use_cache=True,
            )
            step_logits.append(l_t)
        cat_logits = torch.cat(step_logits, dim=1)
    assert float((logits_after - cat_logits).abs().max()) < 1e-4


def test_t5_koine_resize_preserves_lm_head_scale_and_semantic_inits() -> None:
    """Resizing preserves existing weights and scales warm-started lm_head rows."""
    torch.manual_seed(1)
    cfg = PhilTaConfig(
        vocab_size=32,
        d_model=16,
        d_kv=4,
        d_ff=32,
        num_layers=1,
        num_decoder_layers=1,
        num_heads=4,
        dropout_rate=0.0,
    )
    model = PhilTaT5Model(cfg).eval()
    with torch.no_grad():
        model.shared.weight.mul_(100.0)
        model.lm_head.weight.mul_(5.0)
    old_shared = model.shared.weight.clone()
    old_emb_norm = float(model.shared.weight.detach().norm(dim=-1).mean())
    old_lm_norm = float(model.lm_head.weight.detach().norm(dim=-1).mean())

    init_vec = torch.ones(16, dtype=torch.float32) * 25.0
    model.resize_token_embeddings(40, semantic_inits={35: init_vec})
    assert model.config.vocab_size == 40
    assert torch.allclose(model.shared.weight[:32], old_shared)
    # Semantic init preserves exact direction and matches base embedding L2 norm!
    cos = float(
        torch.nn.functional.cosine_similarity(
            model.shared.weight[35].detach().unsqueeze(0), init_vec.unsqueeze(0)
        )
    )
    assert cos > 0.9999
    new_emb_norm = float(model.shared.weight[35].detach().norm())
    assert abs(new_emb_norm - old_emb_norm) / old_emb_norm < 1e-3
    rand_emb_norm = float(model.shared.weight[36].detach().norm())
    assert abs(rand_emb_norm - old_emb_norm) / old_emb_norm < 1e-3
    new_lm_norm = float(model.lm_head.weight[35].detach().norm())
    assert abs(new_lm_norm - old_lm_norm) / old_lm_norm < 1e-3


def test_t5_koine_tokenizer_roundtrip_and_special_tokens() -> None:
    """Tokenizer preserves inline <extra_id_N> and polytonic Greek pieces."""
    pieces = [
        ("<pad>", 0.0),
        ("</s>", 0.0),
        ("<unk>", 0.0),
        ("\u2581\u03ba\u03b1\u1f76", -1.0),
        ("\u2581\u03bb\u03cc\u03b3\u03bf\u03c2", -1.5),
    ]
    tok = PhilTaTokenizer(
        pieces=pieces,
        special_tokens={"<pad>": 0, "</s>": 1, "<unk>": 2, "<extra_id_0>": 5},
        base_vocab_size=6,
    )
    assert normalize_philta_text("  Καὶ   ΛΟΓΟΣ ") == "καὶ λογος"
    ids = tok.encode("<extra_id_0> καὶ λόγος", add_eos=True)
    assert ids == [5, 3, 4, 1]
    assert tok.decode(ids, skip_special_tokens=True) == "καὶ λόγος"


def test_literary_loader_excludes_thomas_and_nc_even_under_thomas_repo(
    tmp_path: Path,
) -> None:
    """Relative-path Thomas guard works even when parent path contains 'thomas'."""
    lit_root = tmp_path / "thomas" / "scriptorium-sahidic-lit"
    ok_dir = lit_root / "pistis-sophia"
    ok_dir.mkdir(parents=True)
    (ok_dir / "ok.tt").write_text(
        '<meta license="CC-BY 4.0">'
        '<translation translation="And Jesus spoke to his disciples.">'
        '<norm pos="CONJ" norm="ⲁⲩⲱ">ⲁⲩⲱ</norm>'
        '<norm pos="NPROP" norm="ⲓⲏⲥⲟⲩⲥ">ⲓⲏⲥⲟⲩⲥ</norm>'
        '<norm pos="V" norm="ϣⲁϫⲉ">ϣⲁϫⲉ</norm>'
        "</translation>",
        encoding="utf-8",
    )
    nc_dir = lit_root / "nc-work"
    nc_dir.mkdir(parents=True)
    (nc_dir / "nc.tt").write_text(
        '<meta license="CC-BY-NC-SA 4.0">'
        '<translation translation="Forbidden non-commercial text.">'
        '<norm pos="N" norm="ⲣⲱⲙⲉ">ⲣⲱⲙⲉ</norm>'
        '<norm pos="N" norm="ϣⲏⲣⲉ">ϣⲏⲣⲉ</norm>'
        '<norm pos="V" norm="ϫⲱ">ϫⲱ</norm>'
        "</translation>",
        encoding="utf-8",
    )
    th_dir = lit_root / "thomas-gospel"
    th_dir.mkdir(parents=True)
    (th_dir / "gospel.tt").write_text(
        '<meta license="CC-BY 4.0">'
        '<translation translation="Never include Thomas.">'
        '<norm pos="N" norm="ⲣⲱⲙⲉ">ⲣⲱⲙⲉ</norm>'
        '<norm pos="N" norm="ϣⲏⲣⲉ">ϣⲏⲣⲉ</norm>'
        '<norm pos="V" norm="ϫⲱ">ϫⲱ</norm>'
        "</translation>",
        encoding="utf-8",
    )
    pairs, texts = load_open_scriptorium_literary_pairs(lit_root)
    assert len(pairs) == 1
    assert len(texts) == 1
    assert "jesus spoke" in pairs[0][1]
    assert not _is_open_license('<meta license="by-nc-sa">')
    assert _is_open_license('<meta license="CC-BY-SA 4.0">')


def test_restore_greek_casing_and_acute() -> None:
    """Proper nouns capitalize and grave accents convert to acute cleanly."""
    restored = restore_greek_casing_and_acute(
        "εἶπεν δὲ ὁ ἰησοῦς πρὸς τὸν θεὸν",
        proper_bare_lemmas={"ιησους"},
    )
    assert restored == "εἶπεν δέ ὁ Ἰησοῦς πρός τόν θεόν"


def test_interleave_model_candidates_fair_pooling() -> None:
    """Round-robin pooling gives heterogeneous architectures equal top-rank slots."""
    philta_cands = ["a1", "a2", "shared", "a3"]
    greta_cands = ["b1", "shared", "b2", "b3"]
    pooled = interleave_model_candidates([philta_cands, greta_cands], max_pool=5)
    assert pooled == ["a1", "b1", "a2", "shared", "b2"]


def test_split_glued_greek_words_orthographic_safety() -> None:
    """Valid single Greek forms are never split; orthographic merges are repaired."""
    from typing import cast

    from zetodos_thomas.morphology.greek_inflector import GreekInflector
    from zetodos_thomas.schemas.linguistic import GreekMorphFeatures

    class _FakeInflector:
        def __init__(self) -> None:
            self._known = {
                "ζώ",
                "σης",
                "βαλεῖ",
                "τε",
                "κατακρινεῖ",
                "τήν",
                "τόν",
                "θεόν",
            }

        def analyze_surface(
            self, word: str
        ) -> list[tuple[str, GreekMorphFeatures, float]]:
            if word in self._known:
                return [(word, GreekMorphFeatures(pos="V"), -1.0)]
            return [(word, GreekMorphFeatures(pos="UNK"), -20.0)]

    inf = cast(GreekInflector, _FakeInflector())
    # Valid single inflected forms missing from finite table must NEVER be split
    assert (
        split_glued_greek_words("ζώσης βαλεῖτε κατακρινεῖτε", inf)
        == "ζώσης βαλεῖτε κατακρινεῖτε"
    )
    # True orthographic merges (internal ς, breathing, double accent) split cleanly
    assert (
        split_glued_greek_words("αὐτούςπειράσατε τήνἑρμηνείαν τόνθεόν", inf)
        == "αὐτούς πειράσατε τήν ἑρμηνείαν τόν θεόν"
    )
    # Diphthong breathing (καίεἶπεν -> καί εἶπεν) splits before diphthong start
    assert split_glued_greek_words("καίεἶπεν", inf) == "καί εἶπεν"


def test_ensemble_beam_search_matches_single_identical_model() -> None:
    """Averaging two identical models matches single-model beam search exactly."""
    torch.manual_seed(7)
    cfg = PhilTaConfig(
        vocab_size=32,
        d_model=16,
        d_kv=4,
        d_ff=32,
        num_layers=1,
        num_decoder_layers=1,
        num_heads=4,
        dropout_rate=0.0,
    )
    m1 = PhilTaT5Model(cfg).eval()
    m2 = PhilTaT5Model(cfg).eval()
    m2.load_state_dict(m1.state_dict())
    inp = torch.tensor([[3, 9, 14, 1]], dtype=torch.long)
    single = m1.beam_search(
        input_ids=inp,
        beam_size=3,
        max_new_tokens=10,
        length_penalty=1.0,
        repetition_penalty=1.2,
        no_repeat_ngram_size=3,
    )
    ens = PhilTaT5Model.ensemble_beam_search(
        [m1, m2],
        inp,
        beam_size=3,
        max_new_tokens=10,
        length_penalty=1.0,
        repetition_penalty=1.2,
        no_repeat_ngram_size=3,
    )
    assert len(single[0]) == len(ens[0])
    assert single[0][0][0] == ens[0][0][0]
    assert abs(single[0][0][1] - ens[0][0][1]) < 1e-4


def test_split_coptic_light_verb_general_morphology() -> None:
    """Light-verb splitter splits Greek stems cleanly without touching native words."""
    from zetodos_thomas.neural.t5_koine.corpus_builder import split_coptic_light_verb

    stems = frozenset({"παρατηρει", "παραγω", "ελεημοσυνη", "καρπος", "υβριζω", "χρω"})
    assert split_coptic_light_verb("ρπαρατηρει", "V", stems) == ["ρ", "παρατηρει"]
    assert split_coptic_light_verb("ρπαραγε", "V", stems) == ["ρ", "παραγε"]
    assert split_coptic_light_verb("ρϩυβριζε", "V", stems) == ["ρ", "ϩυβριζε"]
    assert split_coptic_light_verb("ϯελεημοσυνη", "V", stems) == ["ϯ", "ελεημοσυνη"]
    assert split_coptic_light_verb("ϯκαρπος", "V", stems) == ["ϯ", "καρπος"]
    assert split_coptic_light_verb("ρχρω", "V", stems) == ["ρ", "χρω"]
    # Native Coptic words are never split
    assert split_coptic_light_verb("ραστε", "N", stems) == ["ραστε"]
    assert split_coptic_light_verb("ϯτων", "V", stems) == ["ϯτων"]
    assert split_coptic_light_verb("ρϩοτε", "V", stems) == ["ρϩοτε"]


def test_v7_defaults_and_generated_artifacts(tmp_path: Path) -> None:
    """Verify clean model-v7 weights, checkpoint resolver, and committed artifacts."""
    from zetodos_thomas.eval.benchmark import EvalReport
    from zetodos_thomas.ingest.paths import require_repo_root
    from zetodos_thomas.neural.t5_koine import (
        V7_NOISY_CHANNEL_WEIGHTS,
        resolve_default_v7_model_dirs,
    )
    from zetodos_thomas.schemas.generated import GeneratedCorpus

    assert V7_NOISY_CHANNEL_WEIGHTS.w_fwd == 1.0
    assert V7_NOISY_CHANNEL_WEIGHTS.w_rev == 0.40
    assert V7_NOISY_CHANNEL_WEIGHTS.w_mbr == 0.0
    assert V7_NOISY_CHANNEL_WEIGHTS.w_ver == 0.0
    assert V7_NOISY_CHANNEL_WEIGHTS.w_agree == 0.0

    # Local v7 dir precedence over experiments
    d1 = tmp_path / "data/local/model-v7/a_philta"
    d2 = tmp_path / "data/local/model-v7/b_greta"
    d1.mkdir(parents=True)
    d2.mkdir(parents=True)
    (d1 / "model.safetensors").write_bytes(b"")
    (d2 / "model.safetensors").write_bytes(b"")
    assert resolve_default_v7_model_dirs(tmp_path) == [d1.resolve(), d2.resolve()]

    root = require_repo_root()
    gen_p = root / "data/generated/thomas-generated-v7.json"
    rep_p = root / "data/generated/eval-report-v7.json"
    ext_p = root / "data/generated/eval-report-v7-extended.json"
    assert gen_p.is_file() and gen_p.stat().st_size < 1024 * 1024
    assert rep_p.is_file() and ext_p.is_file()

    corp = GeneratedCorpus.model_validate_json(gen_p.read_text(encoding="utf-8"))
    assert corp.id == "thomas-generated-v7"
    assert corp.model_id == "model-v7"
    assert len(corp.units) == 115

    rep = EvalReport.model_validate_json(rep_p.read_text(encoding="utf-8"))
    assert rep.id == "eval-report-v7"
    assert rep.model_id == "model-v7"
    assert rep.nt_holdout.ordered_content_lemma_f1 >= 0.75
    assert rep.poxy_convergent_non_synoptic is not None
    assert rep.poxy_convergent_non_synoptic.clear_surviving_char_f1_itacism >= 0.78
