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


def test_sahidic_canonicalizer_general_rules_and_roundtrip(tmp_path: Path) -> None:
    """Canonicalizer splits EXIST/PREP, fixes OOV variants, leaves Greek intact."""
    from zetodos_thomas.neural.t5_koine.corpus_builder import (
        SahidicCanonicalizer,
        format_coptic_for_philta,
    )
    from zetodos_thomas.schemas.linguistic import CopticMorpheme

    canon = SahidicCanonicalizer(
        corpus_freq={
            "ⲛⲁⲓⲁⲧ": 80,
            "ⲙⲛⲛⲥⲁ": 290,
            "ⲥⲁⲙⲁⲣⲓⲧⲏⲥ": 11,
            "ⲥⲁⲉⲓⲛ": 14,
            "ϣⲟϣⲧ": 7,
            "ⲙⲟⲩⲟⲩⲧ": 135,
            "ⲙⲉⲩⲧ": 5,
            "ⲉⲕⲓⲃⲉ": 10,
            "ⲕⲓⲃⲉ": 2,
            "ϭⲗⲙⲁⲓ": 2,
            "ⲧⲁϩⲉ": 25,
        },
        corpus_pos={
            "ⲛⲁⲓⲁⲧ": {"VBD": 80},
            "ⲙⲛⲛⲥⲁ": {"PREP": 290},
            "ⲥⲁⲙⲁⲣⲓⲧⲏⲥ": {"N": 11},
            "ⲥⲁⲉⲓⲛ": {"N": 14},
            "ϣⲟϣⲧ": {"N": 7},
            "ⲙⲟⲩⲟⲩⲧ": {"V": 135},
            "ⲉⲕⲓⲃⲉ": {"N": 10},
            "ⲧⲁϩⲉ": {"V": 20, "VSTAT": 5},
        },
        ccl_var_to_head={"ϭⲉⲗⲙⲁⲓ": "ϭⲗⲙⲁⲓ", "ⲛⲉⲉⲓⲁⲧ": "ⲛⲁⲓⲁⲧ"},
        ccl_heads=frozenset({"ϭⲗⲙⲁⲓ", "ⲛⲁⲓⲁⲧ", "ⲥⲓⲣ"}),
        greek_bare_vocab=frozenset({"ερμηνεια", "ταλαιπωρος", "σαμαριτης"}),
    )

    # Round-trip JSON persistence
    p = canon.save_json(tmp_path / "sahidic-canon.json")
    loaded = SahidicCanonicalizer.load_json(p)

    # 1. Generalized existential + possessive allomorph unification vs PREP/NUM
    assert loaded.canonicalize("ⲙⲛ", "ⲙⲛ", "EXIST") == "ⲙⲙⲛ"
    assert loaded.canonicalize("ⲙⲛⲧ", "ⲙⲛⲧⲉ", "EXIST") == "ⲙⲙⲛⲧ"
    assert loaded.canonicalize("ⲙⲛⲧⲁ", "ⲙⲛⲧⲁ", "EXIST") == "ⲙⲙⲛⲧ"
    assert loaded.canonicalize("ⲙⲛⲧⲏ", "ⲙⲛⲧⲁ", "EXIST") == "ⲙⲙⲛⲧ"
    assert loaded.canonicalize("ⲙⲙⲛⲧⲏ", "ⲙⲛⲧⲁ", "EXIST") == "ⲙⲙⲛⲧ"
    assert loaded.canonicalize("ⲙⲛⲧϥ", "ⲙⲛⲧϥ", "EXIST") == "ⲙⲙⲛⲧϥ"
    assert loaded.canonicalize("ⲩⲛ", "ⲟⲩⲛ", "EXIST") == "ⲟⲩⲛ"
    assert loaded.canonicalize("ⲩⲛⲧⲏ", "ⲟⲩⲛⲧⲁ", "EXIST") == "ⲟⲩⲛⲧ"
    assert loaded.canonicalize("ⲟⲩⲛⲧⲁ", "ⲟⲩⲛⲧⲁ", "EXIST") == "ⲟⲩⲛⲧ"
    assert loaded.canonicalize("ⲙⲛ", "ⲙⲛ", "PREP") == "ⲙⲛ"
    assert loaded.canonicalize("ⲙⲛⲧⲏ", "ⲙⲛⲧⲏ", "NUM") == "ⲙⲛⲧⲏ"
    # 2. Regular labial assimilation & 2pl PPERO canonicalization
    assert loaded.canonicalize("ϩⲉⲙ", "ⲟⲩ", "ART") == "ϩⲉⲛ"
    assert loaded.canonicalize("ⲟⲩⲙ", "ⲟⲩⲛ", "EXIST") == "ⲟⲩⲛ"
    assert loaded.canonicalize("ⲧⲏⲛⲉ", "ⲛⲧⲱⲧⲛ", "PPERO") == "ⲧⲏⲩⲧⲛ"
    assert loaded.canonicalize("ⲧⲏⲛⲉ", "ⲧⲏⲛⲉ", "N") == "ⲧⲏⲛⲉ"
    # 3. OOV Sahidic / Subakhmimic orthographic variants & construct backoff
    assert loaded.canonicalize("ⲛⲉⲉⲓⲁⲧ", "ⲛⲁⲓⲁⲧ", "VBD") == "ⲛⲁⲓⲁⲧ"
    assert loaded.canonicalize("ⲙⲙⲛⲛⲥⲁ", "ⲙⲛⲛⲥⲁ", "PREP") == "ⲙⲛⲛⲥⲁ"
    assert loaded.canonicalize("ⲥⲁⲙⲁⲣⲉⲓⲧⲏⲥ", "ⲥⲁⲙⲁⲣⲓⲧⲏⲥ", "N") == "ⲥⲁⲙⲁⲣⲓⲧⲏⲥ"
    assert loaded.canonicalize("ⲥⲟⲓⲛ", "ⲥⲁⲉⲓⲛ", "N") == "ⲥⲁⲉⲓⲛ"
    assert loaded.canonicalize("ϣⲁϣⲧ", "ϣⲟϣⲧ", "N") == "ϣⲟϣⲧ"
    assert loaded.canonicalize("ⲙⲉⲩⲧ", "ⲙⲟⲩⲟⲩⲧ", "V") == "ⲙⲟⲩⲟⲩⲧ"
    assert loaded.canonicalize("ⲕⲓⲃⲉ", "ⲉⲕⲓⲃⲉ", "N") == "ⲉⲕⲓⲃⲉ"
    assert loaded.canonicalize("ϭⲉⲗⲙⲁⲓ", "ϭⲗⲙⲁⲓ", "N") == "ϭⲗⲙⲁⲓ"
    # 4. Never corrupt valid Greek words, Greek inflected endings, or VSTAT stems
    assert loaded.canonicalize("ϩⲉⲣⲙⲏⲛⲉⲓⲁ", "ϩⲉⲣⲙⲏⲛⲉⲓⲁ", "N") == "ϩⲉⲣⲙⲏⲛⲉⲓⲁ"
    assert loaded.canonicalize("ⲧⲁⲗⲁⲓⲡⲱⲣⲟⲛ", "ⲧⲁⲗⲁⲓⲡⲱⲣⲟⲥ", "A") == "ⲧⲁⲗⲁⲓⲡⲱⲣⲟⲛ"
    assert loaded.canonicalize("ⲧⲟϩⲉ", "ϯϩⲉ", "VSTAT") == "ⲧⲟϩⲉ"

    # Integration with format_coptic_for_philta
    ms = [
        CopticMorpheme(
            seq=0, group_seq=0, orig="ⲙⲛ", norm="ⲙⲛ", lemma="ⲙⲛ", pos="EXIST"
        ),
        CopticMorpheme(
            seq=1, group_seq=1, orig="ⲥⲟⲓⲛ", norm="ⲥⲟⲓⲛ", lemma="ⲥⲁⲉⲓⲛ", pos="N"
        ),
        CopticMorpheme(
            seq=2, group_seq=2, orig="ⲙⲛ", norm="ⲙⲛ", lemma="ⲙⲛ", pos="PREP"
        ),
    ]
    assert (
        format_coptic_for_philta(ms, unified_script=True, canonicalizer=loaded)
        == "μμν σαειν μν"
    )


def test_unified_tokenizer_extra_coptic_lemmas_unshattered() -> None:
    """Extra native CCL lemmas receive whole-word tokens without shadowing Greek."""
    pieces = [
        ("<pad>", 0.0),
        ("</s>", 0.0),
        ("<unk>", 0.0),
        ("\u2581", -2.0),
        ("β", -5.0),
        ("α", -5.0),
        ("ο", -5.0),
        ("ρ", -5.0),
        ("\u2581λογος", -3.0),
    ]
    base = PhilTaTokenizer(
        pieces=pieces,
        special_tokens={"<pad>": 0, "</s>": 1, "<unk>": 2, "<extra_id_0>": 9},
        base_vocab_size=10,
    )
    ext, added = base.extend_with_unified_coptic_corpus(
        ["πρωμε νουωτ", "πρωμε νουωτ"],
        min_count=2,
        max_added=64,
        exclude_greek_words={"λογος"},
        extra_coptic_lemmas=["βαϣορ", "λογος"],
    )
    added_pieces = {p for _, p in added}
    assert "\u2581βαϣορ" in added_pieces
    assert "\u2581λογος" not in added_pieces
    assert len(ext.encode("βαϣορ", add_eos=False)) == 1


def test_lexicon_hygiene_filters_block_homograph_and_meta_poisoning() -> None:
    """Lexicon hygiene blocks homograph/meta noise while keeping clean rare words."""
    from zetodos_thomas.align.lemma_aligner import (
        LexicalCandidate,
        LexicalTranslationModel,
    )
    from zetodos_thomas.neural.t5_koine.corpus_builder import (
        is_clean_ccl_english_gloss,
        is_clean_ccl_loanword_pair,
        is_content_dominant_coptic,
    )

    corpus_freq = {
        "ϣⲉ": 399,
        "ⲟⲃⲉ": 31,
        "ⲙⲛⲧⲏ": 19,
        "ⲁⲛ": 3022,
        "ⲕⲏⲙⲉ": 408,
        "ϩⲟⲧⲉ": 228,
        "ⲛⲁⲓ": 1255,
        "ⲕⲁⲧⲁ": 410,
        "ⲡⲗⲁϯⲁ": 6,
        "ⲁⲃⲱ": 0,
        "ⲃⲁϣⲟⲣ": 0,
        "ϭⲗⲙⲁⲓ": 0,
    }
    corpus_pos = {
        "ⲛⲁ": {"FUT": 8696, "PREP": 6023, "N": 200},
        "ⲡⲉ": {"ART": 4666, "COP": 3349, "N": 500},
        "ϩⲉⲛ": {"ART": 2863},
        "ⲧⲣⲉ": {"ACAUS": 1524},
        "ϣⲉ": {"N": 175, "NUM": 163},
        "ⲙⲛⲧⲏ": {"EXIST": 12, "NUM": 6},
        "ⲛⲁⲓ": {"PDEM": 1255},
        "ⲕⲁⲧⲁ": {"PREP": 410},
        "ⲕⲏⲙⲉ": {"NPROP": 408},
        "ϩⲟⲧⲉ": {"N": 228},
        "ϩⲟⲩⲛ": {"N": 47},
        "ⲥⲁϣϥ": {"NUM": 60},
    }
    lex_model = LexicalTranslationModel(
        by_lemma_pos={},
        by_lemma={
            "ⲕⲏⲙⲉ": [
                LexicalCandidate("Αἴγυπτος", "N-", 0.92, 0.92, 0.90, "N", 50.0, 300.0),
            ],
            "ϩⲟⲧⲉ": [
                LexicalCandidate("φόβος", "N-", 0.80, 0.80, 0.75, "N", 40.0, 120.0),
            ],
            "ⲕⲁⲧⲁ": [
                LexicalCandidate("κατά", "P-", 0.90, 0.90, 0.88, "L", 200.0, 150.0),
            ],
        },
    )

    # 1. CCL Coptic -> English hygiene
    assert not is_clean_ccl_english_gloss("ϣⲉ", "pig", corpus_freq=corpus_freq)
    assert not is_clean_ccl_english_gloss(
        "ⲟⲃⲉ", "channel, watercourse", corpus_freq=corpus_freq
    )
    assert not is_clean_ccl_english_gloss(
        "ⲁⲛ", "great one (of . . .)", corpus_freq=corpus_freq
    )
    assert not is_clean_ccl_english_gloss("ⲙⲛⲧⲏ", "fifteen", corpus_freq=corpus_freq)
    assert not is_clean_ccl_english_gloss(
        "ⲁⲃⲱ", "fortress [?]", corpus_freq=corpus_freq
    )
    assert not is_clean_ccl_english_gloss(
        "ⲃⲏⲃ", "meaning unknown", corpus_freq=corpus_freq
    )
    assert not is_clean_ccl_english_gloss("ⲡ", "80", corpus_freq=corpus_freq)
    assert is_clean_ccl_english_gloss("ⲁⲃⲱ", "dragnet", corpus_freq=corpus_freq)
    assert is_clean_ccl_english_gloss("ⲃⲁϣⲟⲣ", "fox", corpus_freq=corpus_freq)
    assert is_clean_ccl_english_gloss("ϭⲗⲙⲁⲓ", "jar, vase", corpus_freq=corpus_freq)

    # 2. CCL Greek loanword hygiene
    assert not is_clean_ccl_loanword_pair(
        "ⲛ",
        "ἤ",
        corpus_freq=corpus_freq,
        corpus_pos=corpus_pos,
        lexical_model=lex_model,
    )
    assert not is_clean_ccl_loanword_pair(
        "ⲛⲁⲓ",
        "ναί",
        corpus_freq=corpus_freq,
        corpus_pos=corpus_pos,
        lexical_model=lex_model,
    )
    assert not is_clean_ccl_loanword_pair(
        "ⲕⲏⲙⲉ",
        "κόμμι",
        corpus_freq=corpus_freq,
        corpus_pos=corpus_pos,
        lexical_model=lex_model,
    )
    assert not is_clean_ccl_loanword_pair(
        "ϩⲟⲧⲉ",
        "ὅτε",
        corpus_freq=corpus_freq,
        corpus_pos=corpus_pos,
        lexical_model=lex_model,
    )
    assert is_clean_ccl_loanword_pair(
        "ⲕⲁⲧⲁ",
        "κατά",
        corpus_freq=corpus_freq,
        corpus_pos=corpus_pos,
        lexical_model=lex_model,
    )
    assert is_clean_ccl_loanword_pair(
        "ⲡⲗⲁϯⲁ",
        "πλατεῖα",
        corpus_freq=corpus_freq,
        corpus_pos=corpus_pos,
        lexical_model=lex_model,
    )

    # 3. Native lexical-word dominance hygiene (content + NUM + IMOD combined)
    assert not is_content_dominant_coptic("ⲛⲁ", corpus_pos)
    assert not is_content_dominant_coptic("ⲡⲉ", corpus_pos)
    assert not is_content_dominant_coptic("ϩⲉⲛ", corpus_pos)
    assert not is_content_dominant_coptic("ⲧⲣⲉ", corpus_pos)
    assert not is_content_dominant_coptic("ⲙⲛⲧⲏ", corpus_pos)
    assert is_content_dominant_coptic("ϣⲉ", corpus_pos)
    assert is_content_dominant_coptic("ϩⲟⲩⲛ", corpus_pos)
    assert is_content_dominant_coptic("ⲥⲁϣϥ", corpus_pos)
    assert is_content_dominant_coptic("ⲁⲃⲱ", corpus_pos)

    # 4. Bidirectional & polysemy-aware single-sense native lexicon hygiene
    from zetodos_thomas.neural.t5_koine.corpus_builder import (
        SahidicCanonicalizer,
        is_clean_native_lex_pair,
        split_oov_ji_light_verb,
    )

    cf2 = {
        **corpus_freq,
        "ⲙⲁϩ": 43,
        "ⲟϣ": 96,
        "ⲧⲁϥ": 5,
        "ⲧⲙⲙⲟⲟϣⲉ": 1,
        "ϩⲓⲱⲧ": 18,
        "ⲉⲣⲱⲧⲉ": 36,
        "ϣⲱⲧⲉ": 49,
    }
    pos2 = {
        **corpus_pos,
        "ⲙⲁϩ": {"N": 27, "V": 16},
        "ⲟϣ": {"VSTAT": 72, "V": 24},
        "ⲧⲁϥ": {"N": 5},
        "ϩⲓⲱⲧ": {"PREP": 18},
        "ⲉⲣⲱⲧⲉ": {"N": 36},
        "ϣⲱⲧⲉ": {"N": 49},
    }
    # Polysemous high-freq words and noisy low-p_cg / negated forms are blocked
    assert not is_clean_native_lex_pair(
        "ⲙⲁϩ",
        LexicalCandidate(
            greek_lemma="εὐωδία",
            greek_pos="N-",
            score=0.4,
            prob_g_given_c=0.55,
            prob_c_given_g=0.129,
            provenance="N",
            count_nt=0.0,
            count_ot=8.0,
        ),
        corpus_freq=cf2,
        corpus_pos=pos2,
    )
    assert not is_clean_native_lex_pair(
        "ⲟϣ",
        LexicalCandidate(
            greek_lemma="ἀναγινώσκω",
            greek_pos="V-",
            score=0.4,
            prob_g_given_c=0.70,
            prob_c_given_g=0.209,
            provenance="V",
            count_nt=0.0,
            count_ot=9.0,
        ),
        corpus_freq=cf2,
        corpus_pos=pos2,
    )
    assert not is_clean_native_lex_pair(
        "ϣⲉ",
        LexicalCandidate(
            greek_lemma="ξύλον",
            greek_pos="N-",
            score=0.4,
            prob_g_given_c=0.46,
            prob_c_given_g=0.500,
            provenance="N",
            count_nt=10.0,
            count_ot=78.0,
        ),
        corpus_freq=cf2,
        corpus_pos=pos2,
    )
    assert not is_clean_native_lex_pair(
        "ⲧⲁϥ",
        LexicalCandidate(
            greek_lemma="πᾶς",
            greek_pos="A-",
            score=0.1,
            prob_g_given_c=0.63,
            prob_c_given_g=0.001,
            provenance="N",
            count_nt=0.0,
            count_ot=6.0,
        ),
        corpus_freq=cf2,
        corpus_pos=pos2,
    )
    assert not is_clean_native_lex_pair(
        "ⲧⲙⲙⲟⲟϣⲉ",
        LexicalCandidate(
            greek_lemma="πορεύομαι",
            greek_pos="V-",
            score=0.2,
            prob_g_given_c=0.55,
            prob_c_given_g=0.100,
            provenance="V",
            count_nt=0.0,
            count_ot=3.0,
        ),
        corpus_freq=cf2,
        corpus_pos=pos2,
    )
    # Lexicalized multi-char PREP and monosemous high-freq nouns are kept
    assert is_clean_native_lex_pair(
        "ϩⲓⲱⲧ",
        LexicalCandidate(
            greek_lemma="ἐνδύω",
            greek_pos="V-",
            score=0.3,
            prob_g_given_c=0.52,
            prob_c_given_g=0.101,
            provenance="V",
            count_nt=6.3,
            count_ot=1.0,
        ),
        corpus_freq=cf2,
        corpus_pos=pos2,
    )
    assert is_clean_native_lex_pair(
        "ⲉⲣⲱⲧⲉ",
        LexicalCandidate(
            greek_lemma="γάλα",
            greek_pos="N-",
            score=0.8,
            prob_g_given_c=0.83,
            prob_c_given_g=0.717,
            provenance="N",
            count_nt=5.0,
            count_ot=28.0,
        ),
        corpus_freq=cf2,
        corpus_pos=pos2,
    )

    # 5. Native Coptic word rescue in unified tokenizer suffix heuristic
    base_tok = PhilTaTokenizer(
        pieces=[
            ("<pad>", 0.0),
            ("</s>", 0.0),
            ("<unk>", 0.0),
            ("\u2581", -2.0),
            ("\u2581ουο", -5.0),
            ("ει", -5.0),
            ("\u2581με", -5.0),
            ("ευε", -5.0),
            ("\u2581πατασσε", -5.0),
            ("ι", -5.0),
        ],
        special_tokens={},
        base_vocab_size=10,
        pad_id=0,
        eos_id=1,
        unk_id=2,
    )
    ext_tok, added = base_tok.extend_with_unified_coptic_corpus(
        ["ουοει μεευε πατασσει"] * 6,
        min_count=3,
        max_added=20,
        exclude_greek_words=(),
        keep_native_words=("ουοει", "μεευε"),
    )
    added_pieces = {p for _, p in added}
    assert "\u2581ουοει" in added_pieces
    assert "\u2581μεευε" in added_pieces
    assert "\u2581πατασσει" not in added_pieces
    assert len(ext_tok.encode("ουοει", add_eos=False)) == 1

    # 6. Productive OOV ϫⲓ + noun light-verb decomposition (keeps attested forms)
    sc = SahidicCanonicalizer(
        corpus_freq={"ⲉⲣⲱⲧⲉ": 36, "ⲕⲗⲏⲣⲟⲛⲟⲙⲓⲁ": 177, "ϫⲓⲛϭⲟⲛⲥ": 146},
        corpus_pos={"ⲉⲣⲱⲧⲉ": {"N": 36}, "ⲕⲗⲏⲣⲟⲛⲟⲙⲓⲁ": {"N": 177}},
        ccl_var_to_head={},
        ccl_heads=frozenset(),
        greek_bare_vocab=frozenset(),
    )
    assert split_oov_ji_light_verb("ϫⲓⲉⲣⲱⲧⲉ", "V", sc) == ["ϫⲓ", "ⲉⲣⲱⲧⲉ"]
    assert split_oov_ji_light_verb("ϫⲓⲕⲗⲏⲣⲟⲛⲟⲙⲓⲁ", "V", sc) == [
        "ϫⲓ",
        "ⲕⲗⲏⲣⲟⲛⲟⲙⲓⲁ",
    ]
    assert split_oov_ji_light_verb("ϫⲓⲛϭⲟⲛⲥ", "V", sc) == ["ϫⲓⲛϭⲟⲛⲥ"]
    assert split_oov_ji_light_verb("ϫⲓⲉⲣⲱⲧⲉ", "NPROP", sc) == ["ϫⲓⲉⲣⲱⲧⲉ"]


def test_v10_bohairic_vocab_and_epoch_builder() -> None:
    """Verify v10 Bohairic vocab extension, zero-UNK sou, and pure-Sahidic reverse."""
    import random

    from zetodos_thomas.neural.t5_koine.corpus_builder import (
        BitextRecord,
        TrilingualPhilTaDataset,
    )
    from zetodos_thomas.neural.t5_koine.tokenizer import (
        DIALECT_BOH,
        TASK_COP_TO_GRC,
        TASK_GRC_TO_COP,
    )
    from zetodos_thomas.neural.t5_koine.train import _make_clean_v10_epoch_pairs

    base_tok = PhilTaTokenizer(
        pieces=[
            ("<pad>", 0.0),
            ("</s>", 0.0),
            ("<unk>", 0.0),
            ("\u2581", -2.0),
            ("\u2581κοσμος", -4.0),
        ],
        special_tokens={
            "<pad>": 0,
            "</s>": 1,
            "<unk>": 2,
            TASK_COP_TO_GRC: 5,
            TASK_GRC_TO_COP: 6,
            DIALECT_BOH: 7,
        },
        base_vocab_size=8,
        pad_id=0,
        eos_id=1,
        unk_id=2,
    )
    ext_tok, added = base_tok.extend_with_unified_coptic_corpus(
        ["ϣαϫε μουι κοσμος"] * 6,
        min_count=3,
        max_added=30,
        exclude_greek_words=("κοσμος",),
        bohairic_coptic_texts=["ϧεν ουοϩ κοσμος ⲋ"] * 10,
        max_bohairic_added=5,
        bohairic_min_count=8,
    )
    added_pieces = {p for _, p in added}
    assert "\u2581ϣαϫε" in added_pieces
    assert "\u2581μουι" in added_pieces
    assert "\u2581ϧεν" in added_pieces
    assert "\u2581ουοϩ" in added_pieces
    assert "\u2581κοσμος" not in added_pieces
    assert "ⲋ" in added_pieces
    assert ext_tok.unk_id not in ext_tok.encode("ϧεν ουοϩ ⲋ", add_eos=False)

    def _rec(uid: str, dom: str, cop: str, grc: str) -> BitextRecord:
        return BitextRecord(
            unit_id=uid,
            domain=dom,
            morphemes=(),
            coptic_clean=cop,
            greek_natural=grc,
            greek_ref_acute=grc,
        )

    ds = TrilingualPhilTaDataset(
        nt_train=[_rec(f"nt.{i}", "nt", f"ϣαϫε {i}", f"λόγος {i}") for i in range(6)],
        nt_dev=[],
        nt_dev_units=[],
        ot_train=[_rec(f"ot.{i}", "ot", f"μουι {i}", f"λέων {i}") for i in range(6)],
        clause_aug=[],
        window_aug=[],
        ccl_lex_cop_grc=[],
        native_lex_cop_grc=[],
        lit_cop_eng_pairs=[],
        cop_eng_pairs=[],
        eng_grc_pairs=[],
        coptic_vocab_texts=[],
        proper_bare_lemmas=set(),
        boh_nt_train=[
            _rec(f"boh.nt.{i}", "boh_nt", f"ϧεν {i}", f"ἐν {i}") for i in range(2500)
        ],
        boh_ot_train=[
            _rec(f"boh.ot.{i}", "boh_ot", f"ουοϩ {i}", f"καί {i}") for i in range(4000)
        ],
    )
    ep_early = _make_clean_v10_epoch_pairs(
        ds=ds, rng=random.Random(1), epoch_idx=0, skip_english=True, taper_start_epoch=6
    )
    ep_polish = _make_clean_v10_epoch_pairs(
        ds=ds, rng=random.Random(1), epoch_idx=6, skip_english=True, taper_start_epoch=6
    )
    boh_fwd_early = [
        (s, t) for s, t in ep_early if s.startswith(f"{TASK_COP_TO_GRC} {DIALECT_BOH} ")
    ]
    boh_fwd_polish = [
        (s, t)
        for s, t in ep_polish
        if s.startswith(f"{TASK_COP_TO_GRC} {DIALECT_BOH} ")
    ]
    rev_all = [(s, t) for s, t in ep_early if s.startswith(f"{TASK_GRC_TO_COP} ")]
    assert len(boh_fwd_early) == 2500 + 4000
    assert len(boh_fwd_polish) == 1000 + 2000
    assert rev_all and all("ϧεν" not in t and "ουοϩ" not in t for _, t in rev_all)


def test_v11_decoder_word_dropout_masks_train_only() -> None:
    """Decoder word dropout masks multi-word train inputs; keeps BOS/pad/eval safe."""
    torch.manual_seed(42)
    cfg = PhilTaConfig(
        vocab_size=64,
        d_model=16,
        d_kv=4,
        d_ff=32,
        num_layers=1,
        num_decoder_layers=1,
        num_heads=4,
        dropout_rate=0.0,
    )
    model = PhilTaT5Model(cfg)
    # Row 0: multi-word target (len 8); Row 1: single-word lexical anchor (len 2 + pads)
    labels = torch.tensor(
        [
            [10, 11, 12, 13, 14, 15, 16, 1],
            [20, 1, -100, -100, -100, -100, -100, -100],
        ],
        dtype=torch.long,
    )
    shifted = model.shift_right(labels)

    model.train()
    # Deterministic drop_prob=1.0 checks exact masking invariants
    dropped_all = model.apply_decoder_word_dropout(
        shifted, labels, drop_prob=1.0, drop_token_id=2, min_target_tokens=4
    )
    # BOS (pos 0) never dropped; non-BOS multi-word tokens dropped to unk=2
    assert int(dropped_all[0, 0]) == 0
    assert dropped_all[0, 1:].tolist() == [2, 2, 2, 2, 2, 2, 2]
    # Single-word lexical anchor (len 2 < 4) completely untouched
    assert dropped_all[1].tolist() == shifted[1].tolist()
    # Original labels tensor untouched
    assert labels[0].tolist() == [10, 11, 12, 13, 14, 15, 16, 1]

    # Realistic p=0.20 drops roughly ~20% on large batch
    big_labels = torch.full((64, 20), 12, dtype=torch.long)
    big_labels[:, -1] = 1
    big_shifted = model.shift_right(big_labels)
    dropped_20 = model.apply_decoder_word_dropout(
        big_shifted, big_labels, drop_prob=0.20, drop_token_id=2
    )
    assert (dropped_20[:, 0] == 0).all()
    frac = float((dropped_20[:, 1:] == 2).float().mean())
    assert 0.14 < frac < 0.26

    # eval() mode must be an exact no-op
    model.eval()
    dropped_eval = model.apply_decoder_word_dropout(
        shifted, labels, drop_prob=1.0, drop_token_id=2
    )
    assert torch.equal(dropped_eval, shifted)


def test_v11_derivational_prefix_splitting_and_tokenizer() -> None:
    """Productive Sahidic ref-/mnt-/at- prefixes split cleanly without over-split."""
    from zetodos_thomas.neural.t5_koine.corpus_builder import (
        SahidicCanonicalizer,
        format_coptic_for_philta,
        split_oov_derivational_prefix,
    )
    from zetodos_thomas.schemas.linguistic import CopticMorpheme

    sc = SahidicCanonicalizer(
        corpus_freq={
            "ⲡⲱϣ": 68,
            "ⲣⲛⲟⲃⲉ": 224,
            "ⲣⲉϥⲣⲛⲟⲃⲉ": 172,
            "ⲥϩⲓⲙⲉ": 691,
            "ⲛⲟⲃⲉ": 642,
            "ⲙⲛⲧⲣⲉ": 191,
            "ⲣⲉ": 39,
            "ⲙⲛⲧⲥⲛⲟⲟⲩⲥ": 113,
            "ⲥⲛⲟⲟⲩⲥ": 12,
            "ⲧⲟⲡⲟⲥ": 150,
        },
        corpus_pos={
            "ⲡⲱϣ": {"V": 68},
            "ⲣⲛⲟⲃⲉ": {"V": 224},
            "ⲥϩⲓⲙⲉ": {"N": 691},
            "ⲛⲟⲃⲉ": {"N": 642},
            "ⲧⲟⲡⲟⲥ": {"N": 150},
        },
        ccl_var_to_head={},
        ccl_heads=frozenset(),
        greek_bare_vocab=frozenset({"ατοπος"}),
    )

    # OOV/rare compounds split cleanly
    assert split_oov_derivational_prefix("ⲣⲉϥⲡⲱϣ", "N", sc) == ["ⲣⲉϥ", "ⲡⲱϣ"]
    assert split_oov_derivational_prefix("ⲣⲉϥⲡⲱϣⲉ", "N", sc) == ["ⲣⲉϥ", "ⲡⲱϣ"]
    assert split_oov_derivational_prefix("ⲙⲛⲧⲥϩⲓⲙⲉ", "N", sc) == ["ⲙⲛⲧ", "ⲥϩⲓⲙⲉ"]
    assert split_oov_derivational_prefix("ⲁⲧⲛⲟⲃⲉ", "N", sc) == ["ⲁⲧ", "ⲛⲟⲃⲉ"]
    assert split_oov_derivational_prefix("ⲙⲛⲧⲁⲧⲛⲟⲃⲉ", "N", sc) == [
        "ⲙⲛⲧ",
        "ⲁⲧ",
        "ⲛⲟⲃⲉ",
    ]
    # Attested frequent compounds stay intact at inference, split in training aug
    assert split_oov_derivational_prefix("ⲣⲉϥⲣⲛⲟⲃⲉ", "N", sc) == ["ⲣⲉϥⲣⲛⲟⲃⲉ"]
    assert split_oov_derivational_prefix(
        "ⲣⲉϥⲣⲛⲟⲃⲉ", "N", sc, max_compound_freq=10**9
    ) == ["ⲣⲉϥ", "ⲣⲛⲟⲃⲉ"]
    # Safeguards: short stem ⲙⲛⲧⲣⲉ, NUM ⲙⲛⲧⲥⲛⲟⲟⲩⲥ, Greek loan ⲁⲧⲟⲡⲟⲥ never split
    assert split_oov_derivational_prefix("ⲙⲛⲧⲣⲉ", "N", sc, max_compound_freq=10**9) == [
        "ⲙⲛⲧⲣⲉ"
    ]
    assert split_oov_derivational_prefix(
        "ⲙⲛⲧⲥⲛⲟⲟⲩⲥ", "NUM", sc, max_compound_freq=10**9
    ) == ["ⲙⲛⲧⲥⲛⲟⲟⲩⲥ"]
    assert split_oov_derivational_prefix("ⲁⲧⲟⲡⲟⲥ", "A", sc) == ["ⲁⲧⲟⲡⲟⲥ"]

    # Integration with format_coptic_for_philta
    ms = [
        CopticMorpheme(
            seq=0, group_seq=0, orig="ⲣⲉϥⲡⲱϣⲉ", norm="ⲣⲉϥⲡⲱϣⲉ", lemma="ⲣⲉϥⲡⲱϣ", pos="N"
        )
    ]
    assert (
        format_coptic_for_philta(
            ms, unified_script=True, canonicalizer=sc, split_oov_derivational=True
        )
        == "ρεϥ πωϣ"
    )
    # Backwards-compatible default leaves split_oov_derivational=False
    assert (
        format_coptic_for_philta(ms, unified_script=True, canonicalizer=sc) == "ρεϥπωϣε"
    )

    # Tokenizer ensures prefix tokens and skips redundant OOV derivational compounds
    base_tok = PhilTaTokenizer(
        pieces=[("<pad>", 0.0), ("</s>", 0.0), ("<unk>", 0.0), ("\u2581", -2.0)],
        special_tokens={"<pad>": 0, "</s>": 1, "<unk>": 2},
        base_vocab_size=4,
    )
    ext_tok, added = base_tok.extend_with_unified_coptic_corpus(
        ["πωϣ νοβε"] * 5,
        min_count=2,
        max_added=40,
        extra_coptic_lemmas=["ρεϥπωϣ", "βαϣορ"],
        ensure_extra_pieces=("ρεϥ", "μντ", "ατ"),
        skip_extra_words=("ρεϥπωϣ",),
    )
    added_pieces = {p for _, p in added}
    assert "\u2581ρεϥ" in added_pieces
    assert "\u2581μντ" in added_pieces
    assert "\u2581ατ" in added_pieces
    assert "\u2581βαϣορ" in added_pieces
    assert "\u2581ρεϥπωϣ" not in added_pieces
    assert len(ext_tok.encode("ρεϥ πωϣ", add_eos=False)) == 2


def test_v11_cross_dialect_false_friend_isolation() -> None:
    """Cross-dialect false-friend detector isolates divergent Bohairic homographs."""
    from zetodos_thomas.lexicon.ccl_lexicon import CclLexicon
    from zetodos_thomas.neural.t5_koine.corpus_builder import (
        BitextRecord,
        build_semantic_coptic_inits,
        detect_bohairic_false_friends,
    )
    from zetodos_thomas.neural.t5_koine.tokenizer import BOH_FALSE_FRIEND_PREFIX

    def _rec(uid: str, dom: str, cop: str, grc: str) -> BitextRecord:
        return BitextRecord(
            unit_id=uid,
            domain=dom,
            morphemes=(),
            coptic_clean=cop,
            greek_natural=grc,
            greek_ref_acute=grc,
        )

    sah: list[BitextRecord] = []
    boh: list[BitextRecord] = []
    # Background verses so PMI lift > 1.8 is well-defined
    for i in range(60):
        sah.append(_rec(f"s.bg.{i}", "nt", f"ρωμε w{i}", f"ανθρωπος g{i}"))
        boh.append(_rec(f"b.bg.{i}", "boh_nt", f"ρωμι w{i}", f"ανθρωπος g{i}"))
    # True cognate: ναυ -> οραω in both dialects
    for i in range(15):
        sah.append(_rec(f"s.nav.{i}", "nt", "ναυ ρωμε", "οραω ανθρωπος"))
        boh.append(_rec(f"b.nav.{i}", "boh_nt", "ναυ ρωμι", "οραω ανθρωπος"))
    # Semantic false friend: ϫο -> σπειρω (Sah) vs λεγω (Boh)
    for i in range(12):
        sah.append(_rec(f"s.jo.{i}", "nt", "ϫο ρωμε", "σπειρω ανθρωπος"))
        boh.append(_rec(f"b.jo.{i}", "boh_nt", "ϫο ρωμι", "λεγω ανθρωπος"))
    # Skewed homograph: εϩοου -> βους/ημερα (5x Sah) vs ημερα (50x Boh)
    for i in range(4):
        sah.append(_rec(f"s.ehb.{i}", "ot", "εϩοου ρωμε", "βους ανθρωπος"))
    sah.append(_rec("s.ehd.0", "ot", "εϩοου ρωμε", "ημερα ανθρωπος"))
    for i in range(50):
        boh.append(_rec(f"b.eh.{i}", "boh_ot", "εϩοου ρωμι", "ημερα ανθρωπος"))
    # True Greek loanword: κοσμος (must stay shared even with skewed counts)
    for i in range(10):
        sah.append(_rec(f"s.k.{i}", "nt", "κοσμος", "κοσμος"))
        boh.append(_rec(f"b.k.{i}", "boh_nt", "κοσμος", "κοσμος"))

    ff = detect_bohairic_false_friends(
        sahidic_records=sah,
        bohairic_records=boh,
        greek_bare_vocab={"κοσμος"},
    )
    assert "ϫο" in ff and "λεγω" in ff["ϫο"]
    assert "εϩοου" in ff and "ημερα" in ff["εϩοου"]
    assert "ναυ" not in ff
    assert "κοσμος" not in ff

    # Verify isolated ⳉ-prefixed token encodes cleanly and initializes from Bohairic
    base_tok = PhilTaTokenizer(
        pieces=[
            ("<pad>", 0.0),
            ("</s>", 0.0),
            ("<unk>", 0.0),
            ("\u2581", -2.0),
            ("\u2581σπειρω", -3.0),
            ("\u2581λεγω", -3.0),
        ],
        special_tokens={"<pad>": 0, "</s>": 1, "<unk>": 2},
        base_vocab_size=6,
    )
    ext_tok, added = base_tok.extend_with_unified_coptic_corpus(
        ["ϫο ναυ"] * 5,
        min_count=2,
        max_added=40,
        bohairic_coptic_texts=[f"{BOH_FALSE_FRIEND_PREFIX}ϫο ναυ"] * 10,
        max_bohairic_added=10,
        bohairic_min_count=8,
    )
    tok_id = ext_tok.piece_to_id(f"\u2581{BOH_FALSE_FRIEND_PREFIX}ϫο")
    assert tok_id is not None
    assert ext_tok.encode(f"{BOH_FALSE_FRIEND_PREFIX}ϫο", add_eos=False) == [tok_id]

    base_emb = torch.zeros((6, 4), dtype=torch.float32)
    base_emb[4] = torch.tensor([1.0, 0.0, 0.0, 0.0])  # σπειρω
    base_emb[5] = torch.tensor([0.0, 1.0, 0.0, 0.0])  # λεγω
    inits, _ = build_semantic_coptic_inits(
        added_pieces=added,
        base_tokenizer=base_tok,
        base_embeddings=base_emb,
        ccl_lexicon=CclLexicon(loanwords={}, itacism_index={}, greek_genders={}),
        ccl_lex_cop_grc=[("ϫο", "σπειρω")],
        boh_false_friend_lemmas=ff,
    )
    assert tok_id in inits
    assert torch.allclose(inits[tok_id], base_emb[5])
    sah_id = ext_tok.piece_to_id("\u2581ϫο")
    assert sah_id is not None and sah_id in inits
    assert torch.allclose(inits[sah_id], base_emb[4])
