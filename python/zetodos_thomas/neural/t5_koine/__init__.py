# SPDX-License-Identifier: Apache-2.0
"""Sealed pure-PyTorch pretrained T5 v1.1 (PhilTa + GreTa) Coptic-to-Koine engine."""

from zetodos_thomas.neural.t5_koine.corpus_builder import (
    BitextRecord,
    CopticLemmaRetriever,
    SahidicCanonicalizer,
    TrilingualPhilTaDataset,
    build_semantic_coptic_inits,
    build_trilingual_philta_dataset,
    format_coptic_for_philta,
    format_rag_source,
    restore_greek_casing_and_acute,
)
from zetodos_thomas.neural.t5_koine.decoder import (
    V7_NOISY_CHANNEL_WEIGHTS,
    CrossArchKoineMBRDecoder,
    MultiModePhilTaMBRDecoder,
    PhilTaDecoderAdapter,
    RerankWeights,
    T5KoineDecoder,
    build_greek_forbidden_mask,
    interleave_model_candidates,
    load_v6_ensemble_decoder,
    load_v7_ensemble_decoder,
    resolve_default_v6_model_dirs,
    resolve_default_v7_model_dirs,
    split_glued_greek_words,
)
from zetodos_thomas.neural.t5_koine.model import PhilTaConfig, PhilTaT5Model
from zetodos_thomas.neural.t5_koine.tokenizer import PhilTaTokenizer

__all__ = [
    "V7_NOISY_CHANNEL_WEIGHTS",
    "BitextRecord",
    "CopticLemmaRetriever",
    "CrossArchKoineMBRDecoder",
    "MultiModePhilTaMBRDecoder",
    "PhilTaConfig",
    "PhilTaDecoderAdapter",
    "PhilTaT5Model",
    "PhilTaTokenizer",
    "RerankWeights",
    "SahidicCanonicalizer",
    "T5KoineDecoder",
    "TrilingualPhilTaDataset",
    "build_greek_forbidden_mask",
    "build_semantic_coptic_inits",
    "build_trilingual_philta_dataset",
    "format_coptic_for_philta",
    "format_rag_source",
    "interleave_model_candidates",
    "load_v6_ensemble_decoder",
    "load_v7_ensemble_decoder",
    "resolve_default_v6_model_dirs",
    "resolve_default_v7_model_dirs",
    "restore_greek_casing_and_acute",
    "split_glued_greek_words",
]
