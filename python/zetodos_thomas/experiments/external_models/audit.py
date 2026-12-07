# SPDX-License-Identifier: Apache-2.0
"""Provenance, license, and leakage audit registry for offline external models.

Enforces the strict zero-contamination offline policy:
- Permits ONLY audited permissive-licensed (Apache-2.0 / MIT / CC-BY / CC0)
  classical models (plus our own zero-leakage local model-v5 baseline).
- Unconditionally refuses models trained on:
  - Dilley Gospel of Thomas or DCLP P.Oxy. 1/654/655 fragments
  - Wells Sahidica / NTAEG / Bohairica or UD_Coptic
  - Non-commercial PROIEL / Perseus treebank derivatives
  - GPL-licensed model weights
  - General internet web crawls (CommonCrawl / mC4 / OSCAR / CC-100)
- Explicitly distinguishes NT-blind vs Thomas-blind evaluation: any classical
  Greek model pretrained on Open Greek & Latin (Perseus tlg0031 / First1KGreek
  tlg0527) is tagged ``nt_exposed=True`` and refused for blind NT holdout
  evaluation, while remaining eligible for Thomas-blind Greek fluency scoring
  when its provenance is otherwise clean.
"""

from __future__ import annotations

import importlib.util
import json
import os
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ModelTask(StrEnum):
    """Downstream role requested for an offline model."""

    BLIND_NT_FLUENCY = "blind_nt_fluency"
    THOMAS_FLUENCY = "thomas_fluency"
    SEQ2SEQ_BACKBONE = "seq2seq_backbone"
    SEMANTIC_RETRIEVAL = "semantic_retrieval"


class AuditVerdict(StrEnum):
    """Policy verdict for a model in a specific role."""

    PASS = "PASS"
    CONDITIONAL_PASS = "CONDITIONAL_PASS"
    DISQUALIFY = "DISQUALIFY"


class ExposureStatus(StrEnum):
    """Pretraining exposure status against a benchmark or gated corpus."""

    CLEAN = "clean"
    EXPOSED = "exposed"
    UNVERIFIED_RISK = "unverified_risk"
    PATRISTIC_QUOTES_ONLY = "patristic_quotes_only"


class LeakageProfile(BaseModel):
    """Per-corpus leakage and gated-data provenance profile."""

    model_config = ConfigDict(frozen=True)

    nt_holdout: ExposureStatus
    swete_lxx: ExposureStatus
    poxy_fragments: ExposureStatus
    dilley_thomas: ExposureStatus
    wells_sahidica: ExposureStatus
    ud_coptic: ExposureStatus
    proiel_nc: ExposureStatus
    general_web_crawl: ExposureStatus
    notes: str


class ModelAuditRecord(BaseModel):
    """Immutable provenance, licensing, and leakage audit record for one model."""

    model_config = ConfigDict(frozen=True)

    model_id: str
    aliases: tuple[str, ...] = ()
    display_name: str
    audit_group: str = "primary"
    architecture: str
    param_count_millions: float | None = None
    vocab_size: int | None = None
    languages: tuple[str, ...]
    preserves_polytonic_greek: bool
    license_spdx: str
    license_permissive: bool
    paper_citation: str
    paper_url: str
    model_url: str
    repo_url: str | None = None
    pretraining_corpora: tuple[str, ...]
    leakage: LeakageProfile
    nt_exposed: bool
    thomas_blind: bool
    fluency_verdict: AuditVerdict
    backbone_verdict: AuditVerdict
    permitted_roles: tuple[ModelTask, ...] = ()
    conditions: tuple[str, ...] = ()
    disqualification_reasons: tuple[str, ...] = ()
    rationale: str


class ProvenancePolicyError(ValueError):
    """Raised when a model violates zero-contamination or licensing policy."""


PROVENANCE_REGISTRY: dict[str, ModelAuditRecord] = {
    "local/model-v5-koine-lm": ModelAuditRecord(
        model_id="local/model-v5-koine-lm",
        aliases=("model-v5-koine-lm", "koine-lm"),
        display_name="Local model-v5 6L Koine Causal LM",
        audit_group="local_baseline",
        architecture="6-layer Pre-LN Causal Transformer (d=384, h=6, ffn=1536)",
        param_count_millions=13.7,
        vocab_size=8000,
        languages=("grc-koine",),
        preserves_polytonic_greek=True,
        license_spdx="CC-BY-SA-4.0 (derived weights) / Apache-2.0 (code)",
        license_permissive=True,
        paper_citation=(
            "Zetodos internal zero-leakage baseline (data/mappings/model-v5)"
        ),
        paper_url="https://github.com/zetodos/thomas",
        model_url="file://data/mappings/model-v5/koine-lm.safetensors",
        repo_url="file://python/zetodos_thomas/neural/transformer.py",
        pretraining_corpora=(
            "MorphGNT SBLGNT clean NT train split "
            "(7,782 verses; excludes 41 holdout + 51 dev)",
            "Swete LXX (First1KGreek tlg0527 via nathans/lxx-swete)",
            "Open Apostolic Fathers (NT 5-gram filtered)",
            "First1KGreek pinned Koine prose (Epictetus, Philo of Alexandria)",
        ),
        leakage=LeakageProfile(
            nt_holdout=ExposureStatus.CLEAN,
            swete_lxx=ExposureStatus.EXPOSED,
            poxy_fragments=ExposureStatus.CLEAN,
            dilley_thomas=ExposureStatus.CLEAN,
            wells_sahidica=ExposureStatus.CLEAN,
            ud_coptic=ExposureStatus.CLEAN,
            proiel_nc=ExposureStatus.CLEAN,
            general_web_crawl=ExposureStatus.CLEAN,
            notes=(
                "Trained from scratch strictly on allowlisted zero-leakage corpora; "
                "all 41 NT holdout and 51 NT dev verses, Dilley Thomas, and DCLP "
                "P.Oxy. fragments are cryptographically excluded."
            ),
        ),
        nt_exposed=False,
        thomas_blind=True,
        fluency_verdict=AuditVerdict.PASS,
        backbone_verdict=AuditVerdict.DISQUALIFY,
        permitted_roles=(ModelTask.BLIND_NT_FLUENCY, ModelTask.THOMAS_FLUENCY),
        conditions=(),
        disqualification_reasons=(
            "Decoder-only causal LM (not a seq2seq encoder-decoder backbone).",
        ),
        rationale=(
            "Gold-standard zero-leakage baseline for BOTH blind NT holdout and "
            "Thomas-blind Greek fluency scoring."
        ),
    ),
    "bowphs/PhilTa": ModelAuditRecord(
        model_id="bowphs/PhilTa",
        aliases=("PhilTa", "bowphs/philta"),
        display_name="PhilTa (Heidelberg Classical Trilingual T5-base)",
        audit_group="primary",
        architecture="T5-base encoder-decoder (SentencePiece)",
        param_count_millions=298.0,
        vocab_size=64103,
        languages=("grc", "la", "en"),
        preserves_polytonic_greek=True,
        license_spdx="Apache-2.0",
        license_permissive=True,
        paper_citation=(
            "Riemenschneider & Frank (ACL 2023), Exploring Large Language Models "
            "for Classical Philology, 2023.acl-long.846 (arXiv:2305.13698)"
        ),
        paper_url="https://aclanthology.org/2023.acl-long.846/",
        model_url="https://huggingface.co/bowphs/PhilTa",
        repo_url="https://github.com/Heidelberg-NLP/ancient-language-models",
        pretraining_corpora=(
            "Open Greek & Latin Project (~30.0M Greek tokens: "
            "PerseusDL/canonical-greekLit + OpenGreekAndLatin/First1KGreek)",
            "CLARIN Greek Medieval Texts (~3.3M Greek tokens)",
            "Patrologia Graeca (~28.5M Greek tokens)",
            "Corpus Corporum (~167.5M Latin tokens)",
            "Perseus English classical translations & Project Gutenberg "
            "classical texts (~15.7M English tokens)",
        ),
        leakage=LeakageProfile(
            nt_holdout=ExposureStatus.EXPOSED,
            swete_lxx=ExposureStatus.EXPOSED,
            poxy_fragments=ExposureStatus.PATRISTIC_QUOTES_ONLY,
            dilley_thomas=ExposureStatus.CLEAN,
            wells_sahidica=ExposureStatus.CLEAN,
            ud_coptic=ExposureStatus.CLEAN,
            proiel_nc=ExposureStatus.CLEAN,
            general_web_crawl=ExposureStatus.CLEAN,
            notes=(
                "EXPOSED to Greek NT via Perseus canonical-greekLit (tlg0031 "
                "Westcott-Hort) and Swete LXX via First1KGreek (tlg0527). Unlike "
                "GreTa, PhilTa's HF card excludes Internet Archive OCR scans, "
                "leaving zero DCLP P.Oxy. 1/654/655 papyri and zero Coptic; only "
                "1-2 indirect patristic citations (e.g. Clement Stromata parallel "
                "to Logion 2) occur in Patrologia Graeca. PROIEL was used only as "
                "a downstream eval benchmark, not in pretraining."
            ),
        ),
        nt_exposed=True,
        thomas_blind=True,
        fluency_verdict=AuditVerdict.PASS,
        backbone_verdict=AuditVerdict.CONDITIONAL_PASS,
        permitted_roles=(ModelTask.THOMAS_FLUENCY, ModelTask.SEQ2SEQ_BACKBONE),
        conditions=(
            "Must NEVER be used to claim blind NT holdout improvement "
            "(nt_exposed=True).",
            "For Phase 8 seq2seq fine-tuning, extend or adapt tokenizer for "
            "Sahidic Coptic (or feed Greekified+morpheme source) and report NT "
            "holdout strictly as in-distribution Greek transfer.",
            "Document minor Patrologia Graeca patristic quotation caveat "
            "(e.g. Clement Stromata).",
        ),
        disqualification_reasons=(),
        rationale=(
            "Cleanest and strongest external classical model in the audit: Apache-2.0, "
            "born-digital classical corpora without IA OCR sweep, preserves full "
            "polytonic Greek diacritics, zero Coptic/Sahidica/PROIEL contamination, "
            "Thomas-blind for Greek fluency scoring, and top candidate for Phase 8 "
            "seq2seq fine-tuning."
        ),
    ),
    "bowphs/GreTa": ModelAuditRecord(
        model_id="bowphs/GreTa",
        aliases=("GreTa", "Gr\u03b5Ta", "bowphs/greta"),
        display_name="GreTa (Heidelberg Ancient Greek T5-base)",
        audit_group="primary",
        architecture="T5-base encoder-decoder (SentencePiece)",
        param_count_millions=223.0,
        vocab_size=32128,
        languages=("grc",),
        preserves_polytonic_greek=True,
        license_spdx="Apache-2.0",
        license_permissive=True,
        paper_citation=(
            "Riemenschneider & Frank (ACL 2023), Exploring Large Language Models "
            "for Classical Philology, 2023.acl-long.846 (arXiv:2305.13698)"
        ),
        paper_url="https://aclanthology.org/2023.acl-long.846/",
        model_url="https://huggingface.co/bowphs/GreTa",
        repo_url="https://github.com/Heidelberg-NLP/ancient-language-models",
        pretraining_corpora=(
            "Stage 1: bowphs/internet_archive_filtered (~123.3M tokens of "
            "filtered Internet Archive OCR scans of pre-modern Greek editions)",
            "Stage 2: Open Greek & Latin Project (~30.0M tokens: "
            "PerseusDL/canonical-greekLit + First1KGreek)",
            "Stage 2: CLARIN Greek Medieval Texts (~3.3M tokens)",
            "Stage 2: Patrologia Graeca (~28.5M tokens)",
        ),
        leakage=LeakageProfile(
            nt_holdout=ExposureStatus.EXPOSED,
            swete_lxx=ExposureStatus.EXPOSED,
            poxy_fragments=ExposureStatus.UNVERIFIED_RISK,
            dilley_thomas=ExposureStatus.CLEAN,
            wells_sahidica=ExposureStatus.CLEAN,
            ud_coptic=ExposureStatus.CLEAN,
            proiel_nc=ExposureStatus.CLEAN,
            general_web_crawl=ExposureStatus.CLEAN,
            notes=(
                "EXPOSED to Greek NT (Perseus tlg0031, Patrologia Graeca, IA OCR) "
                "and Swete LXX (First1KGreek tlg0527). Although Perseus and "
                "First1KGreek do not contain Gospel of Thomas / P.Oxy. 1/654/655 "
                "(tlg2038 is Acts of Thomas), Stage 1 bowphs/internet_archive_filtered "
                "scraped 19th/early-20th-c. Internet Archive Greek OCR books, which "
                "could include Grenfell & Hunt 1897 Logia Iesou or Oxyrhynchus Papyri "
                "Vols. I (1898) / IV (1904) unless explicitly audited absent. Zero "
                "Coptic, zero Sahidica, zero PROIEL in pretraining."
            ),
        ),
        nt_exposed=True,
        thomas_blind=True,
        fluency_verdict=AuditVerdict.CONDITIONAL_PASS,
        backbone_verdict=AuditVerdict.CONDITIONAL_PASS,
        permitted_roles=(ModelTask.THOMAS_FLUENCY, ModelTask.SEQ2SEQ_BACKBONE),
        conditions=(
            "Verify bowphs/internet_archive_filtered excludes Grenfell & Hunt "
            "(1897/1898/1904) P.Oxy. 1/654/655 OCR scans before claiming strict "
            "Thomas/P.Oxy. blindness.",
            "Must NEVER be used to claim blind NT holdout improvement "
            "(nt_exposed=True).",
            "Prefer bowphs/PhilTa when avoiding IA-OCR provenance ambiguity.",
        ),
        disqualification_reasons=(),
        rationale=(
            "Strong Apache-2.0 monolingual polytonic Ancient Greek T5-base (223M), "
            "but strictly NT-exposed (not NT-blind) and carries an unverified "
            "Internet Archive OCR caveat for early Grenfell & Hunt Oxyrhynchus "
            "volumes; gated as CONDITIONAL_PASS behind PhilTa."
        ),
    ),
    "pranaydeeps/Ancient-Greek-BERT": ModelAuditRecord(
        model_id="pranaydeeps/Ancient-Greek-BERT",
        aliases=("Ancient-Greek-BERT", "pranaydeeps/ancient-greek-bert"),
        display_name="Ancient-Greek-BERT (Singh et al. 2021)",
        audit_group="primary",
        architecture="BERT-base encoder-only MLM (12L, 768d, uncased/de-accented)",
        param_count_millions=113.0,
        vocab_size=35000,
        languages=("el", "grc"),
        preserves_polytonic_greek=False,
        license_spdx="GPL-3.0 (repo) + CC-BY-NC-SA upstream (PROIEL)",
        license_permissive=False,
        paper_citation=(
            "Singh, Rutten & Lefever (LaTeCH-CLfL 2021), A Pilot Study for BERT "
            "Language Modelling and Morphological Analysis for Ancient and Medieval "
            "Greek, 2021.latechclfl-1.15"
        ),
        paper_url="https://aclanthology.org/2021.latechclfl-1.15/",
        model_url="https://huggingface.co/pranaydeeps/Ancient-Greek-BERT",
        repo_url="https://github.com/pranaydeeps/AncientGreekBERT",
        pretraining_corpora=(
            "Initialized from nlpaueb/bert-base-greek-uncased-v1 "
            "(Modern Greek Wikipedia + Europarl + OSCAR CommonCrawl)",
            "First1KGreek Project",
            "Perseus Digital Library",
            "PROIEL Treebank (CC-BY-NC-SA; includes Greek New Testament)",
            "Gorman's Dependency Treebank",
        ),
        leakage=LeakageProfile(
            nt_holdout=ExposureStatus.EXPOSED,
            swete_lxx=ExposureStatus.EXPOSED,
            poxy_fragments=ExposureStatus.UNVERIFIED_RISK,
            dilley_thomas=ExposureStatus.CLEAN,
            wells_sahidica=ExposureStatus.CLEAN,
            ud_coptic=ExposureStatus.CLEAN,
            proiel_nc=ExposureStatus.EXPOSED,
            general_web_crawl=ExposureStatus.EXPOSED,
            notes=(
                "Directly trained on PROIEL Treebank (CC-BY-NC-SA and contains the "
                "Greek NT), Perseus (tlg0031), and First1KGreek (tlg0527); also "
                "initialized from AUEB Modern Greek BERT pretrained on OSCAR "
                "(CommonCrawl general web) and Greek Wikipedia. Strips all Greek "
                "polytonic diacritics and lowercases."
            ),
        ),
        nt_exposed=True,
        thomas_blind=False,
        fluency_verdict=AuditVerdict.DISQUALIFY,
        backbone_verdict=AuditVerdict.DISQUALIFY,
        permitted_roles=(),
        conditions=(),
        disqualification_reasons=(
            "GPL-3.0 repository license (not Apache-2.0/MIT/CC-BY).",
            "Trained on NC-licensed PROIEL Treebank (which also contains Greek NT).",
            "Initialized from AUEB GreekBERT pretrained on OSCAR CommonCrawl "
            "general web.",
            "De-accentuates/lowercases Greek, destroying polytonic fluency signals.",
        ),
        rationale=(
            "Unconditionally disqualified on four independent grounds: GPL-3.0 "
            "license, NC-licensed PROIEL contamination, OSCAR web-crawl "
            "initialization, and loss of polytonic Greek diacritics."
        ),
    ),
    "bowphs/SPhilBerta": ModelAuditRecord(
        model_id="bowphs/SPhilBerta",
        aliases=("SPhilBerta", "SPhilBERTa", "bowphs/sphilberta"),
        display_name="SPhilBERTa (Heidelberg Classical Sentence Transformer)",
        audit_group="primary",
        architecture="Sentence-Transformer Bi-Encoder (RoBERTa-base / PhilBerta)",
        param_count_millions=125.0,
        vocab_size=64000,
        languages=("grc", "la", "en"),
        preserves_polytonic_greek=True,
        license_spdx="Apache-2.0",
        license_permissive=True,
        paper_citation=(
            "Riemenschneider & Frank (2023), Graecia capta ferum victorem cepit: "
            "Detecting Latin Allusions to Ancient Greek Literature (built on "
            "PhilBerta from ACL 2023, 2023.acl-long.846)"
        ),
        paper_url="https://arxiv.org/abs/2305.13698",
        model_url="https://huggingface.co/bowphs/SPhilBerta",
        repo_url="https://github.com/Heidelberg-NLP/ancient-language-models",
        pretraining_corpora=(
            "Base encoder bowphs/PhilBerta: Open Greek & Latin, CLARIN Greek "
            "Medieval Texts, Patrologia Graeca, Corpus Corporum, Project Gutenberg",
            "Multilingual knowledge distillation (Reimers & Gurevych 2020) on "
            "aligned Greek-Latin-English classical translations using a "
            "multilingual sentence-transformer teacher",
        ),
        leakage=LeakageProfile(
            nt_holdout=ExposureStatus.EXPOSED,
            swete_lxx=ExposureStatus.EXPOSED,
            poxy_fragments=ExposureStatus.PATRISTIC_QUOTES_ONLY,
            dilley_thomas=ExposureStatus.CLEAN,
            wells_sahidica=ExposureStatus.CLEAN,
            ud_coptic=ExposureStatus.CLEAN,
            proiel_nc=ExposureStatus.CLEAN,
            general_web_crawl=ExposureStatus.UNVERIFIED_RISK,
            notes=(
                "Inherits PhilBerta NT/LXX exposure (Perseus tlg0031, First1KGreek "
                "tlg0527); zero Coptic, zero Sahidica, zero PROIEL. Distillation "
                "teacher is a general multilingual sentence transformer (indirect "
                "English/web representation transfer). Bi-encoder has NO LM head "
                "and therefore cannot compute token fluency or pseudo-perplexity."
            ),
        ),
        nt_exposed=True,
        thomas_blind=True,
        fluency_verdict=AuditVerdict.DISQUALIFY,
        backbone_verdict=AuditVerdict.DISQUALIFY,
        permitted_roles=(ModelTask.SEMANTIC_RETRIEVAL,),
        conditions=(
            "Restricted strictly to auxiliary Greek-Greek or Greek-English "
            "semantic similarity / allusion retrieval (never fluency scoring "
            "or blind NT eval).",
        ),
        disqualification_reasons=(
            "Sentence bi-encoder without an LM head: cannot score Greek token "
            "fluency/perplexity.",
            "Encoder-only embedder: unsuitable as a seq2seq generation backbone "
            "(use bowphs/PhilTa instead).",
        ),
        rationale=(
            "Apache-2.0 classical sentence embedder useful only for cross-lingual "
            "Greek-Latin-English semantic retrieval, not for Greek fluency scoring "
            "or seq2seq Coptic-to-Greek fine-tuning."
        ),
    ),
    "cis-lmu/glot500-base": ModelAuditRecord(
        model_id="cis-lmu/glot500-base",
        aliases=("glot500-base", "Glot500-m", "cis-lmu/Glot500"),
        display_name="Glot500-m (cis-lmu/glot500-base, 511 languages)",
        audit_group="primary",
        architecture="XLM-RoBERTa-base encoder-only MLM (extended 401k vocab)",
        param_count_millions=395.0,
        vocab_size=401145,
        languages=("511 languages including cop_Copt, grc_Grek, ell_Grek",),
        preserves_polytonic_greek=True,
        license_spdx="Apache-2.0 (weights); Glot500-c corpus gated/mixed-license",
        license_permissive=True,
        paper_citation=(
            "ImaniGooghari et al. (ACL 2023), Glot500: Scaling Multilingual "
            "Corpora and Language Models to 500 Languages, 2023.acl-long.61 "
            "(arXiv:2305.12182)"
        ),
        paper_url="https://aclanthology.org/2023.acl-long.61/",
        model_url="https://huggingface.co/cis-lmu/glot500-base",
        repo_url="https://github.com/cisnlp/Glot500",
        pretraining_corpora=(
            "Initialized from xlm-roberta-base "
            "(2.5 TB CommonCrawl CC-100 across 100 languages)",
            "Continued MLM pretraining on Glot500-c (~610 GB across 511 languages)",
            "Low-resource cop_Copt and grc_Grek slices draw on Parallel Bible "
            "Corpus (PBC / eBible, including Wells Sahidica & Bohairic Coptic "
            "NT + Greek NT), Wikipedia, and web scrapes",
        ),
        leakage=LeakageProfile(
            nt_holdout=ExposureStatus.EXPOSED,
            swete_lxx=ExposureStatus.UNVERIFIED_RISK,
            poxy_fragments=ExposureStatus.UNVERIFIED_RISK,
            dilley_thomas=ExposureStatus.UNVERIFIED_RISK,
            wells_sahidica=ExposureStatus.EXPOSED,
            ud_coptic=ExposureStatus.UNVERIFIED_RISK,
            proiel_nc=ExposureStatus.CLEAN,
            general_web_crawl=ExposureStatus.EXPOSED,
            notes=(
                "Initialized from XLM-R trained on 2.5 TB CC-100 general internet "
                "crawl and continued on Glot500-c where cop_Copt relies heavily on "
                "Parallel Bible Corpus / eBible (Wells Sahidica & Bohairic Coptic "
                "NT) plus Greek NT Bible texts and web scrapes. Also suffers severe "
                "511-language capacity dilution and lacks a seq2seq decoder."
            ),
        ),
        nt_exposed=True,
        thomas_blind=False,
        fluency_verdict=AuditVerdict.DISQUALIFY,
        backbone_verdict=AuditVerdict.DISQUALIFY,
        permitted_roles=(),
        conditions=(),
        disqualification_reasons=(
            "Initialized from XLM-RoBERTa-base pretrained on 2.5 TB CC-100 "
            "general web crawl.",
            "Glot500-c cop_Copt slice includes Parallel Bible Corpus / eBible "
            "(Wells Sahidica / Bohairic NT contamination) and Greek NT.",
            "Encoder-only MLM with 401k vocab diluted across 511 languages.",
        ),
        rationale=(
            "Disqualified despite Apache-2.0 weights because of CC-100 general web "
            "initialization, PBC/eBible Wells Sahidica and Greek NT contamination "
            "in cop_Copt/grc_Grek, and poor suitability for Koine Greek fluency."
        ),
    ),
    "UBC-NLP/CopticMT": ModelAuditRecord(
        model_id="UBC-NLP/CopticMT",
        aliases=("UBC-NLP/copticmt", "CopticMT", "copticmt"),
        display_name="UBC-NLP CopticMT (From Nile Sands to Digital Hands)",
        audit_group="primary",
        architecture="Fine-tuned mT5 / M2M100 Seq2Seq NMT (Coptic <-> English/Arabic)",
        param_count_millions=580.0,
        vocab_size=250112,
        languages=("cop", "en", "ar"),
        preserves_polytonic_greek=False,
        license_spdx=(
            "Research repo (UBC-NLP/copticmt); underlying Coptic SCRIPTORIUM "
            "includes restricted Sahidica NT source terms"
        ),
        license_permissive=False,
        paper_citation=(
            "Saeed, Mohamed, Mohamed, Shehata & Abdul-Mageed (ArabicNLP 2024 / "
            "ACL 2024), From Nile Sands to Digital Hands: Machine Translation of "
            "Coptic Texts, 2024.arabicnlp-1.25"
        ),
        paper_url="https://aclanthology.org/2024.arabicnlp-1.25/",
        model_url="https://huggingface.co/UBC-NLP",
        repo_url="https://github.com/UBC-NLP/copticmt",
        pretraining_corpora=(
            "Base models: google/mt5 (mC4 general web crawl) and "
            "facebook/m2m100 (CCMatrix/web crawl)",
            "Fine-tuning parallel corpus CoPARA (>24,000 Coptic-English & "
            ">8,000 Coptic-Arabic sentences): 'more than 120 Biblical texts, "
            "aggregating over 950 chapters' + hagiographies/Shenoute harvested "
            "from Coptic SCRIPTORIUM (which hosts Wells Sahidica NT and Dilley "
            "Gospel of Thomas)",
        ),
        leakage=LeakageProfile(
            nt_holdout=ExposureStatus.EXPOSED,
            swete_lxx=ExposureStatus.CLEAN,
            poxy_fragments=ExposureStatus.CLEAN,
            dilley_thomas=ExposureStatus.EXPOSED,
            wells_sahidica=ExposureStatus.EXPOSED,
            ud_coptic=ExposureStatus.EXPOSED,
            proiel_nc=ExposureStatus.CLEAN,
            general_web_crawl=ExposureStatus.EXPOSED,
            notes=(
                "CRITICAL CONTAMINATION: Saeed et al. (ArabicNLP 2024) built their "
                ">24,000 Coptic-English corpus directly from Coptic SCRIPTORIUM's "
                "120+ Biblical texts (>950 chapters) and literary corpora. Coptic "
                "SCRIPTORIUM's Sahidic NT IS J. Warren Wells's Sahidica (explicitly "
                "excluded by project policy and containing all 41 NT holdout + 51 "
                "NT dev verses), and Coptic SCRIPTORIUM's parallel English-aligned "
                "corpora include Paul Dilley's Gospel of Thomas and UD_Coptic texts "
                "without holding out our evaluation splits. Furthermore, it fine-tunes "
                "mT5/M2M100 (general web crawl) and does NOT model Ancient/Koine Greek."
            ),
        ),
        nt_exposed=True,
        thomas_blind=False,
        fluency_verdict=AuditVerdict.DISQUALIFY,
        backbone_verdict=AuditVerdict.DISQUALIFY,
        permitted_roles=(),
        conditions=(),
        disqualification_reasons=(
            "CONFIRMED Wells Sahidica NT contamination via Coptic SCRIPTORIUM "
            "biblical scrape (>120 Biblical texts, >950 chapters), leaking NT "
            "holdout and gated Sahidica text.",
            "Coptic SCRIPTORIUM parallel scrape exposes Dilley Gospel of Thomas "
            "and UD_Coptic corpora.",
            "Built on mT5 (mC4 general internet crawl) / M2M100 backbones.",
            "Targets Coptic <-> English/Arabic only; has zero Ancient/Koine "
            "Greek modeling capability.",
        ),
        rationale=(
            "HARD DISQUALIFY across all roles: confirmed Wells Sahidica NT and "
            "Coptic SCRIPTORIUM (Dilley Thomas / UD_Coptic) contamination, "
            "general-web mT5/M2M100 base, and no Greek capability."
        ),
    ),
    # --- Additional audited open classical / multilingual / Coptic models ---
    "bowphs/PhilBerta": ModelAuditRecord(
        model_id="bowphs/PhilBerta",
        aliases=("PhilBerta", "PhilBERTa", "bowphs/philberta"),
        display_name="PhilBERTa (Heidelberg Classical Trilingual RoBERTa-base)",
        audit_group="additional",
        architecture="RoBERTa-base encoder-only MLM (12L, 768d, 64k BPE)",
        param_count_millions=125.0,
        vocab_size=64000,
        languages=("grc", "la", "en"),
        preserves_polytonic_greek=True,
        license_spdx="Apache-2.0",
        license_permissive=True,
        paper_citation=(
            "Riemenschneider & Frank (ACL 2023), Exploring Large Language Models "
            "for Classical Philology, 2023.acl-long.846 (arXiv:2305.13698)"
        ),
        paper_url="https://aclanthology.org/2023.acl-long.846/",
        model_url="https://huggingface.co/bowphs/PhilBerta",
        repo_url="https://github.com/Heidelberg-NLP/ancient-language-models",
        pretraining_corpora=(
            "Open Greek & Latin Project (~30.0M Greek tokens)",
            "CLARIN Greek Medieval Texts (~3.3M Greek tokens)",
            "Patrologia Graeca (~28.5M Greek tokens)",
            "Corpus Corporum (~167.5M Latin tokens)",
            "Perseus English classical translations & Project Gutenberg "
            "classical texts",
        ),
        leakage=LeakageProfile(
            nt_holdout=ExposureStatus.EXPOSED,
            swete_lxx=ExposureStatus.EXPOSED,
            poxy_fragments=ExposureStatus.PATRISTIC_QUOTES_ONLY,
            dilley_thomas=ExposureStatus.CLEAN,
            wells_sahidica=ExposureStatus.CLEAN,
            ud_coptic=ExposureStatus.CLEAN,
            proiel_nc=ExposureStatus.CLEAN,
            general_web_crawl=ExposureStatus.CLEAN,
            notes=(
                "Same born-digital classical provenance as bowphs/PhilTa: NT/LXX "
                "exposed via Open Greek & Latin, no IA OCR sweep, zero Coptic or "
                "PROIEL. Supports token-by-token MLM pseudo-LL scoring "
                "(Salazar et al.)."
            ),
        ),
        nt_exposed=True,
        thomas_blind=True,
        fluency_verdict=AuditVerdict.PASS,
        backbone_verdict=AuditVerdict.DISQUALIFY,
        permitted_roles=(ModelTask.THOMAS_FLUENCY,),
        conditions=(
            "Must NEVER be used to claim blind NT holdout improvement "
            "(nt_exposed=True).",
        ),
        disqualification_reasons=(
            "Encoder-only MLM: cannot serve as a seq2seq generation backbone "
            "(use bowphs/PhilTa).",
        ),
        rationale=(
            "Clean Apache-2.0 Thomas-blind MLM scorer option alongside PhilTa, "
            "though PhilTa is preferred because one model covers both span-PPL "
            "scoring and Phase 8 seq2seq fine-tuning."
        ),
    ),
    "bowphs/GreBerta": ModelAuditRecord(
        model_id="bowphs/GreBerta",
        aliases=("GreBerta", "Gr\u03b5Berta", "bowphs/greberta"),
        display_name="GreBERTa (Heidelberg Ancient Greek RoBERTa-base)",
        audit_group="additional",
        architecture="RoBERTa-base encoder-only MLM (12L, 768d, 64k BPE)",
        param_count_millions=125.0,
        vocab_size=64000,
        languages=("grc",),
        preserves_polytonic_greek=True,
        license_spdx="Apache-2.0",
        license_permissive=True,
        paper_citation=(
            "Riemenschneider & Frank (ACL 2023), Exploring Large Language Models "
            "for Classical Philology, 2023.acl-long.846 (arXiv:2305.13698)"
        ),
        paper_url="https://aclanthology.org/2023.acl-long.846/",
        model_url="https://huggingface.co/bowphs/GreBerta",
        repo_url="https://github.com/Heidelberg-NLP/ancient-language-models",
        pretraining_corpora=(
            "bowphs/internet_archive_filtered (~123.3M tokens Ancient Greek "
            "OCR up to 1453)",
            "Open Greek & Latin Project, CLARIN Greek Medieval Texts, "
            "Patrologia Graeca",
        ),
        leakage=LeakageProfile(
            nt_holdout=ExposureStatus.EXPOSED,
            swete_lxx=ExposureStatus.EXPOSED,
            poxy_fragments=ExposureStatus.UNVERIFIED_RISK,
            dilley_thomas=ExposureStatus.CLEAN,
            wells_sahidica=ExposureStatus.CLEAN,
            ud_coptic=ExposureStatus.CLEAN,
            proiel_nc=ExposureStatus.CLEAN,
            general_web_crawl=ExposureStatus.CLEAN,
            notes=(
                "Same IA-OCR P.Oxy. caveat and NT/LXX exposure as bowphs/GreTa; "
                "encoder-only MLM."
            ),
        ),
        nt_exposed=True,
        thomas_blind=True,
        fluency_verdict=AuditVerdict.CONDITIONAL_PASS,
        backbone_verdict=AuditVerdict.DISQUALIFY,
        permitted_roles=(ModelTask.THOMAS_FLUENCY,),
        conditions=(
            "Verify bowphs/internet_archive_filtered excludes Grenfell & Hunt "
            "P.Oxy. 1/654/655 OCR scans.",
            "Must NEVER be used to claim blind NT holdout improvement "
            "(nt_exposed=True).",
        ),
        disqualification_reasons=(
            "Encoder-only MLM: cannot serve as a seq2seq backbone.",
        ),
        rationale=(
            "Apache-2.0 monolingual Ancient Greek MLM scorer, gated behind PhilTa "
            "and PhilBerta due to the IA-OCR provenance caveat."
        ),
    ),
    "google/byt5-base": ModelAuditRecord(
        model_id="google/byt5-base",
        aliases=("byt5-base", "google/byt5-small"),
        display_name="ByT5-base (Google Token-Free UTF-8 Byte Seq2Seq)",
        audit_group="additional",
        architecture="Token-free UTF-8 byte-level T5 encoder-decoder",
        param_count_millions=582.0,
        vocab_size=384,
        languages=("101 mC4 languages (script-agnostic UTF-8 bytes)",),
        preserves_polytonic_greek=True,
        license_spdx="Apache-2.0",
        license_permissive=True,
        paper_citation=(
            "Xue et al. (TACL 2022), ByT5: Towards a Token-Free Future with "
            "Pre-trained Byte-to-Byte Models, arXiv:2105.13626"
        ),
        paper_url="https://arxiv.org/abs/2105.13626",
        model_url="https://huggingface.co/google/byt5-base",
        repo_url="https://github.com/google-research/byt5",
        pretraining_corpora=(
            "mC4 (Multilingual Colossal Clean Crawled Corpus, 101 languages "
            "from CommonCrawl)",
        ),
        leakage=LeakageProfile(
            nt_holdout=ExposureStatus.EXPOSED,
            swete_lxx=ExposureStatus.UNVERIFIED_RISK,
            poxy_fragments=ExposureStatus.UNVERIFIED_RISK,
            dilley_thomas=ExposureStatus.UNVERIFIED_RISK,
            wells_sahidica=ExposureStatus.UNVERIFIED_RISK,
            ud_coptic=ExposureStatus.UNVERIFIED_RISK,
            proiel_nc=ExposureStatus.CLEAN,
            general_web_crawl=ExposureStatus.EXPOSED,
            notes=(
                "Pretrained on CommonCrawl mC4 (general internet crawl, which "
                "contains public web pages hosting Greek NT, Gospel of Thomas, "
                "and Coptic SCRIPTORIUM excerpts). Although its byte-level "
                "architecture is attractive for Coptic+Greek orthography, mC4 "
                "violates our strict exclusion of general internet-trained models "
                "and is weak zero-shot on polytonic Koine Greek fluency."
            ),
        ),
        nt_exposed=True,
        thomas_blind=False,
        fluency_verdict=AuditVerdict.DISQUALIFY,
        backbone_verdict=AuditVerdict.DISQUALIFY,
        permitted_roles=(),
        conditions=(),
        disqualification_reasons=(
            "Pretrained on mC4 (CommonCrawl general internet web crawl), "
            "violating the strict zero-contamination offline classical-only policy.",
            "Modern web mC4 distribution is unsuitable for zero-retrain Koine "
            "Greek fluency scoring.",
        ),
        rationale=(
            "Disqualified under our strict non-web-crawl policy despite Apache-2.0 "
            "and script-agnostic UTF-8 byte modeling; only a from-scratch byte-T5 "
            "trained on our clean corpora would satisfy zero-contamination."
        ),
    ),
    "google/mt5-base": ModelAuditRecord(
        model_id="google/mt5-base",
        aliases=("mt5-base",),
        display_name="mT5-base (Google Multilingual T5)",
        audit_group="additional",
        architecture="T5-base multilingual encoder-decoder (250k SentencePiece)",
        param_count_millions=580.0,
        vocab_size=250112,
        languages=("101 modern mC4 languages (no Coptic, no Ancient Greek)",),
        preserves_polytonic_greek=False,
        license_spdx="Apache-2.0",
        license_permissive=True,
        paper_citation=(
            "Xue et al. (NAACL 2021), mT5: A Massively Multilingual Pre-trained "
            "Text-to-Text Transformer, 2021.naacl-main.41"
        ),
        paper_url="https://aclanthology.org/2021.naacl-main.41/",
        model_url="https://huggingface.co/google/mt5-base",
        repo_url="https://github.com/google-research/multilingual-t5",
        pretraining_corpora=(
            "mC4 (Multilingual Colossal Clean Crawled Corpus from CommonCrawl)",
        ),
        leakage=LeakageProfile(
            nt_holdout=ExposureStatus.EXPOSED,
            swete_lxx=ExposureStatus.UNVERIFIED_RISK,
            poxy_fragments=ExposureStatus.UNVERIFIED_RISK,
            dilley_thomas=ExposureStatus.UNVERIFIED_RISK,
            wells_sahidica=ExposureStatus.UNVERIFIED_RISK,
            ud_coptic=ExposureStatus.UNVERIFIED_RISK,
            proiel_nc=ExposureStatus.CLEAN,
            general_web_crawl=ExposureStatus.EXPOSED,
            notes=(
                "Pretrained on CommonCrawl mC4 general web crawl and lacks native "
                "Coptic or polytonic Ancient Greek SentencePiece coverage."
            ),
        ),
        nt_exposed=True,
        thomas_blind=False,
        fluency_verdict=AuditVerdict.DISQUALIFY,
        backbone_verdict=AuditVerdict.DISQUALIFY,
        permitted_roles=(),
        conditions=(),
        disqualification_reasons=(
            "Pretrained on mC4 general internet crawl.",
            "Severe OOV/UNK degradation on Sahidic Coptic and polytonic Ancient Greek.",
        ),
        rationale=(
            "Disqualified: general internet mC4 contamination plus poor Coptic "
            "and polytonic Ancient Greek subword coverage."
        ),
    ),
    "princeton-logion/logion-bert-base": ModelAuditRecord(
        model_id="princeton-logion/logion-bert-base",
        aliases=("cabrooks/LOGION-base", "cabrooks/LOGION-50k_wordpiece", "Logion"),
        display_name="Logion (Princeton Premodern Greek BERT)",
        audit_group="additional",
        architecture="BERT-base encoder-only MLM (50k WordPiece)",
        param_count_millions=110.0,
        vocab_size=50000,
        languages=("grc",),
        preserves_polytonic_greek=True,
        license_spdx=(
            "MIT (checkpoints); inherits upstream Ancient-Greek-BERT/PROIEL lineage"
        ),
        license_permissive=False,
        paper_citation=(
            "Cowen-Breen, Brooks, Haubold & Graziosi (2023), Logion: Machine "
            "Learning for Greek Philology, arXiv:2305.01099"
        ),
        paper_url="https://arxiv.org/abs/2305.01099",
        model_url="https://huggingface.co/princeton-logion/logion-bert-base",
        repo_url="https://github.com/princeton-logion",
        pretraining_corpora=(
            "Early checkpoints initialized from pranaydeeps/Ancient-Greek-BERT "
            "(AUEB OSCAR web crawl + PROIEL NC + Perseus + First1KGreek)",
            "Continued pretraining on >70M words of premodern Greek "
            "(Perseus, First1KGreek, Patristic/Byzantine corpora, treebanks)",
        ),
        leakage=LeakageProfile(
            nt_holdout=ExposureStatus.EXPOSED,
            swete_lxx=ExposureStatus.EXPOSED,
            poxy_fragments=ExposureStatus.UNVERIFIED_RISK,
            dilley_thomas=ExposureStatus.CLEAN,
            wells_sahidica=ExposureStatus.CLEAN,
            ud_coptic=ExposureStatus.CLEAN,
            proiel_nc=ExposureStatus.EXPOSED,
            general_web_crawl=ExposureStatus.EXPOSED,
            notes=(
                "Logion-base initializes from pranaydeeps/Ancient-Greek-BERT, "
                "inheriting GPL-3.0/PROIEL-NC/OSCAR lineage and Greek NT/LXX "
                "exposure; full 70M-word premodern corpus composition is not "
                "verified free of papyrological editions or proprietary TLG overlap."
            ),
        ),
        nt_exposed=True,
        thomas_blind=False,
        fluency_verdict=AuditVerdict.DISQUALIFY,
        backbone_verdict=AuditVerdict.DISQUALIFY,
        permitted_roles=(),
        conditions=(),
        disqualification_reasons=(
            "Upstream initialization from pranaydeeps/Ancient-Greek-BERT "
            "(GPL-3.0, NC-licensed PROIEL, AUEB OSCAR web crawl).",
            "Exposed to Greek NT and Swete LXX; unverified papyrus/corpus "
            "boundaries in 70M-word scrape.",
            "Encoder-only MLM (not a seq2seq backbone).",
        ),
        rationale=(
            "Disqualified because of upstream Ancient-Greek-BERT (PROIEL NC + "
            "OSCAR web crawl) contamination and opaque 70M-word corpus provenance; "
            "prefer bowphs/PhilTa or bowphs/PhilBerta."
        ),
    ),
    "chcaa/grc_odycy_joint_trf": ModelAuditRecord(
        model_id="chcaa/grc_odycy_joint_trf",
        aliases=("odyCy", "ODySSEy", "grc_odycy_joint_trf"),
        display_name="odyCy (CHCA Ancient Greek spaCy Transformer Pipeline)",
        audit_group="additional",
        architecture="spaCy joint transformer POS/morph/dependency parser",
        param_count_millions=125.0,
        vocab_size=None,
        languages=("grc",),
        preserves_polytonic_greek=True,
        license_spdx=("MIT (package); trained on CC-BY-NC-SA UD_Ancient_Greek-PROIEL"),
        license_permissive=False,
        paper_citation=(
            "Kardos et al. (2023), odyCy: A general-purpose NLP pipeline for "
            "Ancient Greek, Center for Humanities Computing Aarhus"
        ),
        paper_url="https://huggingface.co/chcaa/grc_odycy_joint_trf",
        model_url="https://huggingface.co/chcaa/grc_odycy_joint_trf",
        repo_url="https://github.com/centre-for-humanities-computing/odyCy",
        pretraining_corpora=(
            "Trained on UD_Ancient_Greek-Perseus and UD_Ancient_Greek-PROIEL "
            "(NC-licensed; contains Greek NT)",
            "Transformer backbone from Ancient Greek encoder "
            "(Ancient-Greek-BERT / GreBerta)",
        ),
        leakage=LeakageProfile(
            nt_holdout=ExposureStatus.EXPOSED,
            swete_lxx=ExposureStatus.EXPOSED,
            poxy_fragments=ExposureStatus.UNVERIFIED_RISK,
            dilley_thomas=ExposureStatus.CLEAN,
            wells_sahidica=ExposureStatus.CLEAN,
            ud_coptic=ExposureStatus.CLEAN,
            proiel_nc=ExposureStatus.EXPOSED,
            general_web_crawl=ExposureStatus.UNVERIFIED_RISK,
            notes=(
                "Trained directly on UD_Ancient_Greek-PROIEL (CC-BY-NC-SA, includes "
                "Greek New Testament). Also a spaCy tagger/parser without an LM head."
            ),
        ),
        nt_exposed=True,
        thomas_blind=False,
        fluency_verdict=AuditVerdict.DISQUALIFY,
        backbone_verdict=AuditVerdict.DISQUALIFY,
        permitted_roles=(),
        conditions=(),
        disqualification_reasons=(
            "Trained on NC-licensed PROIEL Treebank (also leaking Greek NT).",
            "Tagger/dependency parser only (not a fluency LM or seq2seq generator).",
        ),
        rationale=(
            "Disqualified: PROIEL NC-licensed training data containing Greek NT, "
            "and architectural mismatch (tagger/parser only)."
        ),
    ),
    "greCy": ModelAuditRecord(
        model_id="greCy",
        aliases=("grc_proiel_trf", "grc_perseus_trf", "grecy"),
        display_name="greCy (spaCy Ancient Greek PROIEL/Perseus Models)",
        audit_group="additional",
        architecture="spaCy transformer/CNN POS, morph, and dependency parser",
        param_count_millions=113.0,
        vocab_size=None,
        languages=("grc",),
        preserves_polytonic_greek=False,
        license_spdx="MIT (code) / NON-COMMERCIAL ONLY (models)",
        license_permissive=False,
        paper_citation="Jacob Wegner, greCy: Ancient Greek models for spaCy",
        paper_url="https://github.com/jmyerston/greCy",
        model_url="https://github.com/jmyerston/greCy",
        repo_url="https://github.com/jmyerston/greCy",
        pretraining_corpora=(
            "UD_Ancient_Greek-PROIEL (CC-BY-NC-SA; includes Greek NT)",
            "UD_Ancient_Greek-Perseus (CC-BY-NC-SA)",
            "Transformer variants wrap pranaydeeps/Ancient-Greek-BERT",
        ),
        leakage=LeakageProfile(
            nt_holdout=ExposureStatus.EXPOSED,
            swete_lxx=ExposureStatus.EXPOSED,
            poxy_fragments=ExposureStatus.UNVERIFIED_RISK,
            dilley_thomas=ExposureStatus.CLEAN,
            wells_sahidica=ExposureStatus.CLEAN,
            ud_coptic=ExposureStatus.CLEAN,
            proiel_nc=ExposureStatus.EXPOSED,
            general_web_crawl=ExposureStatus.EXPOSED,
            notes=(
                "Explicitly documented by authors as NON-COMMERCIAL ONLY due to "
                "PROIEL and Perseus treebank licenses; PROIEL includes Greek NT "
                "and transformer models wrap GPL-3.0 Ancient-Greek-BERT."
            ),
        ),
        nt_exposed=True,
        thomas_blind=False,
        fluency_verdict=AuditVerdict.DISQUALIFY,
        backbone_verdict=AuditVerdict.DISQUALIFY,
        permitted_roles=(),
        conditions=(),
        disqualification_reasons=(
            "Explicitly non-commercial models (PROIEL and Perseus NC treebanks).",
            "Trained on PROIEL (Greek NT) and wraps GPL-3.0 Ancient-Greek-BERT.",
            "Tagger/parser only (not a fluency LM or seq2seq generator).",
        ),
        rationale=(
            "Hard disqualify: non-commercial PROIEL/Perseus model restriction, "
            "Ancient-Greek-BERT lineage, and parser-only architecture."
        ),
    ),
    "CopticScriptorium/coptic-nlp": ModelAuditRecord(
        model_id="CopticScriptorium/coptic-nlp",
        aliases=("coptic-nlp", "scriptorium-coptic-nlp"),
        display_name="Coptic SCRIPTORIUM coptic-nlp Pipeline (Bundled Models)",
        audit_group="additional",
        architecture=(
            "Rule/CRF/Stanza Coptic tokenizer, POS tagger, lemmatizer, UD parser"
        ),
        param_count_millions=None,
        vocab_size=None,
        languages=("cop",),
        preserves_polytonic_greek=False,
        license_spdx=(
            "Apache-2.0 (code); bundled models trained on UD_Coptic / Sahidica"
        ),
        license_permissive=True,
        paper_citation=(
            "Zeldes & Schroeder (2016), An NLP Pipeline for Coptic, "
            "LaTeCH 2016 (W16-2118)"
        ),
        paper_url="https://aclanthology.org/W16-2118/",
        model_url="https://github.com/CopticScriptorium/coptic-nlp",
        repo_url="https://github.com/CopticScriptorium/coptic-nlp",
        pretraining_corpora=(
            "UD_Coptic (Coptic SCRIPTORIUM treebank: includes Wells Sahidica "
            "Mark & NT, Apophthegmata, Shenoute, Besa)",
            "Coptic SCRIPTORIUM lexical/morphological dictionaries",
        ),
        leakage=LeakageProfile(
            nt_holdout=ExposureStatus.EXPOSED,
            swete_lxx=ExposureStatus.CLEAN,
            poxy_fragments=ExposureStatus.CLEAN,
            dilley_thomas=ExposureStatus.UNVERIFIED_RISK,
            wells_sahidica=ExposureStatus.EXPOSED,
            ud_coptic=ExposureStatus.EXPOSED,
            proiel_nc=ExposureStatus.CLEAN,
            general_web_crawl=ExposureStatus.CLEAN,
            notes=(
                "Although coptic-nlp software is Apache-2.0, its bundled pretrained "
                "tagger/parser weights are trained on UD_Coptic, which explicitly "
                "incorporates Wells Sahidica NT (Mark, 1 Corinthians, etc.) and is "
                "banned by our zero-leakage policy. Moreover, our repository already "
                "ships a clean zero-leakage CopticAnalyzer trained strictly on "
                "Horner NT + Sahidic OT + Apophthegmata."
            ),
        ),
        nt_exposed=True,
        thomas_blind=False,
        fluency_verdict=AuditVerdict.DISQUALIFY,
        backbone_verdict=AuditVerdict.DISQUALIFY,
        permitted_roles=(),
        conditions=(),
        disqualification_reasons=(
            "Bundled pretrained models trained on UD_Coptic / Wells Sahidica NT "
            "(explicitly banned corpora).",
            "Coptic analyzer only: provides neither Greek fluency scoring nor "
            "seq2seq translation.",
        ),
        rationale=(
            "Disqualified for pretrained model reuse due to UD_Coptic / Wells "
            "Sahidica training contamination; our local zero-leakage CopticAnalyzer "
            "already covers Coptic morphology cleanly."
        ),
    ),
}

_ALIAS_INDEX: dict[str, str] = {}
for _canonical_id, _rec in PROVENANCE_REGISTRY.items():
    _ALIAS_INDEX[_canonical_id.lower()] = _canonical_id
    for _alias in _rec.aliases:
        _ALIAS_INDEX[_alias.lower()] = _canonical_id


def resolve_model_record(model_id: str) -> ModelAuditRecord:
    """Resolve a canonical model ID or alias to its audited record.

    Raises ``ProvenancePolicyError`` for any unknown or unaudited model.
    """
    key = model_id.strip().lower()
    canonical = _ALIAS_INDEX.get(key)
    if canonical is None:
        raise ProvenancePolicyError(
            f"Refused unaudited external model {model_id!r}: not present in "
            "PROVENANCE_REGISTRY. Complete a provenance/license/leakage audit first."
        )
    return PROVENANCE_REGISTRY[canonical]


def assert_model_permitted(
    model_id: str,
    *,
    task: ModelTask | str,
    allow_conditional: bool = False,
    require_nt_blind: bool = False,
) -> ModelAuditRecord:
    """Enforce the strict zero-contamination and permissive-license policy gate.

    Parameters
    ----------
    model_id:
        Canonical HuggingFace or local model identifier (or known alias).
    task:
        Requested task role (``blind_nt_fluency``, ``thomas_fluency``,
        ``seq2seq_backbone``, or ``semantic_retrieval``).
    allow_conditional:
        If ``True``, permits ``CONDITIONAL_PASS`` models (such as ``bowphs/GreTa``
        pending IA-OCR P.Oxy. verification or ``bowphs/PhilTa`` for Phase 8
        seq2seq fine-tuning). Defaults to ``False`` (strict ``PASS`` only).
    require_nt_blind:
        If ``True``, refuses any model with ``nt_exposed=True`` regardless of
        task. Automatically enforced when ``task == ModelTask.BLIND_NT_FLUENCY``.

    Returns
    -------
    ModelAuditRecord
        The validated provenance record if permitted.

    Raises
    ------
    ProvenancePolicyError
        If the model is unaudited, contaminated, non-permissively licensed, or
        disqualified for the requested task.
    """
    try:
        resolved_task = task if isinstance(task, ModelTask) else ModelTask(task)
    except ValueError as exc:
        raise ProvenancePolicyError(f"Unknown model task {task!r}") from exc

    rec = resolve_model_record(model_id)
    lk = rec.leakage

    # 1. Hard license & forbidden-corpus invariants (never overridable)
    violations: list[str] = []
    if not rec.license_permissive:
        violations.append(f"non-permissive/contaminated license ({rec.license_spdx})")
    if lk.wells_sahidica is ExposureStatus.EXPOSED:
        violations.append("Wells Sahidica / gated Bible contamination")
    if lk.ud_coptic is ExposureStatus.EXPOSED:
        violations.append("UD_Coptic contamination")
    if lk.proiel_nc is ExposureStatus.EXPOSED:
        violations.append("NC-licensed PROIEL Treebank contamination")
    if lk.dilley_thomas is ExposureStatus.EXPOSED:
        violations.append("Dilley Gospel of Thomas contamination")
    if lk.poxy_fragments is ExposureStatus.EXPOSED:
        violations.append("DCLP P.Oxy. fragment contamination")
    if lk.general_web_crawl is ExposureStatus.EXPOSED:
        violations.append("general internet web-crawl contamination")

    if violations:
        raise ProvenancePolicyError(
            f"Model {rec.model_id!r} is DISQUALIFIED by zero-contamination policy: "
            + "; ".join(violations)
            + "."
        )

    # 2. NT-blindness enforcement (checked before generic role check for clarity)
    if (resolved_task is ModelTask.BLIND_NT_FLUENCY or require_nt_blind) and (
        rec.nt_exposed or lk.nt_holdout is not ExposureStatus.CLEAN
    ):
        raise ProvenancePolicyError(
            f"Model {rec.model_id!r} is NT-exposed (nt_holdout={lk.nt_holdout.value}) "
            f"and CANNOT be used for NT-blind task {resolved_task.value!r}."
        )

    # 3. Task-specific role eligibility
    if resolved_task not in rec.permitted_roles:
        reasons = (
            "; ".join(rec.disqualification_reasons)
            if rec.disqualification_reasons
            else f"permitted roles are {[r.value for r in rec.permitted_roles]}"
        )
        raise ProvenancePolicyError(
            f"Model {rec.model_id!r} is NOT permitted for task "
            f"{resolved_task.value!r}: {reasons}"
        )

    # 4. Thomas-blindness enforcement
    if resolved_task in {ModelTask.THOMAS_FLUENCY, ModelTask.SEQ2SEQ_BACKBONE} and (
        not rec.thomas_blind
    ):
        raise ProvenancePolicyError(
            f"Model {rec.model_id!r} is NOT Thomas-blind and cannot be used for "
            f"{resolved_task.value!r}."
        )

    # 5. Conditional-pass gate
    if resolved_task in {ModelTask.BLIND_NT_FLUENCY, ModelTask.THOMAS_FLUENCY}:
        verdict = rec.fluency_verdict
    elif resolved_task is ModelTask.SEQ2SEQ_BACKBONE:
        verdict = rec.backbone_verdict
    else:
        verdict = AuditVerdict.CONDITIONAL_PASS if rec.conditions else AuditVerdict.PASS

    if verdict is AuditVerdict.DISQUALIFY:
        raise ProvenancePolicyError(
            f"Model {rec.model_id!r} is DISQUALIFIED for {resolved_task.value!r}."
        )
    if verdict is AuditVerdict.CONDITIONAL_PASS and not allow_conditional:
        cond_txt = "; ".join(rec.conditions) or "unmet audit conditions"
        raise ProvenancePolicyError(
            f"Model {rec.model_id!r} has verdict CONDITIONAL_PASS for "
            f"{resolved_task.value!r} (pass allow_conditional=True only after "
            f"satisfying conditions): {cond_txt}"
        )

    return rec


def inspect_local_hf_environment() -> dict[str, Any]:
    """Read-only check of local Python ML packages and HuggingFace cache state."""
    packages: dict[str, str | None] = {}
    for mod_name in (
        "transformers",
        "huggingface_hub",
        "tokenizers",
        "sentencepiece",
        "torch",
        "safetensors",
        "pydantic",
    ):
        spec = importlib.util.find_spec(mod_name)
        if spec is None:
            packages[mod_name] = None
        else:
            mod = __import__(mod_name)
            packages[mod_name] = str(getattr(mod, "__version__", "installed"))

    hf_home_env = os.environ.get("HF_HOME")
    hf_hub_env = os.environ.get("HUGGINGFACE_HUB_CACHE")
    default_hub = Path.home() / ".cache" / "huggingface" / "hub"
    hub_dir = (
        Path(hf_hub_env)
        if hf_hub_env
        else (Path(hf_home_env) / "hub" if hf_home_env else default_hub)
    )
    cached_models: list[str] = []
    if hub_dir.is_dir():
        cached_models = sorted(
            p.name.removeprefix("models--").replace("--", "/")
            for p in hub_dir.iterdir()
            if p.is_dir() and p.name.startswith("models--")
        )

    return {
        "packages": packages,
        "transformers_installed": packages["transformers"] is not None,
        "huggingface_hub_installed": packages["huggingface_hub"] is not None,
        "hf_cache_dir": str(hub_dir),
        "hf_cache_exists": hub_dir.is_dir(),
        "cached_models": cached_models,
    }


def render_provenance_markdown(
    *,
    env_status: dict[str, Any] | None = None,
    local_benchmark: dict[str, Any] | None = None,
) -> str:
    """Render a human-readable Markdown provenance audit report."""
    env = env_status if env_status is not None else inspect_local_hf_environment()
    lines: list[str] = [
        "# External Offline Classical Models Provenance, License & Leakage Audit",
        "",
        "## Policy Summary",
        "",
        "- **Permitted stack:** Audited permissive-licensed "
        "(Apache-2.0 / MIT / CC-BY / CC0) offline classical models plus our "
        "zero-leakage local `model-v5` baseline.",
        "- **Hard exclusions:** General internet-trained LLMs / CommonCrawl / "
        "mC4 / OSCAR / CC-100 models, GPL-licensed checkpoints, NC-licensed "
        "PROIEL / Perseus treebank models, Wells Sahidica / NTAEG / Bohairica, "
        "`UD_Coptic`, Dilley Thomas, and DCLP P.Oxy. 1/654/655.",
        "- **Critical NT-vs-Thomas distinction:** Every external classical Greek "
        "LM trained on Open Greek & Latin (`PerseusDL/canonical-greekLit` "
        "`tlg0031` Westcott-Hort NT and `First1KGreek` `tlg0527` Swete LXX) is "
        "**`nt_exposed=True`** and **strictly disallowed for blind NT holdout "
        "claims**. Only `local/model-v5-koine-lm` is NT-holdout blind.",
        "",
        "## Local Python & Offline Cache Environment",
        "",
        "| Dependency / Cache | Status |",
        "| --- | --- |",
    ]
    for pkg, ver in env["packages"].items():
        status = f"installed (`{ver}`)" if ver else "**NOT INSTALLED**"
        lines.append(f"| `{pkg}` | {status} |")
    cache_state = (
        f"exists ({len(env['cached_models'])} models)"
        if env["hf_cache_exists"]
        else "not present (0 cached models)"
    )
    lines.append(f"| HF Hub cache (`{env['hf_cache_dir']}`) | {cache_state} |")

    table_header = (
        "| Model ID | Group | Size | License | NT Holdout | Swete LXX | "
        "P.Oxy. 1/654/655 | Dilley Thomas | Wells Sahidica / UD_Coptic | "
        "PROIEL NC / Web Crawl | Fluency Verdict | Phase 8 Backbone Verdict |"
    )
    table_sep = (
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
    )
    lines.extend(["", "## Authoritative Audit Matrix", "", table_header, table_sep])

    for rec in PROVENANCE_REGISTRY.values():
        size_s = (
            f"{rec.param_count_millions:.0f}M"
            if rec.param_count_millions is not None
            else "n/a"
        )
        lk = rec.leakage
        wells_ud = f"{lk.wells_sahidica.value} / {lk.ud_coptic.value}"
        proiel_web = f"{lk.proiel_nc.value} / {lk.general_web_crawl.value}"
        lines.append(
            f"| `{rec.model_id}` | {rec.audit_group} | {size_s} | {rec.license_spdx} | "
            f"{lk.nt_holdout.value} | {lk.swete_lxx.value} | "
            f"{lk.poxy_fragments.value} | {lk.dilley_thomas.value} | "
            f"{wells_ud} | {proiel_web} | **{rec.fluency_verdict.value}** | "
            f"**{rec.backbone_verdict.value}** |"
        )

    lines.extend(["", "## Detailed Primary Citations & Findings", ""])
    for rec in PROVENANCE_REGISTRY.values():
        param_str = (
            f"{rec.param_count_millions}M"
            if rec.param_count_millions is not None
            else "n/a"
        )
        vocab_str = str(rec.vocab_size) if rec.vocab_size is not None else "n/a"
        roles_list = [r.value for r in rec.permitted_roles]
        url_line = f"- **Model / Repo URL:** {rec.model_url}"
        if rec.repo_url:
            url_line += f" | {rec.repo_url}"
        lines.extend(
            [
                f"### `{rec.model_id}` - {rec.display_name}",
                "",
                f"- **Architecture:** {rec.architecture}",
                f"- **Parameters / Vocab:** {param_str} / {vocab_str}",
                f"- **Languages:** {', '.join(rec.languages)} "
                f"(polytonic Greek preserved: `{rec.preserves_polytonic_greek}`)",
                f"- **License:** {rec.license_spdx} "
                f"(permissive policy pass: `{rec.license_permissive}`)",
                f"- **Primary Citation:** {rec.paper_citation} ({rec.paper_url})",
                url_line,
                "- **Pretraining Corpora:**",
            ]
        )
        for corpus in rec.pretraining_corpora:
            lines.append(f"  - {corpus}")
        lines.extend(
            [
                f"- **Leakage Assessment:** {rec.leakage.notes}",
                f"- **Flags:** `nt_exposed={rec.nt_exposed}`, "
                f"`thomas_blind={rec.thomas_blind}`, "
                f"`permitted_roles={roles_list}`",
                f"- **Verdicts:** Fluency = **{rec.fluency_verdict.value}** | "
                f"Phase 8 Seq2Seq Backbone = **{rec.backbone_verdict.value}**",
                f"- **Rationale:** {rec.rationale}",
            ]
        )
        if rec.conditions:
            lines.append("- **Conditions:**")
            for cond in rec.conditions:
                lines.append(f"  - {cond}")
        if rec.disqualification_reasons:
            lines.append("- **Disqualification Reasons:**")
            for reason in rec.disqualification_reasons:
                lines.append(f"  - {reason}")
        lines.append("")

    if local_benchmark is not None:
        in_path = local_benchmark.get("input_path", "")
        mid = local_benchmark.get("model_id", "")
        n_tr = local_benchmark.get("num_traces", 0)
        n_ca = local_benchmark.get("num_candidates", 0)
        sel_lp = float(local_benchmark.get("mean_selected_mean_lp", 0.0))
        sel_ppl = float(local_benchmark.get("mean_selected_ppl", 0.0))
        top_ppl = float(local_benchmark.get("mean_top1_fluency_ppl", 0.0))
        top_rate = float(local_benchmark.get("selected_is_top1_fluency_rate", 0.0))
        avg_rank = float(local_benchmark.get("mean_selected_fluency_rank", 0.0))
        wall_s = float(local_benchmark.get("elapsed_seconds", 0.0))
        lines.extend(
            [
                "## Baseline Benchmark: Local Zero-Leakage 6L Koine Causal LM",
                "",
                f"- **Input trace file:** `{in_path}`",
                f"- **Scorer model:** `{mid}` (CPU-only)",
                f"- **Chunks / Candidates scored:** {n_tr} chunks / {n_ca} candidates",
                f"- **Mean selected mean log-prob:** {sel_lp:.4f}",
                f"- **Mean selected perplexity:** {sel_ppl:.2f}",
                f"- **Mean top-1 fluency perplexity:** {top_ppl:.2f}",
                f"- **Selected == top-1 fluency rate:** {top_rate:.1%}",
                f"- **Mean fluency rank of PBSMT-selected candidate:** {avg_rank:.2f}",
                f"- **CPU wall time:** {wall_s:.2f}s",
                "",
            ]
        )

    return "\n".join(lines)


def export_provenance_audit(
    out_dir: Path,
    *,
    local_benchmark: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write machine-readable ``provenance_audit.json`` and ``provenance_audit.md``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    env = inspect_local_hf_environment()

    payload: dict[str, Any] = {
        "schema_version": "1",
        "policy": {
            "permitted_licenses": ["Apache-2.0", "MIT", "CC-BY", "CC0"],
            "excluded_corpora": [
                "Dilley Gospel of Thomas",
                "DCLP P.Oxy. 1/654/655",
                "Wells Sahidica / NTAEG / Bohairica",
                "UD_Coptic",
                "PROIEL Treebank (CC-BY-NC-SA)",
                "General internet web crawls (CommonCrawl / mC4 / OSCAR / CC-100)",
            ],
            "nt_blind_required_for_nt_holdout": True,
        },
        "environment": env,
        "models": {
            mid: rec.model_dump(mode="json") for mid, rec in PROVENANCE_REGISTRY.items()
        },
    }
    if local_benchmark is not None:
        payload["local_baseline_benchmark"] = local_benchmark

    json_path = out_dir / "provenance_audit.json"
    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    md_path = out_dir / "provenance_audit.md"
    md_path.write_text(
        render_provenance_markdown(env_status=env, local_benchmark=local_benchmark),
        encoding="utf-8",
    )
    return json_path, md_path


class AuditSummaryRow(BaseModel):
    """Compact summary row for CLI/reporting tables."""

    model_id: str
    license_spdx: str
    nt_exposed: bool
    thomas_blind: bool
    fluency_verdict: AuditVerdict
    backbone_verdict: AuditVerdict
    permitted_roles: list[str] = Field(default_factory=list)
