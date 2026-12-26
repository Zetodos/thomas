# SPDX-License-Identifier: Apache-2.0
"""Koine Greek paradigm inflector and agreement critic."""

from zetodos_thomas.morphology.agreement import KoineAgreementCritic
from zetodos_thomas.morphology.greek_inflector import (
    GreekInflector,
    realize_greek_tokens,
)

__all__ = ["GreekInflector", "KoineAgreementCritic", "realize_greek_tokens"]
