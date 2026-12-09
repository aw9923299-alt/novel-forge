"""CONSTRAINT: Plane A is an offline lab with a read-only micro-asset bridge."""

from .bridge import (
    export_dpo_dataset,
    export_sft_dataset,
    query_domain_mechanisms,
    query_pacing_templates,
)
from .catalog import CraftCatalog
from .deidentify import (
    AntiPlagiarismGate,
    CleanlinessViolationError,
    compute_style_metrics,
)
from .domain_distiller import DomainDistiller
from .models import (
    ChapterDistillation,
    CleanlinessReport,
    DeidentifiedSceneSkeleton,
    DomainMechanismGraph,
    DomainMechanismNode,
    NormalizedChapter,
    NovelDistillationBundle,
    PacingBeatSample,
    PacingTemplate,
    StyleMetricsProfile,
)
from .novel_distiller import NovelDistiller
from .parsers import parse_corpus

__all__ = [
    "AntiPlagiarismGate",
    "ChapterDistillation",
    "CleanlinessReport",
    "CleanlinessViolationError",
    "CraftCatalog",
    "DeidentifiedSceneSkeleton",
    "DomainDistiller",
    "DomainMechanismGraph",
    "DomainMechanismNode",
    "NormalizedChapter",
    "NovelDistillationBundle",
    "NovelDistiller",
    "PacingBeatSample",
    "PacingTemplate",
    "StyleMetricsProfile",
    "compute_style_metrics",
    "export_dpo_dataset",
    "export_sft_dataset",
    "parse_corpus",
    "query_domain_mechanisms",
    "query_pacing_templates",
]
