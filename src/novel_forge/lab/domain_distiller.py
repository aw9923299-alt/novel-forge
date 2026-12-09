"""CONSTRAINT: Domain distillation publishes only checked causal mechanisms."""

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import Field

from ._distillation import created_at, distill_clean, require_clean, source_digest
from ._io import (
    DEFAULT_PROMPTS,
    asset_path,
    canonical_json,
    digest,
    safe_segment,
    write_asset,
)
from .deidentify import AntiPlagiarismGate, normalize_text
from .models import (
    DomainMechanismGraph,
    DomainMechanismNode,
    LabContract,
    NormalizedChapter,
)

if TYPE_CHECKING:
    from novel_forge.v2.llm_port import LLMClient


class _DomainOutput(LabContract):
    nodes: list[DomainMechanismNode] = Field(min_length=1)


class DomainDistiller:
    def __init__(
        self,
        llm_port: "LLMClient",
        prompts_dir: Path | None = None,
        gate: AntiPlagiarismGate | None = None,
    ):
        self.llm_port = llm_port
        self.prompts_dir = (
            Path(prompts_dir) if prompts_dir is not None else DEFAULT_PROMPTS
        )
        self.gate = gate if gate is not None else AntiPlagiarismGate()

    def distill(
        self,
        chapters: Sequence[NormalizedChapter],
        domain: str,
        source_title: str,
        lab_dir: Path,
        forbidden_names: Sequence[str] = (),
        max_rewrites: int = 1,
    ) -> DomainMechanismGraph:
        source_sha256 = source_digest(chapters)
        domain = safe_segment(domain.strip())
        source_title = source_title.strip()
        if not source_title:
            raise ValueError("source title must not be empty")
        require_clean(
            self.gate,
            {"domain": domain, "source_title": source_title},
            chapters,
            forbidden_names,
        )
        unique = {}

        def check_domain(output: _DomainOutput) -> _DomainOutput:
            if any(node.domain != domain for node in output.nodes):
                raise ValueError("domain in reply differs from request")
            return output

        for chapter in chapters:
            result = distill_clean(
                self.llm_port,
                self.prompts_dir,
                "distill_domain",
                _DomainOutput,
                {"domain": domain, "title": chapter.title, "body": chapter.body_text},
                chapters,
                self.gate,
                forbidden_names,
                max_rewrites,
                check_domain,
            )
            for node in result.nodes:
                key = (normalize_text(node.title), normalize_text(node.invariant))
                unique.setdefault(key, node)
        # WHY: Providers may recycle local node IDs for their next source section.
        nodes = [
            node.model_copy(
                update={"node_id": f"node-{digest(canonical_json(key))[:24]}"}
            )
            for key, node in unique.items()
        ]
        core = {
            "domain": domain,
            "source_title": source_title,
            "source_sha256": source_sha256,
            "nodes": [node.model_dump(mode="json") for node in nodes],
        }
        report = require_clean(self.gate, core, chapters, forbidden_names)
        graph = DomainMechanismGraph(
            graph_id=f"graph-{digest(canonical_json(core))[:24]}",
            domain=domain,
            source_title=source_title,
            source_sha256=source_sha256,
            nodes=nodes,
            cleanliness_report=report,
            created_at=created_at(),
        )
        write_asset(
            asset_path(Path(lab_dir), "domains", domain, f"{graph.graph_id}.json"),
            graph,
        )
        return graph
