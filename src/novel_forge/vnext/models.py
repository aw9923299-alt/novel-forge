"""INVARIANT: World facts and editorial decisions have independent state contracts."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation, localcontext
from hashlib import sha256
from json import dumps, loads
from re import compile
from typing import Annotated, Literal

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    JsonValue,
    StringConstraints,
    field_validator,
    field_serializer,
    BeforeValidator,
    PlainSerializer,
    model_validator,
)

EventOrigin = Literal["ON_SCREEN", "OFF_SCREEN_DAEMON", "BACK_PATCH"]
EventOp = Literal[
    "MOVE_ACTOR",
    "TRANSFER_PROP",
    "MUTATE_RESOURCE",
    "SET_BELIEF",
    "CHANGE_RELATION",
    "ADVANCE_CLOCK",
    "PLANT_LATENT_CLUE",
    "PLANT_LATENT_PROP",
    "ACTOR_STATUS",
    "RESOLVE_TRUTH",
]
ActorStatus = Literal["ALIVE", "INJURED", "CAPTURED", "DEAD"]
BeliefStance = Literal["TRUE_KNOWN", "MISLED", "SUSPECTED", "IGNORANT"]
BackPatchTier = Literal["T0_INERT", "T1_LATENT_ENTITY", "T2_CAUSAL_REWIRE"]
BackPatchStatus = Literal[
    "APPLIED",
    "REJECTED_IMMUTABLE",
    "REJECTED_INVALID_TARGET",
    "REJECTED_QUOTA",
    "REJECTED_CONFLICT",
    "REJECTED_BLAST_RADIUS",
    "REJECTED_RECONCILE_FAILED",
    "DOWNGRADED",
]
ChapterLifecycle = Literal[
    "DRAFT_IR", "PATCHED_IR", "LOCKED_IR", "RENDERED_PROSE", "PUBLISHED_FROZEN"
]
VolumeCompilationStatus = Literal[
    "DRAFT",
    "COMPILED",
    "REJECTED",
    "LOCKED",
    "PARTIALLY_LOCKED",
    "COMPILING",
    "AWAITING_DIRECTOR",
]
DaemonVisibility = Literal["COVERT_OFFSCREEN", "DIRECT_COLLISION", "OVERT_PRESSURE"]
DaemonExecutionMode = Literal["SELF", "DELEGATED_AGENT", "PRE_DEPLOYED_TRAP"]
DaemonTerminalStatus = Literal["EXECUTED", "CANCELLED", "SUPERSEDED"]
DaemonTrigger = Literal["PERIODIC_TICK", "EVENT_INTERRUPT"]
ArbitrationStatus = Literal[
    "ACCEPTED_OFFSCREEN",
    "ACCEPTED_COLLISION",
    "REJECTED_CONFLICT",
    "REJECTED_WINDOW",
    "REJECTED_RESOURCE",
    "REJECTED_GUARDRAIL",
    "REJECTED_INVALID",
]
ChapterMode = Literal["setup", "escalation", "reversal", "volume_climax", "finale"]
EntityKind = Literal["actor", "prop", "faction", "clue"]
Positive = Annotated[int, Field(ge=1)]
Nonnegative = Annotated[int, Field(ge=0)]
Identifier = Annotated[str, StringConstraints(min_length=1, strip_whitespace=True)]
Region = Annotated[str, StringConstraints(strip_whitespace=True)]


def _read_balance(raw):
    if isinstance(raw, (str, Decimal)):
        try:
            return Decimal(raw)
        except InvalidOperation as error:
            raise ValueError("invalid decimal balance") from error
    return raw


def add_resource_amounts(left: Decimal, right: Decimal) -> Decimal:
    # A large balance and a small debit must both fit in the arithmetic context.
    places = min(left.as_tuple().exponent, right.as_tuple().exponent)
    with localcontext() as ctx:
        ctx.prec = max(ctx.prec, max(left.adjusted(), right.adjusted()) - places + 2)
        return left + right


def compact_balance(amount):
    if not isinstance(amount, Decimal):
        return amount
    if amount == amount.to_integral_value():
        return int(amount)
    approx = float(amount)
    return approx if Decimal(str(approx)) == amount else str(amount)


Balance = int | FiniteFloat
StoredBalance = Annotated[
    int | FiniteFloat | Decimal,
    BeforeValidator(_read_balance),
    Field(ge=0),
    PlainSerializer(compact_balance, return_type=int | float | str, when_used="json"),
]
AcquisitionChannel = Literal[
    "WITNESSED", "CLUE_INSPECTED", "TOLD_BY_ACTOR", "PUBLIC_REVEAL", "INITIAL_BASELINE"
]
VisibilityScope = Literal[
    "PUBLIC", "PARTICIPANTS_ONLY", "PRIVATE", "LOCATION_WITNESSES"
]

EVENT_PAYLOAD_FIELDS = {
    "MOVE_ACTOR": {"actor_id", "location", "region"},
    "TRANSFER_PROP": {
        "prop_id",
        "from_holder_id",
        "from_location",
        "to_holder_id",
        "to_location",
    },
    "MUTATE_RESOURCE": {"owner_id", "resource_key", "delta", "unit"},
    "SET_BELIEF": {
        "holder_id",
        "fact_id",
        "stance",
        "believed_content",
        "confidence",
        "evidence_event_id",
        "evidence_clue_id",
        "acquisition_channel",
        "source_actor_id",
    },
    "CHANGE_RELATION": {"source_id", "target_id", "stance"},
    "ADVANCE_CLOCK": {"elapsed_days_delta", "current_date"},
    "PLANT_LATENT_CLUE": {
        "clue_id",
        "surface_desc",
        "location",
        "holder_id",
        "fact_id",
    },
    "PLANT_LATENT_PROP": {"prop_id", "name", "holder_id", "location", "condition"},
    "ACTOR_STATUS": {"actor_id", "status"},
    "RESOLVE_TRUTH": {"truth_id", "clue_id"},
}


EVENT_ENTITY_FIELDS = frozenset(
    {
        "actor_id",
        "prop_id",
        "from_holder_id",
        "to_holder_id",
        "holder_id",
        "owner_id",
        "fact_id",
        "faction_id",
        "source_id",
        "target_id",
        "clue_id",
        "truth_id",
    }
)

_ASSERTION_PATTERNS = (
    ("prop", compile(r"prop:(.+)\.holder==(.+)")),
    ("actor", compile(r"actor:(.+)\.status==(ALIVE|INJURED|CAPTURED|DEAD)")),
    ("fact", compile(r"fact:(.+)\.known_by:(.+)")),
    ("resource", compile(r"resource:([^\s.]+)\.(.+)>=(\S+)")),
)


def parse_precondition(assertion: str) -> tuple[str, tuple[str, ...]] | None:
    assertion = assertion.strip()
    for kind, pattern in _ASSERTION_PATTERNS:
        if match := pattern.fullmatch(assertion):
            return kind, match.groups()
    return None


def canonical_sha256(value: JsonValue) -> str:
    return sha256(
        dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class WorldEvent(Contract):
    event_id: Identifier
    operation_id: Identifier | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    effect_id: Identifier | None = Field(default=None, exclude_if=lambda v: v is None)
    references_operation_id: Identifier | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    visibility_scope: VisibilityScope = Field(
        default="LOCATION_WITNESSES", exclude_if=lambda v: v == "LOCATION_WITNESSES"
    )
    observer_ids: list[Identifier] = Field(
        default_factory=list, exclude_if=lambda v: not v
    )
    chapter_no: Positive
    scene_no: Positive | None = None
    seq_in_chapter: Nonnegative
    origin: EventOrigin
    op: EventOp
    actor_id: Identifier | None = None
    region: Region = ""
    entity_refs: list[str] = Field(default_factory=list)
    payload: dict[str, JsonValue]
    preconditions: list[str] = Field(default_factory=list)
    observable_tell: str = ""

    def operation_key(self) -> tuple[str, str]:
        return self.operation_id or self.event_id, self.effect_id or self.event_id

    @model_validator(mode="after")
    def _index_entities(self) -> "WorldEvent":
        refs = {*self.entity_refs, self.actor_id}
        refs.update(
            value
            for key, value in self.payload.items()
            if key in EVENT_ENTITY_FIELDS and isinstance(value, str)
        )
        for assertion in self.preconditions:
            if parsed := parse_precondition(assertion):
                kind, operands = parsed
                refs.update(operands[:2] if kind in {"prop", "fact"} else operands[:1])
        self.entity_refs = sorted(ref for ref in refs if ref and ref.strip())
        return self


def claim_unique_id(requested_id: str, occupied: set[str]) -> str:
    event_id = requested_id
    suffix = 2
    while event_id in occupied:
        event_id = f"{requested_id}~{suffix}"
        suffix += 1
    occupied.add(event_id)
    return event_id


class ActorState(Contract):
    actor_id: Identifier
    name: str
    status: ActorStatus = "ALIVE"
    location: str = ""
    region: Region = ""
    faction_id: str | None = None
    last_active_chapter: Nonnegative = 0


class PropRecord(Contract):
    prop_id: Identifier
    name: str
    holder_id: str | None = None
    location: str | None = None
    region: Region = ""
    condition: str = "完好"
    is_latent: bool = False
    last_changed_chapter: Nonnegative = 0

    @field_validator("holder_id", "location")
    @classmethod
    def _clean_position(cls, value: str | None) -> str | None:
        return (value.strip() or None) if value is not None else None

    @model_validator(mode="after")
    def _single_position(self) -> "PropRecord":
        if (self.holder_id is None) == (self.location is None):
            raise ValueError("a prop needs exactly one holder or location")
        return self


class EpistemicEdge(Contract):
    holder_id: Identifier
    fact_id: Identifier
    stance: BeliefStance
    believed_content: str
    source_chapter: Nonnegative
    confidence: float = Field(default=1.0, ge=0, le=1)
    evidence_ref: str | None = Field(default=None, exclude_if=lambda v: v is None)
    acquisition_channel: AcquisitionChannel | None = Field(
        default=None, exclude_if=lambda v: v is None
    )


class LatentClue(Contract):
    clue_id: Identifier
    surface_desc: str
    location: str = ""
    holder_id: str | None = None
    region: Region = ""
    planted_chapter: Nonnegative = 0
    resolved_chapter: Positive | None = None
    fact_id: str | None = None


class FactionRecord(Contract):
    faction_id: Identifier
    name: str
    region: Region = ""
    stance_to_protagonist: str = "中立"
    power_summary: str = ""
    last_active_chapter: Nonnegative = 0


class WorldClockState(Contract):
    calendar_label: str = ""
    current_date: str = ""
    elapsed_days: Nonnegative = 0
    protagonist_age: int | None = None


class ProgressionState(Contract):
    realm_or_rank: str = ""
    abilities_or_cards: list[str] = Field(default_factory=list)


class ActorRegionVisit(Contract):
    region: Identifier
    elapsed_days: Nonnegative


def epistemic_key(holder_id: str, fact_id: str) -> str:
    if "::" in holder_id or "::" in fact_id:
        raise ValueError("epistemic identities cannot contain '::'")
    return f"{holder_id}::{fact_id}"


class WorldState(Contract):
    book_id: Identifier
    as_of_chapter: Nonnegative = 0
    clock: WorldClockState = Field(default_factory=WorldClockState)
    actors: dict[str, ActorState] = Field(default_factory=dict)
    props: dict[str, PropRecord] = Field(default_factory=dict)
    resources: dict[str, dict[str, StoredBalance]] = Field(default_factory=dict)
    factions: dict[str, FactionRecord] = Field(default_factory=dict)
    relations: dict[str, str] = Field(default_factory=dict)
    epistemic_edges: dict[str, EpistemicEdge] = Field(default_factory=dict)
    facts: dict[str, str] = Field(default_factory=dict)
    latent_clues: dict[str, LatentClue] = Field(default_factory=dict)
    revealed_truths: dict[str, Positive] = Field(default_factory=dict)
    progression: dict[str, ProgressionState] = Field(default_factory=dict)
    actor_region_visits: dict[str, ActorRegionVisit] = Field(default_factory=dict)
    region_travel_days: dict[str, Annotated[int, Field(strict=True, ge=0)]] = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )

    @field_validator("region_travel_days")
    @classmethod
    def _travel_routes(cls, value):
        routes = {}
        for route, days in value.items():
            regions = [part.strip() for part in route.split("->")]
            if (
                len(regions) != 2
                or not all(regions)
                or (days == 0) != (regions[0] == regions[1])
            ):
                raise ValueError(f"invalid directed region travel time: {route}")
            key = "->".join(regions)
            if key in routes:
                raise ValueError(f"duplicate region travel route: {key}")
            routes[key] = days
        return routes

    resource_units: dict[str, str] = Field(
        default_factory=dict, exclude_if=lambda v: not v
    )
    executed_operations: dict[tuple[str, str], str] = Field(
        default_factory=dict, exclude_if=lambda v: not v
    )
    evidence_events: dict[str, dict[str, JsonValue]] = Field(
        default_factory=dict, exclude_if=lambda v: not v
    )

    @field_validator("executed_operations", mode="before")
    @classmethod
    def _decode_operations(cls, value):
        if not isinstance(value, dict):
            return value
        return {
            tuple(loads(key)) if isinstance(key, str) else key: digest
            for key, digest in value.items()
        }

    @field_serializer("executed_operations", when_used="json")
    def _encode_operations(self, operations):
        return {
            dumps(key, ensure_ascii=False, separators=(",", ":")): digest
            for key, digest in operations.items()
        }

    @field_validator("epistemic_edges", mode="before")
    @classmethod
    def _string_keys(cls, value):
        if not isinstance(value, dict):
            return value
        normalized = {}
        for key, edge in value.items():
            key = (
                epistemic_key(*key) if isinstance(key, tuple) and len(key) == 2 else key
            )
            if key in normalized:
                raise ValueError("duplicate epistemic edge")
            normalized[key] = edge
        return normalized

    @model_validator(mode="after")
    def _bind_keys(self) -> "WorldState":
        for records, identity in (
            (self.actors, "actor_id"),
            (self.props, "prop_id"),
            (self.factions, "faction_id"),
            (self.latent_clues, "clue_id"),
        ):
            if any(key != getattr(record, identity) for key, record in records.items()):
                raise ValueError(f"world state key must match {identity}")
        if any(
            key != epistemic_key(edge.holder_id, edge.fact_id)
            for key, edge in self.epistemic_edges.items()
        ):
            raise ValueError("epistemic edge key must match its holder and fact")
        if any(
            actor_id not in self.actors or visit.elapsed_days > self.clock.elapsed_days
            for actor_id, visit in self.actor_region_visits.items()
        ):
            raise ValueError(
                "region visits must bind to a world actor and elapsed clock"
            )
        return self


class PayoffDebtRecord(Contract):
    debt_id: Identifier
    setup_description: str
    tier: str = "micro_win"
    introduced_chapter: Nonnegative = 0
    buildup_chapters: Nonnegative = 0
    status: str = "planted"
    paid_chapter: Nonnegative | None = None


class ArbitrationDecision(Contract):
    status: ArbitrationStatus
    reason: str = ""

    @property
    def accepted(self) -> bool:
        return self.status in {"ACCEPTED_OFFSCREEN", "ACCEPTED_COLLISION"}


class DaemonMoveProposal(Contract):
    operation_id: Identifier | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    initiator_id: Identifier | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    collision_id: Identifier | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    execution_mode: DaemonExecutionMode = Field(
        default="SELF", exclude_if=lambda v: v == "SELF"
    )
    executor_id: Identifier | None = Field(default=None, exclude_if=lambda v: v is None)
    status: Literal["PROPOSED", "RESERVED", "EXECUTED", "CANCELLED", "SUPERSEDED"] = (
        Field(default="RESERVED", exclude_if=lambda v: v == "RESERVED")
    )
    terminal_reason: str = Field(default="", exclude_if=lambda v: not v)
    turn_id: Identifier
    daemon_id: Identifier
    triggered_at_chapter: Positive
    trigger_reason: str
    fog_of_war_sha256: str
    proposed_events: list[WorldEvent] = Field(
        default_factory=list,
        validation_alias=AliasChoices("proposed_events", "planned_events"),
    )
    rationale: str = ""
    arbitration_status: Literal["PENDING", "ACCEPTED", "REJECTED"] = "PENDING"
    execute_at_chapter: Positive | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    visibility: DaemonVisibility = Field(
        default="DIRECT_COLLISION", exclude_if=lambda v: v == "DIRECT_COLLISION"
    )
    observable_tell: str = Field(default="", exclude_if=lambda v: not v)
    decision: ArbitrationDecision | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    call_evidence: dict[str, JsonValue] = Field(
        default_factory=dict, exclude_if=lambda v: not v
    )

    @model_validator(mode="after")
    def _executor_required(self):
        if self.execution_mode == "DELEGATED_AGENT" and not self.executor_id:
            raise ValueError("DELEGATED_AGENT requires executor_id")
        return self

    @property
    def planned_events(self) -> list[WorldEvent]:
        return self.proposed_events


class DaemonTurnRecord(Contract):
    proposal: DaemonMoveProposal
    decision: ArbitrationDecision
    attempt_no: Positive

    @property
    def fog_of_war_sha256(self) -> str:
        return self.proposal.fog_of_war_sha256


class BackPatchDirective(Contract):
    patch_id: Identifier
    origin_chapter: Positive
    target_chapter: Positive
    target_scene_no: Positive | None = None
    tier: BackPatchTier
    status: Literal["PENDING", "APPLIED", "REJECTED"] = "PENDING"
    rationale: str = ""
    insertion_instruction: str = Field(default="", exclude_if=lambda v: not v)
    must_not_reveal: str | list[str] = Field(default="", exclude_if=lambda v: not v)
    proposed_events: list[WorldEvent] = Field(
        default_factory=list,
        validation_alias=AliasChoices("proposed_events", "emitted_events"),
    )
    setup_ids: list[Identifier] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    attempt: BackPatchAttemptResult | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    attempt_id: Identifier | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @property
    def emitted_events(self) -> list[WorldEvent]:
        return self.proposed_events


class BackPatchForeshadowingEdge(Contract):
    patch_id: Identifier
    target_chapter: Positive
    origin_chapter: Positive
    setup_ids: list[Identifier] = Field(default_factory=list)


class PayoffBinding(Contract):
    clue_id: Identifier
    resolve_chapter: Positive


class ForeshadowingEdge(Contract):
    source_chapter: Positive
    target_chapter: Positive | None = None
    clue_id: Identifier
    payoff_debt_id: str | None = None


class DirectorState(Contract):
    book_id: Identifier
    volume_no: Positive
    payoff_bank: dict[str, PayoffDebtRecord] = Field(default_factory=dict)
    tactics_history: dict[int, list[str]] = Field(default_factory=dict)
    pending_daemon_moves: list[DaemonMoveProposal] = Field(default_factory=list)
    last_triggered_chapter: dict[str, int] = Field(
        default_factory=dict, exclude_if=lambda v: not v
    )
    foreshadowing_edges: list[ForeshadowingEdge] = Field(default_factory=list)


class SceneIR(Contract):
    scene_no: Positive
    pov_char_id: str | None = None
    cast_ids: list[str] = Field(default_factory=list)
    region: str = ""
    location: str = ""
    goal: str = ""
    obstacle: str = ""
    turn: str = ""
    exit_state: str = ""
    entry_physical_state: str = Field(default="", exclude_if=lambda v: not v)
    exit_physical_state: str = Field(default="", exclude_if=lambda v: not v)
    physical_blocking: str = Field(default="", exclude_if=lambda v: not v)
    key_dialogue_beats: list[str] = Field(
        default_factory=list, exclude_if=lambda v: not v
    )
    concrete_details: list[str] = Field(
        default_factory=list, exclude_if=lambda v: not v
    )
    events: list[WorldEvent] = Field(default_factory=list)
    back_patch_directives: list[BackPatchDirective] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    key_dialogue: list[str] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )


class CollisionOutcome(Contract):
    collision_id: Identifier
    status: DaemonTerminalStatus
    scene_nos: list[Positive] = Field(default_factory=list)
    realization_event_ids: list[Identifier] = Field(default_factory=list)
    reason: str = ""


class ChapterIR(Contract):
    resolved_collisions: list[CollisionOutcome] = Field(
        default_factory=list, exclude_if=lambda v: not v
    )
    chapter_no: Positive
    lifecycle: ChapterLifecycle = "DRAFT_IR"
    title: str = ""
    goal: str = ""
    ending_hook: str = ""
    scenes: list[SceneIR] = Field(default_factory=list)
    events: list[WorldEvent] = Field(default_factory=list)
    offscreen_events: list[WorldEvent] = Field(
        default_factory=list, exclude_if=lambda v: not v
    )
    ir_revision: Positive = Field(default=1, exclude_if=lambda value: value == 1)
    chapter_mode: str = Field(default="", exclude_if=lambda value: not value)
    setup_ids_planted: list[Identifier] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    payoff_ids_resolved: list[Identifier] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    tactics_tags: list[Identifier] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )

    def ordered_events(self) -> list[WorldEvent]:
        return sorted(
            [
                *self.offscreen_events,
                *self.events,
                *(event for scene in self.scenes for event in scene.events),
            ],
            key=lambda event: event.seq_in_chapter,
        )

    @model_validator(mode="after")
    def _bind_timeline(self) -> "ChapterIR":
        if any(
            event.origin != "OFF_SCREEN_DAEMON" or event.scene_no is not None
            for event in self.offscreen_events
        ):
            raise ValueError(
                "offscreen_events require unscoped OFF_SCREEN_DAEMON events"
            )
        scene_numbers = {scene.scene_no for scene in self.scenes}
        if len(scene_numbers) != len(self.scenes):
            raise ValueError("scene numbers must be unique within a chapter")
        for scene in self.scenes:
            bound = []
            for event in scene.events:
                if event.scene_no not in (None, scene.scene_no):
                    raise ValueError("event scene differs from its enclosing scene")
                bound.append(
                    event
                    if event.scene_no is not None
                    else event.model_copy(update={"scene_no": scene.scene_no})
                )
            scene.events = sorted(bound, key=lambda event: event.seq_in_chapter)
        self.scenes = sorted(self.scenes, key=lambda scene: scene.scene_no)
        self.events = sorted(self.events, key=lambda event: event.seq_in_chapter)
        events = self.ordered_events()
        if any(event.chapter_no != self.chapter_no for event in events):
            raise ValueError("event chapter differs from its enclosing chapter")
        if len({event.seq_in_chapter for event in events}) != len(events):
            raise ValueError("event sequence must be unique within a chapter")
        scoped = [event.scene_no for event in events if event.scene_no is not None]
        if not set(scoped) <= scene_numbers or scoped != sorted(scoped):
            raise ValueError("scoped events must follow the chapter scene order")
        return self


class VolumeAST(Contract):
    book_id: Identifier
    volume_no: Positive
    ast_revision: Positive = 1
    base_world_chapter: Nonnegative = 0
    status: VolumeCompilationStatus = "DRAFT"
    roadmap: dict[str, JsonValue] = Field(default_factory=dict)
    chapters: list[ChapterIR] = Field(default_factory=list)
    foreshadowing_edges: list[ForeshadowingEdge | BackPatchForeshadowingEdge] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )

    @property
    def chapter_start(self) -> int:
        return (
            self.chapters[0].chapter_no
            if self.chapters
            else self.base_world_chapter + 1
        )

    @property
    def chapter_end(self) -> int:
        return (
            self.chapters[-1].chapter_no if self.chapters else self.base_world_chapter
        )

    def replay_input_sha256(self) -> str:
        return canonical_sha256(self.model_dump(mode="json", exclude={"status"}))

    @model_validator(mode="after")
    def _unique_timeline(self) -> "VolumeAST":
        chapters = {chapter.chapter_no for chapter in self.chapters}
        if len(chapters) != len(self.chapters) or any(
            chapter <= self.base_world_chapter for chapter in chapters
        ):
            raise ValueError("chapter numbers must be unique and follow the base world")
        ids = [
            event.event_id
            for chapter in self.chapters
            for event in chapter.ordered_events()
        ]
        if len(ids) != len(set(ids)):
            raise ValueError("event IDs must be unique within a volume revision")
        self.chapters = sorted(self.chapters, key=lambda chapter: chapter.chapter_no)
        return self


class DaemonProfile(Contract):
    daemon_id: Identifier
    actor_id: Identifier
    faction_id: str | None = None
    objective: str = ""
    constraints: list[str] = Field(default_factory=list)
    watched_entities: list[str] = Field(default_factory=list)
    watched_regions: list[Region] = Field(
        default_factory=list, exclude_if=lambda v: not v
    )
    trigger_conditions: list[str] = Field(default_factory=list)
    trigger_interval_chapters: Positive = 3


class ChapterBeatSpec(Contract):
    chapter_no: Positive
    working_title: Identifier
    chapter_mode: ChapterMode
    core_conflict: str = Field(min_length=1, max_length=120)
    payoff_tier: Literal["micro_win", "mid_climax", "grand_payoff"]
    key_turn: str = Field(min_length=1, max_length=120)
    target_entities: list[str] = Field(default_factory=list)
    active_regions: list[str] = Field(default_factory=list)


class VolumeRoadmap(Contract):
    volume_no: Positive
    chapter_start: Positive
    chapter_end: Positive
    strategy_label: Identifier
    chapters: list[ChapterBeatSpec]
    selection_rationale: str = ""

    @model_validator(mode="after")
    def _check_span(self) -> "VolumeRoadmap":
        if self.chapter_end < self.chapter_start or [
            beat.chapter_no for beat in self.chapters
        ] != list(range(self.chapter_start, self.chapter_end + 1)):
            raise ValueError("roadmap must cover the requested chapters in order")
        return self


class VisibleEvent(Contract):
    chapter_no: Positive
    scene_no: Positive | None = None
    seq_in_chapter: Nonnegative
    op: EventOp | None = None
    observable_tell: str = ""


class VisibleFaction(Contract):
    faction_id: Identifier
    name: str
    region: str
    stance_to_protagonist: str


class FogOfWarView(Contract):
    book_id: Identifier
    as_of_chapter: Nonnegative
    actor: ActorState
    controlled_props: dict[str, PropRecord] = Field(default_factory=dict)
    controlled_resources: dict[str, StoredBalance] = Field(default_factory=dict)
    public_faction: VisibleFaction | None = None
    observations: list[VisibleEvent] = Field(default_factory=list)
    beliefs: list[EpistemicEdge] = Field(default_factory=list)
    fog_of_war_sha256: str


class ReplayViolation(Contract):
    chapter_no: Positive
    scene_no: Positive | None = None
    code: str
    detail: str
    event_id: str | None = None


class ChapterSnapshotMeta(Contract):
    elapsed_days: Nonnegative
    event_count: Nonnegative
    violation_count: Nonnegative
    world_sha256: str


class AutoTravelRecord(Contract):
    chapter_no: Positive
    scene_no: Positive
    event_id: Identifier
    origin_regions: dict[str, str]
    destination_region: Identifier
    elapsed_days_delta: Positive


class ReplayReport(Contract):
    auto_travel_records: list[AutoTravelRecord] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    final_state: WorldState
    violations: list[ReplayViolation] = Field(default_factory=list)
    is_clean: bool
    elapsed_ms: Annotated[float, Field(ge=0)]
    chapter_snapshots_meta: dict[int, ChapterSnapshotMeta] = Field(default_factory=dict)
    ast_sha256: str | None = None
    base_world_sha256: str | None = None
    blueprint_sha256: str | None = None


class BackPatchAttemptResult(Contract):
    patch_id: Identifier
    origin_chapter: Positive
    target_chapter: Positive
    target_scene_no: Positive | None = None
    tier: BackPatchTier
    status: BackPatchStatus
    affected_chapters: list[int] = Field(default_factory=list)
    violations_introduced: list[ReplayViolation] = Field(default_factory=list)
    downgrade_suggestion: str = ""


class BackPatchBatchReport(Contract):
    initial_ast_revision: Positive
    final_ast_revision: Positive
    applied_count: Nonnegative
    rejected_count: Nonnegative
    results: list[BackPatchAttemptResult]
    final_replay_report: ReplayReport


class WakeupEventSummary(Contract):
    event_id: Identifier
    chapter_no: Positive
    scene_no: Positive | None = None
    op: EventOp
    region: str = ""


class WakeupCandidate(Contract):
    entity_id: Identifier
    entity_type: EntityKind
    last_active_chapter: Nonnegative
    wakeup_reason: str
    path: list[str]
    last_exit_state: dict[str, JsonValue]
    recent_events: list[WakeupEventSummary] = Field(default_factory=list)
