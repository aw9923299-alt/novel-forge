"""INVARIANT: Daemons see scoped observations and can only propose future moves."""

from collections.abc import Iterable
from decimal import Decimal, InvalidOperation
from pathlib import Path
from urllib.parse import quote

from pydantic import Field, field_validator, model_validator

from novel_forge.v2.llm_port import LLMClient
from novel_forge.v2.models import BookBlueprint

from .blueprint_bridge import blueprint_truth_windows
from .epistemic_guard import effect_digest, event_entity_fields
from .models import (
    ArbitrationDecision,
    ChapterIR,
    CollisionOutcome,
    Contract,
    DaemonExecutionMode,
    DaemonMoveProposal,
    DaemonProfile,
    DaemonTrigger,
    DaemonTurnRecord,
    DaemonVisibility,
    DirectorState,
    Identifier,
    Positive,
    VolumeAST,
    WorldEvent,
    WorldState,
    canonical_sha256,
    add_resource_amounts,
)
from .preflight import check_collision_outcomes
from .prompting import (
    DEFAULT_PROMPTS,
    normalize_event_payload,
    parse_output,
    render_prompt,
    validation_detail,
)
from .storage import VNextStore
from .world_engine import FogOfWarProjector, WorldEngine

_OPPOSITION = ("反派", "对手", "主谋", "合谋", "宿敌", "敌首", "antagonist", "rival")
_LEADERSHIP = ("首领", "掌事", "帮主", "领袖", "掌权", "leader", "boss")


def derive_default_daemons(blueprint: BookBlueprint) -> list[DaemonProfile]:
    lead = next(
        (
            character.char_id
            for character in blueprint.characters
            if (
                character.char_id == "CHAR-01"
                or "主角" in character.role
                or "protagonist" in character.role.lower()
            )
        ),
        blueprint.characters[0].char_id if blueprint.characters else None,
    )
    named_factions = (
        blueprint.initial_genre_facets.factions
        if blueprint.initial_genre_facets
        else {}
    )
    opposition, leaders = [], []
    for character in blueprint.characters:
        if character.char_id == lead:
            continue
        faction = next(
            (
                item.faction_id
                for key, item in sorted(named_factions.items())
                if key in character.initial_relationships or item.name in character.role
            ),
            None,
        )
        role = character.role.lower()
        watched = {character.initial_location, faction} | {
            prop.prop_id
            for prop in blueprint.key_props
            if prop.holder_id == character.char_id
            or prop.location == character.initial_location
        }
        profile = DaemonProfile(
            daemon_id=f"daemon:{character.char_id}",
            actor_id=character.char_id,
            faction_id=faction,
            objective=character.desire,
            watched_entities=sorted(value for value in watched if value),
        )
        if any(marker in role for marker in _OPPOSITION):
            opposition.append(profile)
        elif faction or any(marker in role for marker in _LEADERSHIP):
            leaders.append(profile)
    return opposition or leaders[:2]


def select_triggered_daemons(
    chapter_no: int,
    chapter_ir: ChapterIR,
    world_state: WorldState,
    daemons: Iterable[DaemonProfile],
    last_triggered_chapter: dict[str, int],
) -> list[tuple[DaemonProfile, DaemonTrigger]]:
    if chapter_ir.chapter_no != chapter_no:
        raise ValueError("daemon trigger chapter differs from the IR")
    refs = {
        item
        for event in chapter_ir.ordered_events()
        for item in (*event.entity_refs, event.region)
        if item
    }
    triggered = []
    for daemon in sorted(daemons, key=lambda item: item.daemon_id):
        actor = world_state.actors.get(daemon.actor_id)
        last = last_triggered_chapter.get(daemon.daemon_id, 0)
        if actor is None or actor.status in {"DEAD", "CAPTURED"} or last >= chapter_no:
            continue
        if refs.intersection(daemon.watched_entities):
            triggered.append((daemon, "EVENT_INTERRUPT"))
        elif chapter_no - last >= daemon.trigger_interval_chapters:
            triggered.append((daemon, "PERIODIC_TICK"))
    return triggered


def normalized_daemon_events(proposal: DaemonMoveProposal) -> list[WorldEvent]:
    covert = proposal.visibility == "COVERT_OFFSCREEN"
    tell = proposal.observable_tell.strip() or next(
        (
            event.observable_tell.strip()
            for event in proposal.planned_events
            if event.observable_tell.strip()
        ),
        "",
    )
    return [
        WorldEvent.model_validate(
            {
                **event.model_dump(),
                **(
                    {
                        "operation_id": proposal.operation_id,
                        "effect_id": event.effect_id or event.event_id,
                    }
                    if proposal.operation_id
                    else {}
                ),
                "actor_id": (
                    proposal.executor_id
                    if proposal.execution_mode == "DELEGATED_AGENT"
                    else None
                )
                if (
                    proposal.execution_mode != "SELF"
                    and event.actor_id == proposal.initiator_id
                    and event.op not in {"MOVE_ACTOR", "ACTOR_STATUS"}
                )
                else event.actor_id,
                "chapter_no": proposal.execute_at_chapter,
                "scene_no": None,
                "origin": "OFF_SCREEN_DAEMON" if covert else "ON_SCREEN",
                "observable_tell": event.observable_tell.strip() or tell,
            }
        )
        for event in sorted(
            proposal.planned_events, key=lambda item: item.seq_in_chapter
        )
    ]


def _available_balances(owner, balances, reserved):
    return {
        key: str(
            add_resource_amounts(
                Decimal(str(balance)),
                reserved.get((owner, key), Decimal(0)).copy_negate(),
            )
        )
        for key, balance in balances.items()
    }


def _claims(proposal):
    # A credit inside the same atomic proposal may fund a later debit. Reserve its
    # peak shortfall; credits from *other* unexecuted proposals are unavailable.
    props, costs, net = set(), {}, {}
    for event in sorted(proposal.planned_events, key=lambda item: item.seq_in_chapter):
        p = event.payload
        if event.op in {"TRANSFER_PROP", "PLANT_LATENT_PROP"} and isinstance(
            p.get("prop_id"), str
        ):
            props.add(p["prop_id"])
        if event.op != "MUTATE_RESOURCE":
            continue
        owner, key = p.get("owner_id"), p.get("resource_key")
        if not isinstance(owner, str) or not isinstance(key, str):
            continue
        try:
            delta = Decimal(str(p.get("delta")))
        except InvalidOperation:
            continue  # WorldEngine rejects the malformed event before reservation.
        if delta.is_finite():
            account = (owner, key)
            net[account] = add_resource_amounts(net.get(account, Decimal(0)), delta)
            if net[account] < 0:
                costs[account] = max(
                    costs.get(account, Decimal(0)), net[account].copy_abs()
                )
    return props, costs


def _reserve(proposal, reserved_props, reserved_resources):
    props, costs = _claims(proposal)
    for prop in props:
        reserved_props[prop] = proposal.operation_id or proposal.turn_id
    for key, cost in costs.items():
        reserved_resources[key] = add_resource_amounts(
            reserved_resources.get(key, Decimal(0)), cost
        )


def _reservation_conflict(proposal, world, reserved_props, reserved_resources):
    props, costs = _claims(proposal)
    if props.intersection(reserved_props):
        return ArbitrationDecision(
            status="REJECTED_CONFLICT", reason="道具已被另一笔未完成的行动预约。"
        )
    for (owner, key), cost in costs.items():
        balance = Decimal(str(world.resources.get(owner, {}).get(key, 0)))
        if (
            add_resource_amounts(cost, reserved_resources.get((owner, key), Decimal(0)))
            > balance
        ):
            return ArbitrationDecision(
                status="REJECTED_RESOURCE",
                reason="INSUFFICIENT_RESOURCE: 可用余额不足以覆盖已有预约与本次扣款。",
            )
    return None


def _executor_error(move, world, profiles):
    if move.execution_mode == "PRE_DEPLOYED_TRAP":
        return ""
    if move.execution_mode == "DELEGATED_AGENT":
        who = move.executor_id
    else:
        who = (
            move.initiator_id
            or profiles.get(move.daemon_id)
            or move.daemon_id.removeprefix("daemon:")
        )
    actor = world.actors.get(who)
    if actor is None or actor.status in {"DEAD", "CAPTURED"}:
        return f"EXECUTOR_UNAVAILABLE: {who} {actor.status if actor else 'UNKNOWN'}"
    return ""


def prepare_due_moves(moves, world, blueprint, number, volume_end, profiles):
    """Recheck complete proposals in a scratch prefix before exposing due effects to Pass 1."""
    actors = {p.daemon_id: p.actor_id for p in profiles}
    projected = world.model_copy(deep=True)
    accepted, cancelled = [], []
    reserved_props, reserved_resources = {}, {}
    windows = blueprint_truth_windows(blueprint) if blueprint else {}
    for move in sorted(
        moves, key=lambda m: (m.triggered_at_chapter, m.daemon_id, m.turn_id)
    ):
        if move.status != "RESERVED" or move.arbitration_status == "REJECTED":
            continue
        if move.visibility != "COVERT_OFFSCREEN" and not move.collision_id:
            move.collision_id = f"collision:{move.operation_id or move.turn_id}"
        reason = _executor_error(move, projected, actors)
        if not reason and move.initiator_id:
            initiator = projected.actors.get(move.initiator_id)
            for event in move.planned_events:
                if event.op == "MUTATE_RESOURCE":
                    owner = event.payload.get("owner_id")
                    if owner != move.initiator_id and not (
                        initiator
                        and owner == initiator.faction_id
                        and owner in projected.factions
                    ):
                        reason = (
                            "RESOURCE_AUTHORIZATION_LOST: 执行时缺少该账户的支配权。"
                        )
                        break
        if not reason:
            decision = DaemonArbitrator.arbitrate(
                move,
                projected,
                blueprint,
                number - 1,
                volume_end,
                reserved_props=reserved_props,
                reserved_resources=reserved_resources,
            )
            if not decision.accepted:
                reason = decision.reason
        if reason:
            move.status, move.terminal_reason = "CANCELLED", reason
            cancelled.append(move)
            continue
        if move.visibility == "COVERT_OFFSCREEN":
            # The same sandbox-validated events are applied in this prefix for the next due proposal.
            for event in normalized_daemon_events(move):
                WorldEngine.apply_event(projected, event, windows)
        else:
            _reserve(move, reserved_props, reserved_resources)
        accepted.append(move)
    return accepted, cancelled


def _collision_contract(move):
    return {
        "collision_id": move.collision_id,
        "operation_id": move.operation_id,
        "effects": [
            {
                "op": event.op,
                "entities": sorted(set(event_entity_fields(event).values())),
                "effect_digest": effect_digest(event),
                "effect_id": event.effect_id or event.event_id,
            }
            for event in normalized_daemon_events(move)
        ],
    }


def collision_violations(chapter, moves, cancelled=(), *, bind=False):
    obligations = [_collision_contract(move) for move in moves if move.collision_id]
    obligations.extend(
        {**_collision_contract(move), "terminal_reason": move.terminal_reason}
        for move in cancelled
        if move.collision_id
    )
    return check_collision_outcomes(chapter, obligations, bind=bind)


def record_settlements(ast, chapter, accepted, cancelled):
    outcomes = {row.collision_id: row for row in chapter.resolved_collisions}
    contracts, records = [], []
    for move in [*accepted, *cancelled]:
        if move.collision_id:
            contract = _collision_contract(move)
            if move.status == "CANCELLED":
                contract["terminal_reason"] = move.terminal_reason
            contracts.append(contract)
        if move.status == "RESERVED":
            outcome = outcomes.get(move.collision_id)
            move.status = outcome.status if outcome else "EXECUTED"
            move.terminal_reason = outcome.reason if outcome else ""
        records.append(
            {
                key: getattr(move, key)
                for key in (
                    "operation_id",
                    "collision_id",
                    "daemon_id",
                    "status",
                    "terminal_reason",
                )
            }
        )
    if contracts:
        ast.roadmap.setdefault("daemon_collision_obligations", {})[
            str(chapter.chapter_no)
        ] = contracts
    if records:
        ast.roadmap.setdefault("daemon_settlements", {})[str(chapter.chapter_no)] = (
            records
        )


def append_host_cancellations(chapter, cancelled):
    chapter.resolved_collisions.extend(
        CollisionOutcome(
            collision_id=move.collision_id,
            status="CANCELLED",
            reason=move.terminal_reason,
        )
        for move in cancelled
        if move.collision_id
    )


class DaemonArbitrator:
    @staticmethod
    def arbitrate(
        proposal: DaemonMoveProposal,
        world_state: WorldState,
        blueprint: BookBlueprint | None,
        current_chapter: int,
        volume_end: int,
        *,
        reserved_props=None,
        reserved_resources=None,
    ) -> ArbitrationDecision:
        execute = proposal.execute_at_chapter
        if execute is None or not current_chapter < execute <= volume_end:
            return ArbitrationDecision(
                status="REJECTED_WINDOW", reason="执行章必须在本章之后且不超出本卷。"
            )
        covert = proposal.visibility == "COVERT_OFFSCREEN"
        if covert and not (
            proposal.observable_tell.strip()
            or any(event.observable_tell.strip() for event in proposal.planned_events)
        ):
            return ArbitrationDecision(
                status="REJECTED_GUARDRAIL", reason="离屏行动须留下可观察的物理痕迹。"
            )
        if covert and not proposal.planned_events:
            return ArbitrationDecision(
                status="REJECTED_INVALID", reason="离屏行动须有可执行事件。"
            )
        if conflict := _reservation_conflict(
            proposal, world_state, reserved_props or {}, reserved_resources or {}
        ):
            return conflict
        events = normalized_daemon_events(proposal)
        if len({event.event_id for event in events}) != len(events) or len(
            {event.seq_in_chapter for event in events}
        ) != len(events):
            return ArbitrationDecision(
                status="REJECTED_INVALID", reason="事件 ID 与顺序必须唯一。"
            )
        windows = blueprint_truth_windows(blueprint) if blueprint else {}
        protected = (
            {"CHAR-01", *(character.char_id for character in blueprint.characters)}
            if blueprint
            else {"CHAR-01"}
        )
        sandbox = world_state.model_copy(deep=True)
        for index, event in enumerate(events, 1):
            actor_id = event.payload.get("actor_id", event.actor_id)
            if (
                execute < volume_end
                and event.op == "ACTOR_STATUS"
                and event.payload.get("status") == "DEAD"
                and isinstance(actor_id, str)
                and actor_id in protected
            ):
                return ArbitrationDecision(
                    status="REJECTED_GUARDRAIL",
                    reason=f"事件 {index} 不得在非终章杀死核心角色。",
                )
            errors = WorldEngine.apply_event(sandbox, event, windows)
            if errors:
                code = errors[0].code
                status = (
                    "REJECTED_RESOURCE"
                    if code == "INSUFFICIENT_RESOURCE"
                    else "REJECTED_GUARDRAIL"
                )
                return ArbitrationDecision(
                    status=status,
                    reason=f"planned_events[{index - 1}].payload 未通过 {code}，请缩减或修改该动作。",
                )
        return ArbitrationDecision(
            status="ACCEPTED_OFFSCREEN" if covert else "ACCEPTED_COLLISION"
        )


class _Move(Contract):
    execution_mode: DaemonExecutionMode = "SELF"
    executor_id: Identifier | None = None

    @model_validator(mode="after")
    def _executor_required(self):
        if (
            self.execution_mode == "DELEGATED_AGENT"
            and not (self.executor_id or "").strip()
        ):
            raise ValueError("DELEGATED_AGENT requires executor_id")
        return self

    execute_at_chapter: Positive
    visibility: DaemonVisibility
    rationale: str
    planned_events: list[WorldEvent] = Field(min_length=1, max_length=2)
    observable_tell: str = ""

    @model_validator(mode="before")
    @classmethod
    def _strip_response_format_marker(cls, value):
        if isinstance(value, dict) and value.get("type") == "json_object":
            # COMPATIBILITY: DeepSeek can echo its transport response format.
            return {key: item for key, item in value.items() if key != "type"}
        return value

    @field_validator("planned_events", mode="before")
    @classmethod
    def _normalize_payloads(cls, value):
        if not isinstance(value, list):
            return value
        return [
            normalize_event_payload({**item, "event_id": "pending"})
            if isinstance(item, dict)
            else item
            for item in value
        ]


class DaemonRuntime:
    def __init__(
        self,
        llm_port: LLMClient,
        fog_projector: FogOfWarProjector,
        arbitrator: DaemonArbitrator,
        store: VNextStore,
        prompts_dir: Path = DEFAULT_PROMPTS,
    ) -> None:
        self.llm_port = llm_port
        self.fog_projector = fog_projector
        self.arbitrator = arbitrator
        self.store = store
        self.prompts_dir = Path(prompts_dir)

    def tick_after_chapter(
        self,
        volume_ast: VolumeAST,
        chapter_no: int,
        world_state: WorldState,
        director_state: DirectorState,
        daemons: Iterable[DaemonProfile],
        blueprint: BookBlueprint | None = None,
        max_retries: int = 1,
    ) -> list[DaemonTurnRecord]:
        if (
            world_state.book_id != volume_ast.book_id
            or world_state.as_of_chapter != chapter_no
            or (director_state.book_id, director_state.volume_no)
            != (volume_ast.book_id, volume_ast.volume_no)
        ):
            raise ValueError(
                "daemon turn inputs must share a book, volume and world checkpoint"
            )
        if chapter_no >= volume_ast.chapter_end:
            return []
        chapter = next(
            chapter
            for chapter in volume_ast.chapters
            if chapter.chapter_no == chapter_no
        )
        events = [
            event
            for item in volume_ast.chapters
            if chapter_no - 2 <= item.chapter_no <= chapter_no
            for event in item.ordered_events()
        ]
        records = []
        reserved_props: dict[str, str] = {}
        reserved_resources: dict[tuple[str, str], Decimal] = {}
        for waiting in director_state.pending_daemon_moves:
            if (
                waiting.status == "RESERVED"
                and waiting.arbitration_status != "REJECTED"
                and waiting.execute_at_chapter
                and waiting.execute_at_chapter > chapter_no
            ):
                _reserve(waiting, reserved_props, reserved_resources)
        for daemon, trigger in select_triggered_daemons(
            chapter_no,
            chapter,
            world_state,
            daemons,
            director_state.last_triggered_chapter,
        ):
            view = self.fog_projector.project_view(
                world_state,
                daemon.actor_id,
                events,
                set(daemon.watched_entities),
                watched_regions=set(daemon.watched_regions),
            )
            # SECURITY: Also redact protected literals in operator-authored daemon objectives and constraints.
            believed = {edge.believed_content for edge in view.beliefs}
            protected = set(world_state.facts.values()) - believed

            def safe(text: str) -> str:
                return (
                    ""
                    if any(secret and secret in text for secret in protected)
                    else text
                )

            # Share only an actor's registered faction account. No other actor balance is exposed.
            faction_id = view.public_faction.faction_id if view.public_faction else None
            faction_balances = (
                {
                    key: value
                    for key, value in world_state.resources.get(faction_id, {}).items()
                    if safe(key)
                }
                if faction_id
                else {}
            )
            resource_accounts = {daemon.actor_id: view.controlled_resources}
            if faction_balances:
                resource_accounts[faction_id] = faction_balances
            # A daemon can name people it met in a scene without consulting the full cast roster.
            encountered = {
                member
                for scene in chapter.scenes
                if daemon.actor_id in scene.cast_ids
                for member in scene.cast_ids
            }
            scope = {
                "actor_ids": sorted(encountered | {daemon.actor_id}),
                "prop_ids": sorted(view.controlled_props),
                "faction_ids": [view.public_faction.faction_id]
                if view.public_faction
                else [],
                "fact_ids": sorted(edge.fact_id for edge in view.beliefs),
            }
            retry = None
            for number in range(1, 2 + min(max(max_retries, 0), 1)):
                context = {
                    "fog": view.model_dump(mode="json"),
                    "controlled_resource_balances": view.model_dump(mode="json")[
                        "controlled_resources"
                    ],
                    "legal_entity_ids": scope,
                    "available_faction_account": {
                        "owner_id": faction_id,
                        "balances": _available_balances(
                            faction_id, faction_balances, reserved_resources
                        ),
                    }
                    if faction_balances
                    else {},
                    "available_props": sorted(
                        set(view.controlled_props) - reserved_props.keys()
                    ),
                    "available_resource_balances": _available_balances(
                        daemon.actor_id, view.controlled_resources, reserved_resources
                    ),
                    "objective": safe(daemon.objective),
                    "constraints": [safe(text) for text in daemon.constraints],
                    "trigger": trigger,
                    "execution_window": [chapter_no + 1, volume_ast.chapter_end],
                    "feedback": retry,
                }
                system, user = render_prompt(
                    self.prompts_dir, "daemon_move", context, events=True
                )
                evidence = {
                    "stage": "vnext_daemon",
                    "provider": getattr(self.llm_port, "provider", "unknown"),
                    "system_sha256": canonical_sha256(system),
                    "user_sha256": canonical_sha256(user),
                    "attempt_no": number,
                }
                proposal_data = {}
                transport_failed = False
                try:
                    reply = self.llm_port.complete(
                        system,
                        user,
                        stage="vnext_daemon",
                        json_mode=True,
                        temperature=0.5,
                    )
                    evidence.update(
                        model=reply.model,
                        output_sha256=canonical_sha256(reply.text),
                        prompt_tokens=reply.prompt_tokens,
                        completion_tokens=reply.completion_tokens,
                    )
                    move = parse_output(reply.text, _Move)
                    proposal_data = move.model_dump(exclude={"planned_events"})
                    # INVARIANT: Escaping the full daemon ID avoids aliases between slugs.
                    namespace = f"dm:{quote(daemon.daemon_id, safe='')}:ch{chapter_no}_to_{move.execute_at_chapter}:a{number}"
                    proposal_data["operation_id"] = namespace
                    proposal_data["proposed_events"] = [
                        event.model_copy(
                            update={
                                "event_id": f"{namespace}:{index}",
                                "operation_id": namespace,
                                "effect_id": f"{namespace}:{index}",
                                "references_operation_id": None,
                            }
                        )
                        for index, event in enumerate(move.planned_events, 1)
                    ]
                except (ValueError, RecursionError) as error:
                    evidence["validation"] = validation_detail(error)
                except RuntimeError as error:
                    evidence["validation"] = type(error).__name__
                    transport_failed = True
                proposal = DaemonMoveProposal(
                    turn_id=f"{daemon.daemon_id}:{chapter_no}:{number}",
                    daemon_id=daemon.daemon_id,
                    initiator_id=daemon.actor_id,
                    triggered_at_chapter=chapter_no,
                    trigger_reason=trigger,
                    fog_of_war_sha256=view.fog_of_war_sha256,
                    call_evidence=evidence,
                    **proposal_data,
                )
                if not proposal_data:
                    decision = ArbitrationDecision(
                        status="REJECTED_INVALID", reason="提案 JSON 校验失败。"
                    )
                elif error := _executor_error(proposal, world_state, {}):
                    decision = ArbitrationDecision(
                        status="REJECTED_GUARDRAIL", reason=error
                    )
                elif any(
                    event.op == "MUTATE_RESOURCE"
                    and (
                        not isinstance(event.payload.get("owner_id"), str)
                        or not isinstance(event.payload.get("resource_key"), str)
                        or event.payload["resource_key"]
                        not in resource_accounts.get(event.payload["owner_id"], {})
                    )
                    for event in proposal.planned_events
                ):
                    decision = ArbitrationDecision(
                        status="REJECTED_RESOURCE",
                        reason="MUTATE_RESOURCE.payload.owner_id / resource_key 须匹配自己的可控资源或已列出的所属势力账户。",
                    )
                else:
                    decision = self.arbitrator.arbitrate(
                        proposal,
                        world_state,
                        blueprint,
                        chapter_no,
                        volume_ast.chapter_end,
                        reserved_props=reserved_props,
                        reserved_resources=reserved_resources,
                    )
                proposal.status = "RESERVED" if decision.accepted else "PROPOSED"
                if decision.accepted:
                    _reserve(proposal, reserved_props, reserved_resources)
                    if proposal.visibility != "COVERT_OFFSCREEN":
                        proposal.collision_id = f"collision:{proposal.operation_id}"
                proposal.decision = decision
                proposal.arbitration_status = (
                    "ACCEPTED" if decision.accepted else "REJECTED"
                )
                self.store.save_daemon_turn(
                    volume_ast.book_id,
                    volume_ast.volume_no,
                    volume_ast.ast_revision,
                    proposal,
                )
                records.append(
                    DaemonTurnRecord(
                        proposal=proposal, decision=decision, attempt_no=number
                    )
                )
                if decision.accepted:
                    director_state.pending_daemon_moves.append(proposal)
                    break
                if transport_failed:
                    break
                retry = {
                    "status": decision.status,
                    "reason": safe(decision.reason),
                    "field_errors": safe(str(evidence.get("validation", ""))),
                }
            director_state.last_triggered_chapter[daemon.daemon_id] = chapter_no
        return records
