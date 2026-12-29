"""Instruction Direction axis: episodes per stacking direction, the last-frame outcome check, and the rollout runs' directions.

An episode (or run) asks for a requirement's direction when its task text (or
instruction) contains a phrase of the moved object before a phrase of the
base object (whole words, case-insensitive): "pick up the pink cup and place
it on the blue cup" asks for pink -> blue. Every direction needs at least
minEpisodesPerDirection episodes to be seen. In every episode that asks for
it, the last frame must show the moved object within maxFinalOffset (m,
horizontal) of the base object and at least minHeightAbove (m) higher;
otherwise the demonstration does not do what its own task text says.
A rollout run is covered on this axis when the direction it asks for is seen.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

from rdflib import RDF, Graph, Literal, URIRef

from ...graph import CP, index_literal
from ...verifier import AxisCheck, AxisComparison, Finding, ReportTable, pct, rate

UNRECOGNIZED = "(unrecognized)"

REQUIREMENTS_QUERY = """
SELECT ?req ?moved ?base ?min ?off ?h WHERE {
    ?dataset cp:hasGeneralizationAxis ?axis .
    ?axis cp:hasRequirement ?req .
    ?req a cp:StackDirectionRequirement ; cp:hasMovedObject ?m ; cp:hasBaseObject ?b ;
         cp:minEpisodesPerDirection ?min ; cp:maxFinalOffset ?off ; cp:minHeightAbove ?h .
    ?m cp:name ?moved . ?b cp:name ?base .
}
"""

RUN_TEXTS_QUERY = """
SELECT ?run ?index ?status ?text WHERE {
    ?rollout cp:hasRun ?run .
    ?run cp:index ?index ; cp:status ?status .
    FILTER (?status IN ("succeeded", "failed"))
    OPTIONAL { ?run cp:taskDescription ?text }
}
"""

XYZ = tuple[float, float, float]


def first_match(text: str, phrases: list[str]) -> int | None:
    """Start of the earliest whole-word, case-insensitive match of any phrase, or None."""
    starts = []
    for phrase in phrases:
        words = r"\s+".join(re.escape(w) for w in phrase.split())
        m = words and re.search(rf"(?<![A-Za-z0-9]){words}(?![A-Za-z0-9])", text, flags=re.IGNORECASE)
        if m:
            starts.append(m.start())
    return min(starts, default=None)


@dataclass
class Requirement:
    iri: URIRef
    moved: str
    base: str
    moved_phrases: list[str]
    base_phrases: list[str]
    min_episodes: int
    max_offset: float
    min_height: float

    @property
    def label(self) -> str:
        return f"{self.moved} -> {self.base}"

    def asks(self, text: str | None) -> bool:
        """Whether ``text`` names the moved object before the base object."""
        if not text:
            return False
        m, b = first_match(text, self.moved_phrases), first_match(text, self.base_phrases)
        return m is not None and b is not None and m < b

    def follows(self, moved: XYZ | None, base: XYZ | None) -> tuple[bool, float, float]:
        """(outcome matches, horizontal offset m, height above m) for last-frame positions."""
        if moved is None or base is None:
            return False, math.nan, math.nan
        off = math.hypot(moved[0] - base[0], moved[1] - base[1])
        up = moved[2] - base[2]
        return off <= self.max_offset and up >= self.min_height, off, up


def requirements(graph: Graph, dataset: URIRef) -> list[Requirement]:
    result = []
    for row in graph.query(REQUIREMENTS_QUERY, initNs={"cp": CP}, initBindings={"dataset": dataset}):
        m = graph.value(row.req, CP.hasMovedObject)
        b = graph.value(row.req, CP.hasBaseObject)
        result.append(
            Requirement(
                row.req, str(row.moved), str(row.base),
                sorted(str(p) for p in graph.objects(m, CP.phrase)), sorted(str(p) for p in graph.objects(b, CP.phrase)),
                int(row["min"]), float(row.off), float(row.h),
            )
        )
    return sorted(result, key=lambda r: r.label)


def classify(reqs: list[Requirement], text: str | None) -> Requirement | None:
    """The single requirement whose direction ``text`` asks for (None when none or several match)."""
    found = [r for r in reqs if r.asks(text)]
    return found[0] if len(found) == 1 else None


def required_objects(graph: Graph, dataset: URIRef) -> set[str]:
    return {n for r in requirements(graph, dataset) for n in (r.moved, r.base)}


def episode_texts(graph: Graph, dataset: URIRef) -> dict[int, str]:
    texts = {}
    for episode in graph.objects(dataset, CP.hasEpisode):
        text = graph.value(episode, CP.taskDescription)
        if text is not None:
            texts[int(graph.value(episode, CP["index"]))] = str(text)
    return texts


def final_positions(graph: Graph, dataset: URIRef) -> dict[int, dict[str, XYZ]]:
    """episode -> object name -> last-frame (x, y, z)."""
    result: dict[int, dict[str, XYZ]] = {}
    for episode in graph.objects(dataset, CP.hasEpisode):
        index = int(graph.value(episode, CP["index"]))
        for node in graph.objects(episode, CP.hasFinalPosition):
            xyz = tuple(graph.value(node, p) for p in (CP.positionX, CP.positionY, CP.positionZ))
            if None not in xyz:
                result.setdefault(index, {})[str(graph.value(node, CP.name))] = tuple(float(v) for v in xyz)
    return result


# ---- Dataset check -----------------------------------------------------------


@dataclass
class DirectionCoverage:
    req: Requirement
    episodes: int
    following: int
    offsets_mm: list[float] = field(default_factory=list)


@dataclass
class InstructionDirectionCheck(AxisCheck):
    coverage: list[DirectionCoverage] = field(default_factory=list)
    unrecognized: int = 0
    total: int = 0

    def _rows(self) -> list[list[str]]:
        rows = []
        for c in self.coverage:
            med = sorted(c.offsets_mm)[len(c.offsets_mm) // 2] if c.offsets_mm else math.nan
            rows.append([
                c.req.label, str(c.episodes), str(c.req.min_episodes), "seen" if c.episodes >= c.req.min_episodes else "unseen",
                f"{c.following}/{c.episodes}", f"{med:.1f}",
            ])
        return rows

    def lines(self) -> list[str]:
        lines = [f"{'Direction':<24} {'Episodes':>8} {'Needed':>6}  {'Status':<7} {'Follows':>9} {'Median offset mm':>17}"]
        for r in self._rows():
            lines.append(f"{r[0]:<24} {r[1]:>8} {r[2]:>6}  {r[3]:<7} {r[4]:>9} {r[5]:>17}")
        if self.unrecognized:
            lines.append(f"{UNRECOGNIZED:<24} {self.unrecognized:>8}  not counted")
        counts = [c.episodes for c in self.coverage]
        if counts and max(counts):
            lines.append(f"balance (smallest / largest direction): {min(counts) / max(counts):.2f}")
        lines.append("")
        return lines

    def tables(self) -> list[ReportTable]:
        rows = self._rows()
        if self.unrecognized:
            rows.append([UNRECOGNIZED, str(self.unrecognized), "", "not counted", "", ""])
        counts = [c.episodes for c in self.coverage]
        notes = [f"balance (smallest / largest direction): {min(counts) / max(counts):.2f}"] if counts and max(counts) else []
        return [ReportTable(
            "Instruction Direction: episodes per stacking direction",
            ["Direction", "Episodes", "Needed", "Status", "Follows instruction", "Median final offset (mm)"], rows, notes,
        )]


def check_instruction_direction(graph: Graph, dataset: URIRef, axis: str) -> InstructionDirectionCheck:
    result = InstructionDirectionCheck(axis)
    reqs = requirements(graph, dataset)
    texts = episode_texts(graph, dataset)
    finals = final_positions(graph, dataset)
    by_req: dict[URIRef, DirectionCoverage] = {r.iri: DirectionCoverage(r, 0, 0) for r in reqs}
    wrong: dict[URIRef, list[int]] = {r.iri: [] for r in reqs}
    unrecognized = []
    for index, text in sorted(texts.items()):
        result.total += 1
        req = classify(reqs, text)
        if req is None:
            unrecognized.append(index)
            continue
        cov = by_req[req.iri]
        cov.episodes += 1
        pos = finals.get(index, {})
        ok, off, _ = req.follows(pos.get(req.moved), pos.get(req.base))
        if math.isfinite(off):
            cov.offsets_mm.append(1000 * off)
        if ok:
            cov.following += 1
        else:
            wrong[req.iri].append(index)
    result.unrecognized = len(unrecognized)
    result.coverage = [by_req[r.iri] for r in reqs]
    for req in reqs:
        cov = by_req[req.iri]
        result.derived.add((req.iri, CP.episodeCount, index_literal(cov.episodes)))
        if cov.episodes < req.min_episodes:
            result.findings.append(Finding(
                "Violation", f"direction {req.label} is asked for by {cov.episodes} episode(s); needs at least {req.min_episodes}",
                [str(req.iri)], axis,
            ))
        if wrong[req.iri]:
            result.findings.append(Finding(
                "Violation",
                f"direction {req.label}: {len(wrong[req.iri])} episode(s) do not end with '{req.moved}' stacked on '{req.base}' "
                f"(last frame: horizontal offset > {1000 * req.max_offset:g} mm or less than {1000 * req.min_height:g} mm higher); "
                "the demonstration does not follow its task text",
                [f"{dataset}/episode/{i}" for i in wrong[req.iri]], axis,
            ))
    if unrecognized:
        result.findings.append(Finding(
            "Warning", "the task text asks for none (or more than one) of the spec's directions; these episodes do not count",
            [f"{dataset}/episode/{i}" for i in unrecognized], axis,
        ))
    return result


# ---- Rollout comparison ------------------------------------------------------


@dataclass
class DirectionRunGroup:
    label: str
    episodes: int
    needed: int
    covered: bool
    runs: int = 0
    successes: int = 0


@dataclass
class InstructionDirectionComparison(AxisComparison):
    groups: dict[str, DirectionRunGroup] = field(default_factory=dict)

    def _rows(self) -> list[list[str]]:
        rows = []
        for g in self.groups.values():
            if g.label == UNRECOGNIZED:
                rows.append([g.label, "", "", "not counted", f"{g.successes}/{g.runs}"])
            else:
                rows.append([g.label, str(g.episodes), str(g.needed), "seen" if g.covered else "unseen", f"{g.successes}/{g.runs}"])
        return rows

    def _note(self) -> str:
        cov = [g for g in self.groups.values() if g.covered]
        other = [g for g in self.groups.values() if not g.covered]
        n_cov, n_other = sum(g.runs for g in cov), sum(g.runs for g in other)
        return (f"covered: {n_cov}/{n_cov + n_other} runs ({pct(n_cov, n_cov + n_other)}); success "
                f"{rate(sum(g.successes for g in cov), n_cov)} seen vs {rate(sum(g.successes for g in other), n_other)} unseen or unrecognized")

    def lines(self) -> list[str]:
        lines = ["per direction: dataset episodes / needed, seen or unseen, rollout successes / runs"]
        for r in self._rows():
            lines.append(f"  {r[0]:<24} {r[1]:>5} / {r[2]:<4} {r[3]:<11} {r[4]}")
        return [*lines, "  " + self._note(), ""]

    def tables(self) -> list[ReportTable]:
        return [ReportTable("Instruction Direction: rollout runs by direction",
                            ["Direction", "Episodes", "Needed", "Status", "Successes / runs"], self._rows(), [self._note()])]

    def hint_lines(self) -> list[str]:
        lines = [
            f"  record more episodes asking for {g.label} (has {g.episodes}, needs {g.needed})"
            for g in self.groups.values() if g.label != UNRECOGNIZED and g.runs and not g.covered
        ]
        return (["Instruction Direction: what to record next:", *lines, ""]) if lines else []


def compare_instruction_direction(graph: Graph, rollout: URIRef, dataset: URIRef, comparison: URIRef, axis: str) -> InstructionDirectionComparison:
    result = InstructionDirectionComparison(axis, {})
    reqs = requirements(graph, dataset)
    if not reqs:
        result.errors.append("The spec has no stack direction requirement; nothing to compare")
        return result
    counts = Counter(r.iri for r in (classify(reqs, t) for t in episode_texts(graph, dataset).values()) if r is not None)
    for req in reqs:
        result.groups[str(req.iri)] = DirectionRunGroup(req.label, counts[req.iri], req.min_episodes, counts[req.iri] >= req.min_episodes)
    result.groups[UNRECOGNIZED] = DirectionRunGroup(UNRECOGNIZED, 0, 0, False)
    runs = [
        (int(row["index"]), row.run, str(row.status) == "succeeded", None if row.text is None else str(row.text))
        for row in graph.query(RUN_TEXTS_QUERY, initNs={"cp": CP}, initBindings={"rollout": rollout})
    ]
    for index, node, succeeded, text in sorted(runs, key=lambda r: r[0]):
        req = classify(reqs, text)
        group = result.groups[str(req.iri) if req else UNRECOGNIZED]
        group.runs += 1
        group.successes += succeeded
        result.run_covered[index] = group.covered
        if req is not None:
            placement = URIRef(f"{comparison}/direction/{node.rsplit('/', 1)[-1]}")
            result.derived.add((comparison, CP.hasPlacement, placement))
            for p, o in ((RDF.type, CP.DirectionPlacement), (CP.ofRun, node), (CP.ofRequirement, req.iri), (CP.covered, Literal(group.covered))):
                result.derived.add((placement, p, o))
    unrec = result.groups[UNRECOGNIZED]
    if unrec.runs:
        result.findings.append(Finding("Warning", f"{unrec.runs} run(s) asked for a direction the spec does not list", [str(dataset)], axis))
    return result
