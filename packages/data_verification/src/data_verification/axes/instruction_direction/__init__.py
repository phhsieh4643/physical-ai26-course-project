"""Instruction Direction axis (Advanced Level): does the dataset demonstrate every stacking direction the task text can ask for, and does every demonstration end the way its own task text says?

The scene is the same for every direction; only the instruction decides
which cup is moved and which is the base ("pick up the pink cup and place it
on the blue cup"). Added for the instructed cup stacking task
(advanced/, task Advanced-CupStacking-Instruct-*).

Files:
  ontology.ttl        InstructionDirectionAxis, its stack direction requirement, final object positions, run placements
  shapes.ttl          SHACL rules on the dataset (task text and last-frame positions present)
  rollout_shapes.ttl  SHACL rules on a rollout (every finished run has its instruction)
  coverage.py         direction per episode, counts, last-frame outcome check (verify) and run groups (compare)
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from rdflib import RDF, Graph, Literal, URIRef

from ...dataset import DatasetError, _shards
from ...graph import CP, decimal_literal
from ...spec_template import number, todo_fields, value_type_errors
from ...verifier import AxisCheck, AxisComparison, Verifier
from .coverage import check_instruction_direction, compare_instruction_direction, required_objects

POSITION_PREFIX = "object_position."


def read_last_frame_positions(root: Path) -> dict[str, dict[int, tuple[float, float, float]]]:
    """``object_position.<name>`` at each episode's last frame (highest frame_index): name -> episode -> xyz."""
    features = json.loads((root / "meta" / "info.json").read_text()).get("features", {})
    keys = sorted(k for k in features if k.startswith(POSITION_PREFIX))
    if not keys:
        return {}
    wanted = ["episode_index", "frame_index", *keys]
    tables = []
    for shard in _shards(root):
        missing = sorted(set(wanted) - set(pq.read_schema(shard).names))
        if missing:
            raise DatasetError(f"{shard.relative_to(root)} is missing columns: {', '.join(missing)}")
        tables.append(pq.read_table(shard, columns=wanted))
    table = pa.concat_tables(tables)
    episodes = table.column("episode_index").to_numpy()
    frames = table.column("frame_index").to_numpy()
    order = np.lexsort((-frames, episodes))
    _, last = np.unique(episodes[order], return_index=True)
    rows = table.take(pa.array(order[last])).to_pydict()
    result: dict[str, dict[int, tuple[float, float, float]]] = {}
    for key in keys:
        values = result.setdefault(key[len(POSITION_PREFIX):], {})
        for e, v in zip(rows["episode_index"], rows[key]):
            if v is not None:
                values[int(e)] = tuple(float(x) for x in v)
    return result


def _owner(spec: Graph, node) -> str | None:
    if (node, RDF.type, CP.StackDirectionRequirement) not in spec:
        return None
    names = [spec.value(spec.value(node, p), CP.name) for p in (CP.hasMovedObject, CP.hasBaseObject)]
    return " -> ".join(str(n) for n in names) if None not in names else str(node)


class InstructionDirectionVerifier(Verifier):
    name = "instruction_direction"
    axis_class = CP.InstructionDirectionAxis
    package = __name__

    def recorded_names(self, graph: Graph, dataset: URIRef) -> list[str]:
        return sorted(str(n) for n in graph.objects(dataset, CP.recordedFinalObject))

    def ingest_dataset(self, root: Path, graph: Graph, dataset: URIRef) -> list[str]:
        errors = []
        for obj, episodes in sorted(read_last_frame_positions(root).items()):
            graph.add((dataset, CP.recordedFinalObject, Literal(obj)))
            for index, xyz in sorted(episodes.items()):
                if not all(math.isfinite(v) for v in xyz):
                    errors.append(f"Episode {index}: non-finite last-frame position for '{obj}'")
                    continue
                episode = URIRef(f"{dataset}/episode/{index}")
                node = URIRef(f"{episode}/final/{obj}")
                graph.add((node, RDF.type, CP.FinalObjectPosition))
                graph.add((node, CP.name, Literal(obj)))
                for p, v in zip((CP.positionX, CP.positionY, CP.positionZ), xyz):
                    graph.add((node, p, decimal_literal(v)))
                graph.add((episode, CP.hasFinalPosition, node))
        return errors

    def spec_errors(self, spec: Graph) -> list[str]:
        if not any(spec.subjects(None, CP.InstructionDirectionAxis)):
            return []
        todo = todo_fields(spec, lambda n: _owner(spec, n))
        if todo:
            return ["Spec still has TODO values: " + ", ".join(todo)]
        errors = value_type_errors(spec, [CP.maxFinalOffset, CP.minHeightAbove], [CP.minEpisodesPerDirection], lambda n: _owner(spec, n))
        if errors:
            return errors
        reqs = list(spec.subjects(RDF.type, CP.StackDirectionRequirement))
        if not reqs:
            return ["Spec declares no cp:StackDirectionRequirement; nothing to check"]
        for req in reqs:
            name = _owner(spec, req) or str(req)
            for p in (CP.hasMovedObject, CP.hasBaseObject):
                obj = spec.value(req, p)
                if obj is None or spec.value(obj, CP.name) is None:
                    errors.append(f"{name}: {p.split('#')[-1]} needs a task object with cp:name")
                elif not any(spec.objects(obj, CP.phrase)):
                    errors.append(f"{name}: the {p.split('#')[-1]} has no cp:phrase")
            minimum = number(spec, req, CP.minEpisodesPerDirection)
            if minimum is not None and minimum < 1:
                errors.append(f"{name}: minEpisodesPerDirection must be at least 1, got {minimum:g}")
            off = number(spec, req, CP.maxFinalOffset)
            if off is not None and off <= 0:
                errors.append(f"{name}: maxFinalOffset must be positive, got {off:g}")
        return sorted(errors)

    def dataset_errors(self, graph: Graph, dataset: URIRef) -> list[str]:
        recorded = set(self.recorded_names(graph, dataset))
        return [
            f"Dataset has no 'object_position.{name}' column, which the direction requirement needs for the last-frame check"
            for name in sorted(required_objects(graph, dataset) - recorded)
        ]

    def check(self, graph: Graph, dataset: URIRef) -> AxisCheck:
        return check_instruction_direction(graph, dataset, self.name)

    def compare(self, graph: Graph, rollout: URIRef, dataset: URIRef, comparison: URIRef) -> AxisComparison:
        return compare_instruction_direction(graph, rollout, dataset, comparison, self.name)
