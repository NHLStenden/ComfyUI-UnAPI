"""
main.py

Convert a ComfyUI API workflow back into a UI workflow, estimating node positions/sizes
so the canvas is nicely used.

API input format (best effort):
{
  "1": { "class_type": "...", "inputs": {...}, "_meta": {...} },
  ...
}
Links are represented as [upstream_node_id, output_index].

Usage:
  python main.py --api workflow_API.json --out workflow_UI.json
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any, DefaultDict, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union


log = logging.getLogger("comfyui_api_to_ui")


NodeId = Union[str, int]
LinkRef = List[Union[str, int]]  # [node_id, output_index]


# -----------------------------
# Public configuration objects
# -----------------------------

@dataclass(frozen=True)
class Screen:
    width: float
    height: float
    margin_x: float = 40.0
    margin_y: float = 40.0


@dataclass(frozen=True)
class LayoutParams:
    h_gap: float = 80.0
    min_v_gap: float = 40.0
    barycenter_passes: int = 4
    max_virtual_hops: int = 20


# -----------------------------
# JSON helpers
# -----------------------------

def load_json(path: str) -> Any:
    if path == "-":
        return json.load(sys.stdin)  # type: ignore[name-defined]
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(obj: Any, path: str, *, pretty: bool = True) -> None:
    if path == "-":
        json.dump(obj, sys.stdout, ensure_ascii=False, indent=2 if pretty else None)  # type: ignore[name-defined]
        if pretty:
            sys.stdout.write("\n")  # type: ignore[name-defined]
        return
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2 if pretty else None)
        if pretty:
            f.write("\n")


# -----------------------------
# Small utilities
# -----------------------------

def is_link(v: Any) -> bool:
    # API convention: [node_id, output_index] where output_index is int
    return isinstance(v, list) and len(v) == 2 and isinstance(v[1], int)


def to_str_id(nid: Any) -> str:
    # Normalise node id keys consistently throughout the conversion
    return str(nid)


def to_int_if_numeric(s: str) -> Union[int, str]:
    try:
        return int(s)
    except Exception:
        return s


def api_key_order(workflow_api: Mapping[str, Any]) -> Dict[str, int]:
    # Stable ordering based on appearance in the API JSON.
    # dict order is preserved by Python 3.7+
    return {str(k): i for i, k in enumerate(workflow_api.keys())}


# -----------------------------
# Workflow sanitisation
# -----------------------------

VIRTUAL_CLASS_KEYWORDS = {
    "Reroute",
    "Note",
    "Primitive",
    "Preview",
}


def is_virtual_node(node: Mapping[str, Any]) -> bool:
    ct = str(node.get("class_type", ""))
    return any(k in ct for k in VIRTUAL_CLASS_KEYWORDS)


def sanitize_workflow_api(workflow_api: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    """
    Defensive cleanup:
    - normalise node ids to strings
    - ensure each node is dict-like
    - normalise inputs
    - remove dangling links and self loops
    """
    existing = {to_str_id(k) for k in workflow_api.keys()}
    cleaned: Dict[str, Dict[str, Any]] = {}

    for raw_id, raw_node in workflow_api.items():
        nid = to_str_id(raw_id)
        if not isinstance(raw_node, dict):
            log.warning("Skipping non-dict node %r", raw_id)
            continue

        inputs = raw_node.get("inputs") or {}
        if not isinstance(inputs, dict):
            inputs = {}

        new_inputs: Dict[str, Any] = {}
        for k, v in inputs.items():
            key = str(k)
            if is_link(v):
                src = to_str_id(v[0])
                try:
                    slot = int(v[1])
                except Exception:
                    continue

                if src in existing and slot >= 0 and src != nid:
                    new_inputs[key] = [src, slot]
                else:
                    # drop dangling/self links
                    pass
            else:
                new_inputs[key] = v

        cleaned[nid] = {
            "class_type": raw_node.get("class_type", ""),
            "inputs": new_inputs,
        }

        meta = raw_node.get("_meta", None)
        if meta is not None:
            cleaned[nid]["_meta"] = meta

    return cleaned


def resolve_upstream_link(
    workflow_api: Mapping[str, Any],
    src_id: str,
    out_slot: int,
    *,
    max_hops: int,
) -> Tuple[str, int]:
    """
    Walk upstream through virtual/bypassable nodes.
    Returns (real_src_id, real_out_slot).
    """
    visited = set()
    cur_src = src_id
    cur_slot = out_slot

    for _ in range(max_hops):
        if cur_src in visited:
            break
        visited.add(cur_src)

        node = workflow_api.get(cur_src)
        if not isinstance(node, dict):
            break

        if not is_virtual_node(node):
            break

        inputs = node.get("inputs", {}) or {}
        if not isinstance(inputs, dict):
            break

        link_inputs = [v for v in inputs.values() if is_link(v)]
        if len(link_inputs) != 1:
            break

        upstream = link_inputs[0]
        cur_src = to_str_id(upstream[0])
        cur_slot = int(upstream[1])

    return cur_src, cur_slot


# -----------------------------
# Layout
# -----------------------------

def topo_layers(node_ids: Sequence[str], edges: Sequence[Tuple[str, str]]) -> Tuple[List[str], Dict[str, int]]:
    """
    Returns:
      topo_order: list of node ids
      layer: node_id -> layer index (0..)
    Layer is computed as longest path from sources (Kahn topo + DP).
    """
    indeg: Dict[str, int] = {n: 0 for n in node_ids}
    out: DefaultDict[str, List[str]] = defaultdict(list)

    for a, b in edges:
        out[a].append(b)
        indeg[b] = indeg.get(b, 0) + 1

    q = deque([n for n in node_ids if indeg.get(n, 0) == 0])
    topo: List[str] = []

    while q:
        n = q.popleft()
        topo.append(n)
        for m in out.get(n, []):
            indeg[m] -= 1
            if indeg[m] == 0:
                q.append(m)

    # Cycle fallback
    if len(topo) != len(node_ids):
        topo = list(node_ids)

    layer: Dict[str, int] = {n: 0 for n in topo}
    for n in topo:
        for m in out.get(n, []):
            layer[m] = max(layer.get(m, 0), layer[n] + 1)

    return topo, layer


def estimate_node_size(class_type: str, input_count: int, output_count: int, widget_count: int) -> Tuple[float, float]:
    """
    Heuristic sizes resembling typical ComfyUI nodes.
    """
    base_w = 315.0
    base_h = 60.0

    if "CLIPTextEncode" in class_type:
        base_w = 420.0
        base_h = 160.0

    if class_type in {"KSampler", "KSamplerAdvanced"}:
        base_w = 315.0
        base_h = 260.0

    if "Loader" in class_type or "Checkpoint" in class_type:
        base_w = 320.0
        base_h = 100.0

    rows = max(input_count, 1) + max(output_count, 0) + max(widget_count, 0)
    h = max(base_h, 26.0 * rows + 20.0)

    w = max(base_w, 260.0)
    w = min(w, 520.0)

    return w, h


def layout_nodes(
    workflow_api: Mapping[str, Any],
    screen: Screen,
    params: LayoutParams,
) -> Dict[str, Tuple[float, float]]:
    """
    Layered DAG layout with:
      - longest-path layers
      - dynamic column widths
      - vertical packing per layer
      - barycentric sorting to reduce edge crossings
      - stable tie-break using API key order
    """
    api = sanitize_workflow_api(workflow_api)
    api_index = api_key_order(api)

    edges: List[Tuple[str, str]] = []
    parents_of: DefaultDict[str, List[str]] = defaultdict(list)
    children_of: DefaultDict[str, List[str]] = defaultdict(list)

    for tgt_id, node in api.items():
        inputs = node.get("inputs", {}) or {}
        for v in inputs.values():
            if is_link(v):
                src = to_str_id(v[0])
                tgt = to_str_id(tgt_id)
                edges.append((src, tgt))
                parents_of[tgt].append(src)
                children_of[src].append(tgt)

    node_ids = list(api.keys())
    topo, layer = topo_layers(node_ids, edges)
    max_layer = max(layer.values(), default=0)

    layers: DefaultDict[int, List[str]] = defaultdict(list)
    for nid in topo:
        layers[layer.get(nid, 0)].append(nid)

    node_size: Dict[str, Tuple[float, float]] = {}
    for nid, node in api.items():
        inputs = node.get("inputs", {}) or {}
        widget_count = len([v for v in inputs.values() if not is_link(v)])
        node_size[nid] = estimate_node_size(
            class_type=str(node.get("class_type", "")),
            input_count=len(inputs),
            output_count=1,
            widget_count=widget_count,
        )

    column_width: Dict[int, float] = {}
    for l, nids in layers.items():
        column_width[l] = max((node_size[nid][0] for nid in nids), default=300.0)

    x_offset: Dict[int, float] = {}
    x_cursor = screen.margin_x
    for l in range(max_layer + 1):
        x_offset[l] = x_cursor
        x_cursor += column_width.get(l, 300.0) + params.h_gap

    def pack_layer(l: int, nids: List[str]) -> Dict[str, float]:
        usable_height = max(0.0, screen.height - 2 * screen.margin_y)
        total_h = sum(node_size[nid][1] for nid in nids)

        if len(nids) > 1:
            gap = max(params.min_v_gap, (usable_height - total_h) / (len(nids) - 1))
        else:
            gap = 0.0

        used_h = total_h + gap * max(len(nids) - 1, 0)
        y_cursor = screen.margin_y + max((usable_height - used_h) / 2.0, 0.0)

        y_map: Dict[str, float] = {}
        for nid in nids:
            y_map[nid] = y_cursor
            y_cursor += node_size[nid][1] + gap

        return y_map

    y_pos: Dict[str, float] = {}
    for l, nids in layers.items():
        nids.sort(key=lambda nid: api_index.get(nid, 10**9))
        y_pos.update(pack_layer(l, nids))

    def barycenter(nid: str, neighbor_map: Mapping[str, List[str]]) -> float:
        neigh = neighbor_map.get(nid, [])
        if not neigh:
            return y_pos.get(nid, 0.0)
        return sum(y_pos.get(p, 0.0) for p in neigh) / len(neigh)

    for _ in range(max(0, params.barycenter_passes)):
        for l in range(1, max_layer + 1):
            nids = layers.get(l, [])
            nids.sort(key=lambda nid: (barycenter(nid, parents_of), api_index.get(nid, 10**9)))
            y_pos.update(pack_layer(l, nids))

        for l in range(max_layer - 1, -1, -1):
            nids = layers.get(l, [])
            nids.sort(key=lambda nid: (barycenter(nid, children_of), api_index.get(nid, 10**9)))
            y_pos.update(pack_layer(l, nids))

    positions: Dict[str, Tuple[float, float]] = {}
    for l, nids in layers.items():
        for nid in nids:
            positions[nid] = (x_offset[l], y_pos.get(nid, screen.margin_y))

    return positions


# -----------------------------
# Widgets values fixups
# -----------------------------

def special_fix_widgets_values(
    class_type: str,
    widgets_values: List[Any],
    inputs_dict: Mapping[str, Any],
) -> List[Any]:
    """
    Best-effort restoration of frontend-only seed mode widget ("control_after_generate").

    Rule:
      If a numeric seed widget exists and no mode string follows it,
      insert the mode immediately after the seed widget.
    """
    seed_value: Optional[Any] = None
    for key in ("seed", "noise_seed"):
        if key in inputs_dict:
            seed_value = inputs_dict[key]
            break

    if seed_value is None:
        return widgets_values

    try:
        seed_int = int(seed_value)
    except Exception:
        return widgets_values

    mode = "fixed" if seed_int == 0 else "randomize"

    seed_idx: Optional[int] = None
    for i, v in enumerate(widgets_values):
        try:
            if int(v) == seed_int:
                seed_idx = i
                break
        except Exception:
            continue

    if seed_idx is None:
        return widgets_values

    if seed_idx + 1 < len(widgets_values) and isinstance(widgets_values[seed_idx + 1], str):
        return widgets_values

    return widgets_values[: seed_idx + 1] + [mode] + widgets_values[seed_idx + 1 :]


# -----------------------------
# Conversion (public API)
# -----------------------------

def convert_api_to_ui(
    workflow_api: Mapping[str, Any],
    *,
    screen: Screen,
    params: Optional[LayoutParams] = None,
) -> Dict[str, Any]:
    """
    Convert API workflow into ComfyUI UI workflow.json (best effort).
    """
    if params is None:
        params = LayoutParams()

    api = sanitize_workflow_api(workflow_api)
    positions = layout_nodes(api, screen, params)

    needed_output_slots: DefaultDict[str, int] = defaultdict(int)
    for tgt_id, node in api.items():
        inputs = node.get("inputs", {}) or {}
        for v in inputs.values():
            if is_link(v):
                src_id = to_str_id(v[0])
                out_idx = int(v[1])
                needed_output_slots[src_id] = max(needed_output_slots[src_id], out_idx)

    links: List[List[Any]] = []
    next_link_id = 1
    ui_nodes: List[Dict[str, Any]] = []

    for node_id_str, node in api.items():
        class_type = str(node.get("class_type", ""))
        inputs_dict = node.get("inputs", {}) or {}

        inputs_arr: List[Dict[str, Any]] = []
        widgets_values: List[Any] = []

        for in_name, in_val in inputs_dict.items():
            if is_link(in_val):
                inputs_arr.append({"name": in_name, "type": "*", "link": None})
            else:
                inputs_arr.append({"name": in_name, "type": "*", "link": None})
                widgets_values.append(in_val)

        required_slots = needed_output_slots.get(node_id_str, 0) + 1
        outputs_arr: List[Dict[str, Any]] = []
        for slot in range(required_slots):
            outputs_arr.append({"name": f"out{slot}", "type": "*", "slot_index": slot, "links": []})

        size_w, size_h = estimate_node_size(
            class_type=class_type,
            input_count=len(inputs_arr),
            output_count=len(outputs_arr),
            widget_count=len(widgets_values),
        )

        widgets_values = special_fix_widgets_values(class_type, widgets_values, inputs_dict)

        x, y = positions.get(node_id_str, (screen.margin_x, screen.margin_y))

        ui_node: Dict[str, Any] = {
            "id": to_int_if_numeric(node_id_str),
            "type": class_type,
            "pos": [x, y],
            "size": [size_w, size_h],
            "flags": {},
            "order": 0,
            "mode": 0,
            "inputs": inputs_arr,
            "outputs": outputs_arr,
            "properties": {"Node name for S&R": class_type},
        }

        if widgets_values:
            ui_node["widgets_values"] = widgets_values

        meta = node.get("_meta", None)
        if isinstance(meta, dict) and meta:
            ui_node["properties"]["_meta"] = meta

        ui_nodes.append(ui_node)

    # Create global links and populate input.link and output.links
    ui_nodes_by_id: Dict[str, Dict[str, Any]] = {str(n["id"]): n for n in ui_nodes}

    input_index: Dict[str, Dict[str, int]] = {}
    for nid, n in ui_nodes_by_id.items():
        idx: Dict[str, int] = {}
        for i, inp in enumerate(n.get("inputs", []) or []):
            name = inp.get("name", "")
            if isinstance(name, str) and name:
                idx[name] = i
        input_index[nid] = idx

    for tgt_id_str, node in api.items():
        tgt_ui = ui_nodes_by_id.get(str(to_int_if_numeric(tgt_id_str))) or ui_nodes_by_id.get(tgt_id_str)
        if not tgt_ui:
            continue

        inputs = node.get("inputs", {}) or {}
        for in_name, in_val in inputs.items():
            if not is_link(in_val):
                continue

            raw_src = to_str_id(in_val[0])
            raw_slot = int(in_val[1])

            real_src, real_slot = resolve_upstream_link(
                api,
                raw_src,
                raw_slot,
                max_hops=params.max_virtual_hops,
            )

            # Use resolved source id for link origin
            src_id = to_int_if_numeric(real_src)
            src_id_str = str(src_id)
            out_slot = real_slot

            tid = str(tgt_ui["id"])
            tslot = input_index.get(tid, {}).get(in_name)
            if tslot is None:
                tslot = len(tgt_ui.get("inputs", []))
                tgt_ui.setdefault("inputs", []).append({"name": in_name, "type": "*", "link": None})

            ltype = "*"
            link_id = next_link_id
            next_link_id += 1

            links.append([link_id, src_id, out_slot, to_int_if_numeric(str(tgt_ui["id"])), tslot, ltype])
            tgt_ui["inputs"][tslot]["link"] = link_id

            src_ui = ui_nodes_by_id.get(src_id_str)
            if src_ui:
                outs = src_ui.get("outputs", []) or []
                while len(outs) <= out_slot:
                    outs.append({"name": f"out{len(outs)}", "type": "*", "slot_index": len(outs), "links": []})
                outs[out_slot].setdefault("links", [])
                if outs[out_slot]["links"] is None:
                    outs[out_slot]["links"] = []
                outs[out_slot]["links"].append(link_id)
                src_ui["outputs"] = outs

    # Orders: left-to-right, then top-to-bottom
    ui_nodes.sort(key=lambda n: (n["pos"][0], n["pos"][1]))
    for i, n in enumerate(ui_nodes):
        n["order"] = i

    last_node_ints = [int(n["id"]) for n in ui_nodes if isinstance(n["id"], int)]
    wf = {
        "last_node_id": max(last_node_ints) if last_node_ints else len(ui_nodes),
        "last_link_id": len(links),
        "nodes": ui_nodes,
        "links": links,
        "groups": [],
        "config": {},
        "extra": {},
        "version": 0.4,
    }
    return wf


# -----------------------------
# CLI
# -----------------------------

def parse_screen(s: str) -> Tuple[float, float]:
    try:
        w, h = s.lower().split("x")
        return float(w), float(h)
    except Exception as e:
        raise argparse.ArgumentTypeError(f"Invalid screen '{s}', expected e.g. 1920x1080") from e


def parse_margin(s: str) -> Tuple[float, float]:
    try:
        x, y = s.lower().split("x")
        return float(x), float(y)
    except Exception as e:
        raise argparse.ArgumentTypeError(f"Invalid margin '{s}', expected e.g. 40x40") from e


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="comfyui_api_to_ui",
        description="Convert a ComfyUI API workflow back into a UI workflow.json (best effort).",
    )
    ap.add_argument("--api", required=True, help="Input path to API workflow, or '-' for stdin.")
    ap.add_argument("--out", required=True, help="Output path for UI workflow, or '-' for stdout.")
    ap.add_argument("--screen", default="1920x1080", type=parse_screen, help="Canvas size like 1920x1080.")
    ap.add_argument("--margin", default="40x40", type=parse_margin, help="Margins like 40x40.")
    ap.add_argument("--pretty", action="store_true", help="Pretty print JSON.")
    ap.add_argument("--compact", action="store_true", help="Compact JSON (no indentation).")
    ap.add_argument("--log-level", default="INFO", help="DEBUG, INFO, WARNING, ERROR")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_argparser()
    args = ap.parse_args(argv)

    logging.basicConfig(level=getattr(logging, str(args.log_level).upper(), logging.INFO), format="%(levelname)s: %(message)s")

    if args.pretty and args.compact:
        log.error("Choose either --pretty or --compact, not both.")
        return 2

    import sys  # local import to keep json helpers simple

    try:
        api_json = load_json(args.api)
        if not isinstance(api_json, dict):
            log.error("API workflow must be a JSON object at the top level.")
            return 2

        sw, sh = args.screen
        mx, my = args.margin
        screen = Screen(width=sw, height=sh, margin_x=mx, margin_y=my)

        workflow = convert_api_to_ui(api_json, screen=screen)
        dump_json(workflow, args.out, pretty=not args.compact)

        return 0
    except FileNotFoundError as e:
        log.error(str(e))
        return 2
    except json.JSONDecodeError as e:
        log.error("Invalid JSON: %s", e)
        return 2
    except Exception as e:
        log.exception("Conversion failed: %s", e)
        return 1


if __name__ == "__main__":
    import sys
    raise SystemExit(main(sys.argv[1:]))
