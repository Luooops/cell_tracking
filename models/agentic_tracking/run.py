"""
run.py
======
End-to-end CLI entry point for System-1 / System-2 agentic tracking refinement on top of ProGCT outputs.

For every requested video/well:
    1. Routes uncertain ProGCT candidates into dataset-agnostic local events (`router.py`).
    2. Runs the step-bounded tool-use agent (`agent.py` + `tools.py`) on each routed event.
    3. Merges resolved decisions conflict-free back into global tracking outputs (`merge.py`), writing standard
       `<output-root>/<well>/{instance_tracks.csv, lineage.json, edges.npz, tool_trace.jsonl, merge_report.json}`
       directly scoreable by `models.gnn_tracking.evaluate_ctc` and `models.gnn_tracking.evaluate_answers`.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

from models.agentic_tracking.agent import HeuristicToolBackend, HuggingFaceVLMBackend, run_event_loop
from models.agentic_tracking.merge import merge_well_decisions
from models.agentic_tracking.router import RouterConfig, route_well
from models.agentic_tracking.tools import CellposeROISegmenter, VideoWorkspace
from utils.config import read_config, resolve_dataset


def _json_safe_events(routed):
    return routed


def run_well(well, data_root, progct_well_dir, out_well_dir, backend, router_cfg,
             max_steps=3, protect_thresh=0.85, segmenter=None, save_panels=False):
    """Run routing, agent tool-use loop and global merge on a single video/well."""
    t0 = time.time()
    routed = route_well(progct_well_dir, data_root=data_root, well=well, config=router_cfg)
    ws = VideoWorkspace(data_root, well, progct_well_dir)

    panel_dir = (Path(out_well_dir) / 'panels') if save_panels else None
    events_with_decisions = []
    traces = []
    total_tool_calls = 0
    action_counts = Counter()

    for ev in routed['events']:
        decision, trace = run_event_loop(
            workspace=ws,
            event=ev,
            backend=backend,
            max_steps=max_steps,
            segmenter=segmenter,
            panel_dir=panel_dir,
        )
        events_with_decisions.append((ev, decision))
        traces.append(trace)
        total_tool_calls += int(trace['tool_calls'])
        action_counts[decision['action']] += 1

    merge_stats = merge_well_decisions(
        well_run_dir=progct_well_dir,
        events_with_decisions=events_with_decisions,
        out_well_dir=out_well_dir,
        protect_thresh=protect_thresh,
    )

    out_well_dir = Path(out_well_dir)
    (out_well_dir / 'events.json').write_text(json.dumps(_json_safe_events(routed), indent=2), encoding='utf-8')
    with (out_well_dir / 'tool_trace.jsonl').open('w', encoding='utf-8') as stream:
        for tr in traces:
            stream.write(json.dumps(tr) + '\n')

    elapsed = round(time.time() - t0, 2)
    return dict(
        well=well,
        routed_counts=routed['counts'],
        agent_actions=dict(action_counts),
        tool_calls=total_tool_calls,
        merge=merge_stats,
        seconds=elapsed,
    )


def build_parser():
    p = argparse.ArgumentParser(description='Run System-2 visual tool-use agent on top of ProGCT outputs.')
    p.add_argument('--config', default='config.json', help='Repository config.json path')
    p.add_argument('--dataset', default=None, help='Registered dataset name under data/ (e.g. scripta_data_refine2)')
    p.add_argument('--data-root', default=None, help='Explicit CTC dataset folder (overrides --dataset)')
    p.add_argument('--progct-run', required=True, help='ProGCT output directory containing <well>/edges.npz')
    p.add_argument('--output-root', required=True, help='New output directory (never overwrites existing runs)')
    p.add_argument('--wells', nargs='*', default=None, help='Optional subset of wells/videos')
    p.add_argument('--exclude-held-out', action='store_true',
                   help='Exclude declared held-out test wells (e.g. r16c02 r01c20 r07c07 on scripta)')

    p.add_argument('--backend', choices=('vlm', 'heuristic'), default='vlm')
    p.add_argument('--vlm-model', default='Qwen/Qwen2.5-VL-7B-Instruct',
                   help='HuggingFace model ID or local weight path for --backend vlm')
    p.add_argument('--lora-path', default=None, help='Optional LoRA checkpoint folder (for RLVR / SFT weights)')
    p.add_argument('--device', default='auto')
    p.add_argument('--max-new-tokens', type=int, default=256)
    p.add_argument('--max-steps', type=int, default=3, help='Maximum reasoning/tool steps per routed event')
    p.add_argument('--protect-thresh', type=float, default=0.85,
                   help='Do not override competing ProGCT edges whose posterior >= this value')

    p.add_argument('--div-low', type=float, default=RouterConfig.div_low)
    p.add_argument('--div-high', type=float, default=RouterConfig.div_high)
    p.add_argument('--link-low', type=float, default=RouterConfig.link_low)
    p.add_argument('--link-high', type=float, default=RouterConfig.link_high)
    p.add_argument('--mi-thresh', type=float, default=RouterConfig.mi_thresh)
    p.add_argument('--max-events-per-kind', type=int, default=None)

    p.add_argument('--use-cellpose', action='store_true',
                   help='Enable live Cellpose/Cellpose-SAM ROI segmentation inside resegment_roi')
    p.add_argument('--cellpose-model', default='cpsam', help='Cellpose model_type or pretrained path')
    p.add_argument('--save-panels', action='store_true', help='Save rendered PNG strips under <well>/panels/')
    return p


def main(argv=None, backend_override=None):
    args = build_parser().parse_args(argv)
    out_root = Path(args.output_root)
    if out_root.exists():
        raise FileExistsError(f'Refusing to overwrite existing output directory: {out_root}')

    if args.data_root is not None:
        data_root = Path(args.data_root)
        held_out = set()
        dataset_name = args.dataset or data_root.name
    else:
        cfg, cfg_dir = read_config(args.config)
        ds = resolve_dataset(cfg, cfg_dir, dataset=args.dataset, data_root=None)
        data_root = Path(ds['root'])
        held_out = set(ds.get('held_out') or ())
        dataset_name = ds['name']

    progct_run = Path(args.progct_run)
    available = sorted(p.name for p in progct_run.iterdir() if p.is_dir() and (p / 'edges.npz').is_file())
    wells = [w for w in (args.wells or available) if w in available]
    if args.exclude_held_out and held_out:
        wells = [w for w in wells if w not in held_out]
    if not wells:
        raise ValueError(f'No matching wells with edges.npz found under {progct_run}')

    router_cfg = RouterConfig(
        div_low=args.div_low,
        div_high=args.div_high,
        link_low=args.link_low,
        link_high=args.link_high,
        mi_thresh=args.mi_thresh,
        max_events_per_kind=args.max_events_per_kind,
    )

    if backend_override is not None:
        backend = backend_override
    elif args.backend == 'heuristic':
        backend = HeuristicToolBackend()
    else:
        backend = HuggingFaceVLMBackend(
            model_name_or_path=args.vlm_model,
            lora_path=args.lora_path,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
        )

    segmenter = None
    if args.use_cellpose:
        cp_path = Path(args.cellpose_model)
        segmenter = CellposeROISegmenter(
            pretrained_model=cp_path if cp_path.exists() else None,
            model_type=args.cellpose_model if not cp_path.exists() else 'cpsam',
            gpu=(args.device != 'cpu'),
        )

    out_root.mkdir(parents=True, exist_ok=False)
    t_start = time.time()
    per_well = {}
    tot_routed = Counter()
    tot_merge = Counter()
    tot_tools = 0

    for w in wells:
        report = run_well(
            well=w,
            data_root=data_root,
            progct_well_dir=progct_run / w,
            out_well_dir=out_root / w,
            backend=backend,
            router_cfg=router_cfg,
            max_steps=args.max_steps,
            protect_thresh=args.protect_thresh,
            segmenter=segmenter,
            save_panels=args.save_panels,
        )
        per_well[w] = report
        tot_routed.update(report['routed_counts'])
        tot_merge.update(report['merge']['counts'])
        tot_tools += report['tool_calls']
        print(f"  {w}: routed={report['routed_counts']['total']} tools={report['tool_calls']} "
              f"merge={report['merge']['counts']} ({report['seconds']}s)", flush=True)

    summary = dict(
        dataset=dataset_name,
        data_root=str(data_root),
        progct_run=str(progct_run),
        backend=args.backend if backend_override is None else 'override',
        vlm_model=args.vlm_model if args.backend == 'vlm' and backend_override is None else None,
        lora_path=args.lora_path,
        max_steps=args.max_steps,
        protect_thresh=args.protect_thresh,
        use_cellpose=args.use_cellpose,
        router_config=router_cfg.__dict__,
        wells=wells,
        totals=dict(
            routed=dict(tot_routed),
            tool_calls=tot_tools,
            merge=dict(tot_merge),
            seconds=round(time.time() - t_start, 2),
        ),
        per_well=per_well,
    )
    (out_root / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
