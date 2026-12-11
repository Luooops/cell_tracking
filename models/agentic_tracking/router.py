"""
router.py
=========
Dataset-agnostic uncertainty routing on top of ProGCT outputs (edges.npz + instance_tracks.csv + optional lineage.json).

Reads ONLY inference-time quantities (never man_track.txt, and never GT columns such as cell_id / mother_cell / dataset
that may sit in a diagnostic instance_tracks.csv) and packages the small uncertain subset of a video into self-contained
local events for the System-2 visual agent:

    division_candidate   frame-t cells with hesitant division edges (div_low <= p_div < div_high or a runner-up pair
                         >= div_pair_low) or an accepted division with low posterior / high MI
    link_candidate       frame-t solver nodes (round 1 or gap-closing round >= 2) with uncertain chosen links or
                         plausible unchosen continuations
    track_termination    non-dividing tracks ending strictly inside the field of view before the final frame, with
                         local velocity extrapolation and nearby orphan track starts for on-demand re-segmentation
"""
import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from models.gnn_tracking.edge_record import load_edges
from models.classical_tracking.tracking_v0 import extract_detections_from_mask
from utils.ctc import sequence

ALLOWED_TRACK_COLS = ('frame_index', 'instance_id', 'track_id', 'x', 'y', 'area', 'mean_intensity')


@dataclass(frozen=True)
class RouterConfig:
    div_low: float = 0.05
    div_high: float = 0.50
    div_pair_low: float = 0.02
    div_review_high: float = 0.75
    review_chosen_divisions: bool = False
    link_low: float = 0.10
    link_high: float = 0.75
    mi_thresh: float = 0.08
    border_gate_factor: float = 0.5
    min_border_px: float = 24.0
    max_reseg_gap: int = 4
    skip_empty_terminations: bool = True
    max_events_per_kind: int | None = None


def _load_detections_and_shape(well_run_dir, data_root=None, well=None):
    """Load inference-only detection table and (height, width) without touching any GT columns."""
    well_run_dir = Path(well_run_dir)
    raw_df = pd.read_csv(well_run_dir / 'instance_tracks.csv')
    present = [c for c in ALLOWED_TRACK_COLS if c in raw_df.columns]
    df = raw_df[present].copy()
    for required in ('frame_index', 'instance_id', 'track_id'):
        if required not in df.columns:
            raise ValueError(f'{well_run_dir / "instance_tracks.csv"}: missing required column {required!r}')

    shape = None
    need_geom = not {'x', 'y', 'area', 'mean_intensity'}.issubset(df.columns)
    if data_root is not None and well is not None:
        seq = sequence(data_root, well)
        with tifffile.TiffFile(seq[0][1]) as tif:
            shape = tuple(int(v) for v in tif.series[0].shape[:2])
        if need_geom:
            geom = {}
            for frame, img_path, mask_path in seq:
                img = tifffile.imread(img_path)
                mask = tifffile.imread(mask_path)
                for row in extract_detections_from_mask(mask, frame):
                    lbl = int(row['label'])
                    pixels = img[mask == lbl]
                    geom[(int(frame), lbl)] = (
                        float(row['x']),
                        float(row['y']),
                        float(row['area']),
                        float(pixels.mean()) if pixels.size else 0.0,
                    )
            xs, ys, areas, means = [], [], [], []
            for f, l in zip(df['frame_index'], df['instance_id']):
                gx, gy, ga, gm = geom.get((int(f), int(l)), (0.0, 0.0, 0.0, 0.0))
                xs.append(gx); ys.append(gy); areas.append(ga); means.append(gm)
            df['x'], df['y'], df['area'], df['mean_intensity'] = xs, ys, areas, means
    elif need_geom:
        raise ValueError('instance_tracks.csv lacks x/y/area/mean_intensity; pass data_root and well to compute them')
    return df, shape


def _det_summary(det):
    return dict(
        label=int(det['instance_id']),
        track_id=int(det['track_id']),
        x=round(float(det['x']), 2),
        y=round(float(det['y']), 2),
        area=float(det['area']),
        mean_intensity=round(float(det['mean_intensity']), 2),
    )


def route_well(well_run_dir, data_root=None, well=None, config=RouterConfig()):
    """Package uncertain ProGCT predictions for one video into a deterministic list of local events.
    -> dict(well, n_frames, n_detections, n_r1_edges, image_shape, config, counts, events)."""
    well_run_dir = Path(well_run_dir)
    edges = load_edges(well_run_dir / 'edges.npz')
    df, shape = _load_detections_and_shape(well_run_dir, data_root=data_root, well=well)
    lineage_path = well_run_dir / 'lineage.json'
    pred_parent = {int(k): int(v) for k, v in json.loads(lineage_path.read_text(encoding='utf-8')).items()} \
        if lineage_path.is_file() else {}
    dividing_tracks = set(pred_parent.values())

    det_by_key = {}
    for row in df.to_dict('records'):
        det_by_key[(int(row['frame_index']), int(row['instance_id']))] = row

    frames = sorted(int(f) for f in df['frame_index'].unique())
    last_frame = frames[-1] if frames else 0

    n_edges = len(edges['round'])
    p_same = edges['p'].astype(np.float64)
    p_div = edges['p_div'].astype(np.float64) if 'p_div' in edges else np.zeros(n_edges, np.float64)
    mi = edges['mi'].astype(np.float64) if 'mi' in edges else np.zeros(n_edges, np.float64)
    rnd = edges['round'].astype(np.int64)
    src_f = edges['src_frame'].astype(np.int64)
    gap = edges['g'].astype(np.int64)
    src_l = edges['src_label'].astype(np.int64)
    dst_l = edges['dst_label'].astype(np.int64)
    dist = edges['distance'].astype(np.float64)
    gate = edges['gate'].astype(np.float64)
    in_solver = edges['in_solver'].astype(bool)
    chosen = edges['chosen'].astype(bool)

    # Index incoming solver edges by (round, dst_frame, dst_label) to report competing predecessors
    incoming = defaultdict(list)
    outgoing_r1 = defaultdict(list)
    outgoing_solver = defaultdict(list)
    for idx in range(n_edges):
        t, g, sl, dl = int(src_f[idx]), int(gap[idx]), int(src_l[idx]), int(dst_l[idx])
        r = int(rnd[idx])
        if r == 1:
            outgoing_r1[(t, sl)].append(idx)
        if in_solver[idx]:
            outgoing_solver[(r, t, g, sl)].append(idx)
            incoming[(r, t + g, dl)].append(idx)

    def best_competitor(r, dst_frame, dst_label, exclude_src_frame, exclude_src_label):
        best_idx, best_score = None, -1.0
        for j in incoming.get((r, dst_frame, dst_label), ()):
            if int(src_f[j]) == exclude_src_frame and int(src_l[j]) == exclude_src_label:
                continue
            score = max(float(p_same[j]), float(p_div[j]))
            if score > best_score:
                best_idx, best_score = j, score
        if best_idx is None:
            return None
        return dict(
            src_frame=int(src_f[best_idx]),
            src_label=int(src_l[best_idx]),
            p_same=round(float(p_same[best_idx]), 4),
            p_div=round(float(p_div[best_idx]), 4),
            chosen=bool(chosen[best_idx]),
        )

    def format_candidates(edge_indices, r, t, g, src_det):
        src_area = max(float(src_det['area']), 1.0)
        items = []
        for idx in edge_indices:
            dl = int(dst_l[idx])
            dst_det = det_by_key.get((t + g, dl))
            dst_area = float(dst_det['area']) if dst_det else 0.0
            items.append(dict(
                dst_label=dl,
                dst_track_id=int(dst_det['track_id']) if dst_det else -1,
                x=round(float(dst_det['x']), 2) if dst_det else None,
                y=round(float(dst_det['y']), 2) if dst_det else None,
                area=dst_area,
                area_ratio=round(dst_area / src_area, 3),
                distance=round(float(dist[idx]), 2),
                gate=round(float(gate[idx]), 2),
                p_same=round(float(p_same[idx]), 4),
                p_div=round(float(p_div[idx]), 4),
                mi=round(float(mi[idx]), 4),
                chosen=bool(chosen[idx]),
                best_other_predecessor=best_competitor(r, t + g, dl, t, int(src_det['instance_id'])),
            ))
        items.sort(key=lambda c: (-max(c['p_div'], c['p_same']), c['distance'], c['dst_label']))
        return items

    # 1. Division candidates (round 1)
    div_events = []
    routed_r1_sources = set()
    for (t, sl), idxs in sorted(outgoing_r1.items()):
        src_det = det_by_key.get((t, sl))
        if src_det is None:
            continue
        p_divs = p_div[idxs]
        mis = mi[idxs]
        ch = chosen[idxs]
        chosen_targets = [int(dst_l[i]) for i in idxs if chosen[i]]

        already_divided = len(chosen_targets) == 2
        hesitant_single = bool((not already_divided) and np.any((p_divs >= config.div_low) & (p_divs < config.div_high)))
        sorted_pdiv = np.sort(p_divs)[::-1]
        hesitant_pair = (
            (not already_divided)
            and len(sorted_pdiv) >= 2
            and sorted_pdiv[0] >= config.div_low
            and sorted_pdiv[1] >= config.div_pair_low
        )
        uncertain_chosen_div = config.review_chosen_divisions and already_divided and (
            float(p_div[idxs][ch].min()) < config.div_review_high or float(mis[ch].max()) >= config.mi_thresh
        )
        if not (hesitant_single or hesitant_pair or uncertain_chosen_div):
            continue

        routed_r1_sources.add((t, sl))
        if len(chosen_targets) == 2:
            progct_decision = 'division'
        elif len(chosen_targets) == 1:
            progct_decision = 'continuation'
        else:
            progct_decision = 'unmatched'

        top_div = float(sorted_pdiv[0])
        second_div = float(sorted_pdiv[1]) if len(sorted_pdiv) >= 2 else 0.0
        priority = float(mis.max()) + (0.5 - abs(top_div - 0.5)) + 0.5 * min(second_div, 0.5)
        div_events.append(dict(
            event_id=f'div_t{t:04d}_m{sl}',
            kind='division_candidate',
            round=1,
            frame=t,
            g=1,
            dst_frame=t + 1,
            src_label=sl,
            src=_det_summary(src_det),
            progct_decision=progct_decision,
            progct_targets=chosen_targets,
            priority=round(priority, 4),
            candidates=format_candidates(idxs, 1, t, 1, src_det),
        ))

    # 2. Link / gap-closing candidates (round 1 and round >= 2)
    link_events = []
    for (r, t, g, sl), idxs in sorted(outgoing_solver.items()):
        if r == 1 and (t, sl) in routed_r1_sources:
            continue
        src_det = det_by_key.get((t, sl))
        if src_det is None:
            continue
        ps = p_same[idxs]
        mis = mi[idxs]
        ch = chosen[idxs]
        chosen_targets = [int(dst_l[i]) for i in idxs if chosen[i]]
        if r == 1 and len(chosen_targets) == 2:
            continue

        uncertain_chosen = bool(ch.any() and (float(ps[ch].min()) < config.link_high or float(mis[ch].max()) >= config.mi_thresh))
        hesitant_unchosen = bool((~ch.any() or float(ps[ch].min()) < config.link_high) and np.any(ps[~ch] >= config.link_low))
        if not (uncertain_chosen or hesitant_unchosen):
            continue

        closeness = float(np.minimum(ps, 1.0 - ps).max())
        priority = float(mis.max()) + closeness
        link_events.append(dict(
            event_id=f'link_r{r}_t{t:04d}_g{g}_s{sl}',
            kind='link_candidate',
            round=r,
            frame=t,
            g=g,
            dst_frame=t + g,
            src_label=sl,
            src=_det_summary(src_det),
            progct_decision='continuation' if chosen_targets else 'unmatched',
            progct_targets=chosen_targets,
            priority=round(priority, 4),
            candidates=format_candidates(idxs, r, t, g, src_det),
        ))

    # 3. Internal premature track terminations (candidates for on-demand ROI re-segmentation)
    r1_gates = gate[rnd == 1]
    median_gate = float(np.median(r1_gates)) if r1_gates.size else 32.0
    border_margin = max(config.min_border_px, config.border_gate_factor * median_gate)
    if shape is not None:
        height, width = shape
    else:
        height = int(np.ceil(df['y'].max() + border_margin + 1)) if len(df) else 0
        width = int(np.ceil(df['x'].max() + border_margin + 1)) if len(df) else 0

    tracks_by_id = defaultdict(list)
    for row in df.sort_values('frame_index').to_dict('records'):
        tracks_by_id[int(row['track_id'])].append(row)

    starts_by_frame = defaultdict(list)
    for tid, obs in tracks_by_id.items():
        if tid not in pred_parent and int(obs[0]['frame_index']) > (frames[0] if frames else 0):
            starts_by_frame[int(obs[0]['frame_index'])].append(obs[0])

    term_events = []
    for tid, obs in sorted(tracks_by_id.items()):
        end_det = obs[-1]
        t_end = int(end_det['frame_index'])
        if t_end >= last_frame or tid in dividing_tracks:
            continue
        x, y = float(end_det['x']), float(end_det['y'])
        border_dist = min(x, y, max(0.0, width - 1 - x), max(0.0, height - 1 - y))
        if shape is not None and border_dist < border_margin:
            continue

        if len(obs) >= 2:
            prev = obs[-2]
            dt_prev = max(1, t_end - int(prev['frame_index']))
            vx = (x - float(prev['x'])) / dt_prev
            vy = (y - float(prev['y'])) / dt_prev
        else:
            vx, vy = 0.0, 0.0
        pred_x, pred_y = x + vx, y + vy

        src_area = max(float(end_det['area']), 1.0)
        orphans = []
        for dt in range(2, config.max_reseg_gap + 1):
            f_target = t_end + dt
            if f_target > last_frame:
                break
            search_r = median_gate * np.sqrt(dt)
            ex, ey = x + vx * dt, y + vy * dt
            for st in starts_by_frame.get(f_target, ()):
                d_pred = float(np.hypot(float(st['x']) - ex, float(st['y']) - ey))
                d_raw = float(np.hypot(float(st['x']) - x, float(st['y']) - y))
                d = min(d_pred, d_raw)
                if d <= search_r:
                    orphans.append(dict(
                        frame=f_target,
                        gap=dt,
                        label=int(st['instance_id']),
                        track_id=int(st['track_id']),
                        x=round(float(st['x']), 2),
                        y=round(float(st['y']), 2),
                        distance=round(d, 2),
                        area_ratio=round(float(st['area']) / src_area, 3),
                    ))
        orphans.sort(key=lambda o: (o['gap'], o['distance'], o['label']))
        if config.skip_empty_terminations and not orphans:
            continue
        priority = (1.0 if orphans else 0.0) + min(len(obs), 5) * 0.1
        term_events.append(dict(
            event_id=f'term_t{t_end:04d}_s{int(end_det["instance_id"])}',
            kind='track_termination',
            frame=t_end,
            src_label=int(end_det['instance_id']),
            track_id=tid,
            track_length=len(obs),
            src=_det_summary(end_det),
            velocity=[round(vx, 2), round(vy, 2)],
            predicted_next_xy=[round(pred_x, 2), round(pred_y, 2)],
            border_distance=round(float(border_dist), 2),
            gate=round(median_gate, 2),
            priority=round(priority, 4),
            orphan_starts=orphans,
        ))

    def cap(items):
        items.sort(key=lambda ev: (-ev['priority'], ev['frame'], ev['src_label']))
        if config.max_events_per_kind is not None:
            items = items[:config.max_events_per_kind]
        return items

    div_events = cap(div_events)
    link_events = cap(link_events)
    term_events = cap(term_events)
    events = div_events + link_events + term_events

    well_name = well if well is not None else well_run_dir.name
    return dict(
        well=well_name,
        n_frames=len(frames),
        n_detections=len(df),
        n_r1_edges=int((rnd == 1).sum()),
        image_shape=list(shape) if shape is not None else None,
        border_margin=round(border_margin, 2),
        counts=dict(
            division_candidate=len(div_events),
            link_candidate=len(link_events),
            track_termination=len(term_events),
            total=len(events),
        ),
        events=events,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description='Route uncertain ProGCT events for System-2 visual inspection.')
    parser.add_argument('--run', required=True, help='ProGCT run directory containing <well>/edges.npz')
    parser.add_argument('--data-root', default=None, help='Optional CTC dataset root for image shapes / masks')
    parser.add_argument('--wells', nargs='*', default=None, help='Optional subset of wells to process')
    parser.add_argument('--output-root', required=True, help='New output directory (must not already exist)')
    parser.add_argument('--div-low', type=float, default=RouterConfig.div_low)
    parser.add_argument('--div-high', type=float, default=RouterConfig.div_high)
    parser.add_argument('--link-low', type=float, default=RouterConfig.link_low)
    parser.add_argument('--link-high', type=float, default=RouterConfig.link_high)
    parser.add_argument('--mi-thresh', type=float, default=RouterConfig.mi_thresh)
    parser.add_argument('--max-events-per-kind', type=int, default=None)
    args = parser.parse_args(argv)

    out_root = Path(args.output_root)
    if out_root.exists():
        raise FileExistsError(f'Refusing to overwrite existing output directory: {out_root}')

    run_dir = Path(args.run)
    wells = args.wells or sorted(p.name for p in run_dir.iterdir() if p.is_dir() and (p / 'edges.npz').is_file())
    if not wells:
        raise FileNotFoundError(f'No <well>/edges.npz directories found under {run_dir}')

    cfg = RouterConfig(
        div_low=args.div_low,
        div_high=args.div_high,
        link_low=args.link_low,
        link_high=args.link_high,
        mi_thresh=args.mi_thresh,
        max_events_per_kind=args.max_events_per_kind,
    )

    out_root.mkdir(parents=True, exist_ok=False)
    summary_wells = {}
    totals = defaultdict(int)
    for w in wells:
        res = route_well(run_dir / w, data_root=args.data_root, well=w, config=cfg)
        (out_root / f'{w}_events.json').write_text(json.dumps(res, indent=2), encoding='utf-8')
        summary_wells[w] = dict(
            n_frames=res['n_frames'],
            n_detections=res['n_detections'],
            n_r1_edges=res['n_r1_edges'],
            counts=res['counts'],
        )
        for k, v in res['counts'].items():
            totals[k] += v

    summary = dict(
        run=str(run_dir),
        data_root=str(args.data_root) if args.data_root else None,
        config=cfg.__dict__,
        totals=dict(totals),
        wells=summary_wells,
    )
    (out_root / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
