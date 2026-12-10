"""
tools.py
========
Deterministic visual, graph and ROI re-segmentation tools callable by the System-2 tracking agent on top of a CTC
sequence and a ProGCT per-well output directory.

    VideoWorkspace.inspect_temporal_crop   render a 2-row x K-frame local strip (top: window-normalized raw
                                           fluorescence; bottom: instance contours + M/S and C1..Ck tags)
    VideoWorkspace.render_event_view       convenience wrapper turning a routed event dict into a tagged visual strip
    VideoWorkspace.query_graph_context     local incoming/outgoing ProGCT edges, track span and velocity of a cell
    VideoWorkspace.resegment_roi           on-demand ROI re-segmentation (via an injected Cellpose/SAM callable on the
                                           server) filtered against existing masks, plus local fluorescence z-score
"""
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion
import tifffile

from models.agentic_tracking.router import _load_detections_and_shape
from models.gnn_tracking.edge_record import load_edges
from utils.ctc import sequence

CANDIDATE_PALETTE = ('#06D6A0', '#FF4D6D', '#4CC9F0', '#F77F00', '#C77DFF', '#90BE6D')
SOURCE_COLOR = '#FFD166'
NEIGHBOUR_COLOR = '#8A8A8A'


def _hex_to_rgb(hex_color):
    h = hex_color.lstrip('#')
    return np.array([int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)], dtype=np.float32) / 255.0


def _contour_mask(binary_mask):
    if not np.any(binary_mask):
        return binary_mask
    interior = binary_erosion(binary_mask, iterations=1, border_value=0)
    return binary_mask & (~interior)


class CellposeROISegmenter:
    """Lazy server-side wrapper around Cellpose / Cellpose-SAM for on-demand ROI re-segmentation."""
    def __init__(self, model_type='cpsam', pretrained_model=None, gpu=True):
        from cellpose import models
        kwargs = dict(gpu=gpu)
        if pretrained_model is not None:
            kwargs['pretrained_model'] = str(pretrained_model)
        else:
            kwargs['model_type'] = model_type
        self.model = models.CellposeModel(**kwargs)

    def __call__(self, raw_crop, prompt_local_xy=None, cellprob_threshold=-2.0, flow_threshold=0.6):
        result = self.model.eval(
            raw_crop,
            cellprob_threshold=float(cellprob_threshold),
            flow_threshold=float(flow_threshold),
        )
        masks = result[0]
        return np.asarray(masks, dtype=np.int32)


class VideoWorkspace:
    """Lazy per-video workspace exposing read-only visual, graph and ROI re-segmentation tools (zero GT access)."""
    def __init__(self, data_root, well, well_run_dir):
        self.data_root = Path(data_root)
        self.well = well
        self.well_run_dir = Path(well_run_dir)
        self._frame_paths = {int(t): (img_p, msk_p) for t, img_p, msk_p in sequence(self.data_root, self.well)}
        self.frames = sorted(self._frame_paths)
        self._raw_cache = {}
        self._mask_cache = {}

        self.edges = load_edges(self.well_run_dir / 'edges.npz')
        self.df, self.shape = _load_detections_and_shape(self.well_run_dir, data_root=self.data_root, well=self.well)

        self.det_by_key = {}
        self.tracks_by_id = defaultdict(list)
        for row in self.df.sort_values('frame_index').to_dict('records'):
            t, lbl, tid = int(row['frame_index']), int(row['instance_id']), int(row['track_id'])
            self.det_by_key[(t, lbl)] = row
            self.tracks_by_id[tid].append(row)

        self._out_edges = defaultdict(list)
        self._in_edges = defaultdict(list)
        e = self.edges
        n = len(e['round'])
        p_div = e['p_div'] if 'p_div' in e else np.zeros(n, np.float32)
        mi = e['mi'] if 'mi' in e else np.zeros(n, np.float32)
        for i in range(n):
            t, g = int(e['src_frame'][i]), int(e['g'][i])
            sl, dl = int(e['src_label'][i]), int(e['dst_label'][i])
            rec = dict(
                round=int(e['round'][i]),
                src_frame=t,
                dst_frame=t + g,
                g=g,
                src_label=sl,
                dst_label=dl,
                distance=round(float(e['distance'][i]), 2),
                gate=round(float(e['gate'][i]), 2),
                p_same=round(float(e['p'][i]), 4),
                p_div=round(float(p_div[i]), 4),
                mi=round(float(mi[i]), 4),
                in_solver=bool(e['in_solver'][i]),
                chosen=bool(e['chosen'][i]),
            )
            self._out_edges[(t, sl)].append(rec)
            self._in_edges[(t + g, dl)].append(rec)

    def raw_frame(self, frame):
        frame = int(frame)
        if frame not in self._raw_cache:
            self._raw_cache[frame] = tifffile.imread(self._frame_paths[frame][0])
        return self._raw_cache[frame]

    def mask_frame(self, frame):
        frame = int(frame)
        if frame not in self._mask_cache:
            self._mask_cache[frame] = tifffile.imread(self._frame_paths[frame][1])
        return self._mask_cache[frame]

    def _crop_box(self, center_xy, radius):
        h, w = self.shape
        cx, cy = float(center_xy[0]), float(center_xy[1])
        r = int(max(16, round(radius)))
        x0 = max(0, min(w - 1, int(round(cx)) - r))
        y0 = max(0, min(h - 1, int(round(cy)) - r))
        x1 = max(x0 + 1, min(w, int(round(cx)) + r))
        y1 = max(y0 + 1, min(h, int(round(cy)) + r))
        return x0, y0, x1, y1

    def inspect_temporal_crop(self, center_frame, center_xy, tagged_labels_by_frame=None, half_window=1,
                              crop_radius=64, contrast_clip=(1.0, 99.5), crosshairs_by_frame=None, out_path=None):
        """Render a fast 2-row x K-column multi-frame crop via NumPy + PIL (top: raw fluorescence; bottom: contours + tags).
        tagged_labels_by_frame: {frame: [(label, tag_str, hex_color), ...]}."""
        from PIL import Image, ImageDraw

        tagged_labels_by_frame = tagged_labels_by_frame or {}
        crosshairs_by_frame = crosshairs_by_frame or {}
        f_min, f_max = self.frames[0], self.frames[-1]
        f_lo = max(f_min, int(center_frame) - int(half_window))
        f_hi = min(f_max, int(center_frame) + int(half_window))
        frames_shown = [f for f in self.frames if f_lo <= f <= f_hi]

        x0, y0, x1, y1 = self._crop_box(center_xy, crop_radius)
        raw_crops = [self.raw_frame(f)[y0:y1, x0:x1].astype(np.float32) for f in frames_shown]
        mask_crops = [self.mask_frame(f)[y0:y1, x0:x1] for f in frames_shown]

        stacked = np.stack(raw_crops, axis=0)
        lo_val, hi_val = np.percentile(stacked, [float(contrast_clip[0]), float(contrast_clip[1])])
        if hi_val <= lo_val:
            hi_val = lo_val + 1.0
        norm_crops = [np.clip((rc - lo_val) / (hi_val - lo_val), 0.0, 1.0) for rc in raw_crops]

        ch, cw = raw_crops[0].shape
        scale = max(1, min(4, int(round(192.0 / max(ch, cw, 1)))))
        th, tw = ch * scale, cw * scale
        pad, header_h = 4, 18
        k = len(frames_shown)
        canvas_w = k * tw + (k + 1) * pad
        canvas_h = header_h + 2 * th + 3 * pad

        canvas = np.full((canvas_h, canvas_w, 3), 17, dtype=np.uint8)
        nb_rgb = _hex_to_rgb(NEIGHBOUR_COLOR)
        text_overlays = []
        crosshair_overlays = []

        for col, (f, gray, msk) in enumerate(zip(frames_shown, norm_crops, mask_crops)):
            rgb_top = np.repeat(gray[:, :, None], 3, axis=2)
            rgb_bot = rgb_top.copy() * 0.85

            tagged = {int(lbl): (tag, color) for lbl, tag, color in tagged_labels_by_frame.get(f, ())}
            for lbl in np.unique(msk):
                lbl = int(lbl)
                if lbl <= 0:
                    continue
                edge = _contour_mask(msk == lbl)
                if lbl in tagged:
                    rgb_bot[edge] = _hex_to_rgb(tagged[lbl][1])
                else:
                    rgb_bot[edge] = 0.5 * rgb_bot[edge] + 0.5 * nb_rgb

            top_u8 = np.clip(rgb_top * 255.0, 0, 255).astype(np.uint8)
            bot_u8 = np.clip(rgb_bot * 255.0, 0, 255).astype(np.uint8)
            if scale > 1:
                top_u8 = np.repeat(np.repeat(top_u8, scale, axis=0), scale, axis=1)
                bot_u8 = np.repeat(np.repeat(bot_u8, scale, axis=0), scale, axis=1)

            x_off = pad + col * (tw + pad)
            y_top = header_h + pad
            y_bot = header_h + 2 * pad + th
            canvas[y_top:y_top + th, x_off:x_off + tw] = top_u8
            canvas[y_bot:y_bot + th, x_off:x_off + tw] = bot_u8

            text_overlays.append((x_off + 4, 3, f't = {f}', (235, 235, 235), False))
            for lbl, (tag, color) in tagged.items():
                ys, xs = np.nonzero(msk == lbl)
                if xs.size:
                    tx = x_off + int(round(float(xs.mean()) * scale))
                    ty = y_bot + max(2, int(round(float(ys.min()) * scale)) - 12)
                    rgb_tuple = tuple(int(round(v * 255)) for v in _hex_to_rgb(color))
                    text_overlays.append((tx, ty, str(tag), rgb_tuple, True))

            for px, py in crosshairs_by_frame.get(f, ()):
                lx, ly = (float(px) - x0) * scale, (float(py) - y0) * scale
                if 0 <= lx < tw and 0 <= ly < th:
                    crosshair_overlays.append((x_off + int(round(lx)), y_bot + int(round(ly))))

        pil_img = Image.fromarray(canvas)
        draw = ImageDraw.Draw(pil_img)
        for tx, ty, label_str, rgb_tuple, boxed in text_overlays:
            if boxed:
                w_est = max(12, 7 * len(label_str))
                bx0 = max(0, tx - w_est // 2 - 2)
                by0 = max(0, ty - 1)
                draw.rectangle([bx0, by0, bx0 + w_est + 3, by0 + 12], fill=(10, 10, 10))
                draw.text((bx0 + 2, by0 + 1), label_str, fill=rgb_tuple)
            else:
                draw.text((tx, ty), label_str, fill=rgb_tuple)

        for cx_px, cy_px in crosshair_overlays:
            draw.line([(cx_px - 4, cy_px), (cx_px + 4, cy_px)], fill=(255, 89, 94), width=2)
            draw.line([(cx_px, cy_px - 4), (cx_px, cy_px + 4)], fill=(255, 89, 94), width=2)

        if out_path is not None:
            out_path = Path(out_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            pil_img.save(out_path)
        image_rgb = np.asarray(pil_img)

        return dict(
            frames_shown=frames_shown,
            crop_box=[x0, y0, x1, y1],
            contrast_clip=list(contrast_clip),
            image_shape=list(image_rgb.shape),
            out_path=str(out_path) if out_path is not None else None,
            image_rgb=image_rgb,
        )

    def render_event_view(self, event, half_window=2, crop_scale=1.6, contrast_clip=(1.0, 99.5),
                          max_candidates=4, out_path=None):
        """Render a tagged multi-frame visual strip tailored to a routed event and return the tag -> label map."""
        t = int(event['frame'])
        src_det = event['src']
        center_xy = (src_det['x'], src_det['y'])
        src_tag = 'M' if event['kind'] == 'division_candidate' else 'S'

        tagged = defaultdict(list)
        src_tid = int(src_det['track_id'])
        for obs in self.tracks_by_id.get(src_tid, ()):
            f_obs = int(obs['frame_index'])
            if f_obs <= t:
                tagged[f_obs].append((int(obs['instance_id']), src_tag, SOURCE_COLOR))

        tag_map = {src_tag: int(event['src_label'])}
        crosshairs = defaultdict(list)
        gates = [float(event.get('gate', 48.0))]

        if event['kind'] in ('division_candidate', 'link_candidate'):
            dst_f = int(event['dst_frame'])
            for idx, cand in enumerate(event.get('candidates', ())[:max_candidates]):
                ctag = f'C{idx + 1}'
                color = CANDIDATE_PALETTE[idx % len(CANDIDATE_PALETTE)]
                dl = int(cand['dst_label'])
                tag_map[ctag] = dl
                gates.append(float(cand.get('gate', 48.0)))
                ctid = int(cand.get('dst_track_id', -1))
                tagged[dst_f].append((dl, ctag, color))
                if ctid >= 0:
                    for obs in self.tracks_by_id.get(ctid, ()):
                        f_obs = int(obs['frame_index'])
                        if f_obs > dst_f:
                            tagged[f_obs].append((int(obs['instance_id']), ctag, color))
            center_frame = t + max(1, int(event.get('g', 1))) // 2
        else:
            vx, vy = event.get('velocity', [0.0, 0.0])
            for dt in range(1, max(2, int(half_window)) + 1):
                crosshairs[t + dt].append((src_det['x'] + vx * dt, src_det['y'] + vy * dt))
            for idx, orph in enumerate(event.get('orphan_starts', ())[:max_candidates]):
                otag = f'O{idx + 1}'
                color = CANDIDATE_PALETTE[idx % len(CANDIDATE_PALETTE)]
                tag_map[otag] = int(orph['label'])
                tagged[int(orph['frame'])].append((int(orph['label']), otag, color))
            center_frame = t + 1

        crop_radius = max(40.0, max(gates) * float(crop_scale))
        rendered = self.inspect_temporal_crop(
            center_frame=center_frame,
            center_xy=center_xy,
            tagged_labels_by_frame=tagged,
            half_window=half_window,
            crop_radius=crop_radius,
            contrast_clip=contrast_clip,
            crosshairs_by_frame=crosshairs,
            out_path=out_path,
        )
        return dict(
            event_id=event['event_id'],
            tag_map=tag_map,
            frames_shown=rendered['frames_shown'],
            crop_box=rendered['crop_box'],
            out_path=rendered['out_path'],
            image_shape=rendered['image_shape'],
            image_rgb=rendered['image_rgb'],
        )

    def query_graph_context(self, frame, label, round_=None):
        """Return inference-only local graph neighbours, track span and local velocity of (frame, label)."""
        key = (int(frame), int(label))
        det = self.det_by_key.get(key)
        if det is None:
            return dict(found=False, frame=int(frame), label=int(label))

        tid = int(det['track_id'])
        obs = self.tracks_by_id.get(tid, [])
        vx, vy = 0.0, 0.0
        for idx, r in enumerate(obs):
            if int(r['frame_index']) == int(frame) and idx > 0:
                prev = obs[idx - 1]
                dt = max(1, int(frame) - int(prev['frame_index']))
                vx = (float(r['x']) - float(prev['x'])) / dt
                vy = (float(r['y']) - float(prev['y'])) / dt
                break

        out_e = [e for e in self._out_edges.get(key, ()) if round_ is None or e['round'] == int(round_)]
        in_e = [e for e in self._in_edges.get(key, ()) if round_ is None or e['round'] == int(round_)]
        out_e.sort(key=lambda e: (-max(e['p_div'], e['p_same']), e['distance']))
        in_e.sort(key=lambda e: (-max(e['p_div'], e['p_same']), e['distance']))

        return dict(
            found=True,
            frame=int(frame),
            label=int(label),
            track_id=tid,
            x=round(float(det['x']), 2),
            y=round(float(det['y']), 2),
            area=float(det['area']),
            mean_intensity=round(float(det['mean_intensity']), 2),
            track_span=[int(obs[0]['frame_index']), int(obs[-1]['frame_index'])] if obs else [int(frame), int(frame)],
            track_length=len(obs),
            velocity=[round(vx, 2), round(vy, 2)],
            outgoing=out_e,
            incoming=in_e,
        )

    def resegment_roi(self, frame, center_xy, roi_radius=48, prompt_xy=None, cellprob_threshold=-2.0,
                      flow_threshold=0.6, min_area=15, max_overlap=0.25, segmenter=None):
        """Check a local ROI for an unsegmented nucleus: always computes local fluorescence z-score against
        unmasked background, and runs on-demand segmentation when `segmenter` is provided."""
        frame = int(frame)
        if frame not in self._frame_paths:
            return dict(valid_frame=False, frame=frame, candidates=[])

        x0, y0, x1, y1 = self._crop_box(center_xy, roi_radius)
        raw_crop = self.raw_frame(frame)[y0:y1, x0:x1].astype(np.float32)
        existing_crop = self.mask_frame(frame)[y0:y1, x0:x1]

        px, py = prompt_xy if prompt_xy is not None else center_xy
        lx = int(np.clip(round(float(px) - x0), 0, raw_crop.shape[1] - 1))
        ly = int(np.clip(round(float(py) - y0), 0, raw_crop.shape[0] - 1))

        bg_pixels = raw_crop[existing_crop == 0]
        if bg_pixels.size == 0:
            bg_pixels = raw_crop.ravel()
        bg_med = float(np.median(bg_pixels))
        bg_mad = float(np.median(np.abs(bg_pixels - bg_med))) * 1.4826
        bg_scale = max(bg_mad, 1.0)

        py0, py1 = max(0, ly - 2), min(raw_crop.shape[0], ly + 3)
        px0, px1 = max(0, lx - 2), min(raw_crop.shape[1], lx + 3)
        patch = raw_crop[py0:py1, px0:px1]
        prompt_z = (float(patch.mean()) - bg_med) / bg_scale
        prompt_on_existing = int(existing_crop[ly, lx])

        candidates = []
        if segmenter is not None:
            pred_mask = np.asarray(
                segmenter(
                    raw_crop,
                    prompt_local_xy=(lx, ly),
                    cellprob_threshold=cellprob_threshold,
                    flow_threshold=flow_threshold,
                ),
                dtype=np.int32,
            )
            if pred_mask.shape != raw_crop.shape:
                raise ValueError(f'Segmenter output shape {pred_mask.shape} != ROI shape {raw_crop.shape}')
            for cid in np.unique(pred_mask):
                cid = int(cid)
                if cid <= 0:
                    continue
                region = pred_mask == cid
                area = int(region.sum())
                if area < int(min_area):
                    continue
                overlap = float(np.mean(existing_crop[region] > 0))
                if overlap > float(max_overlap):
                    continue
                ys, xs = np.nonzero(region)
                gx = float(xs.mean()) + x0
                gy = float(ys.mean()) + y0
                mean_int = float(raw_crop[region].mean())
                candidates.append(dict(
                    candidate_id=len(candidates) + 1,
                    x=round(gx, 2),
                    y=round(gy, 2),
                    area=area,
                    mean_intensity=round(mean_int, 2),
                    signal_zscore=round((mean_int - bg_med) / bg_scale, 2),
                    overlap_with_existing=round(overlap, 3),
                    distance_to_prompt=round(float(np.hypot(gx - float(px), gy - float(py))), 2),
                ))
            candidates.sort(key=lambda c: (c['distance_to_prompt'], -c['signal_zscore']))

        return dict(
            valid_frame=True,
            frame=frame,
            roi_box=[x0, y0, x1, y1],
            prompt_xy=[round(float(px), 2), round(float(py), 2)],
            prompt_on_existing_label=prompt_on_existing,
            prompt_signal_zscore=round(prompt_z, 2),
            segmenter_ran=segmenter is not None,
            candidates=candidates,
        )
