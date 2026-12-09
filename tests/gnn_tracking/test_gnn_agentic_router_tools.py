"""Unit tests for models/agentic_tracking/{router,tools}.py on synthetic temporary CTC sequences."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import tifffile

from models.agentic_tracking.router import RouterConfig, main as router_main, route_well
from models.agentic_tracking.tools import VideoWorkspace


def _write_synthetic_ctc_and_run(root):
    """Build a 5-frame 128x128 synthetic CTC video 's01' and a synthetic ProGCT run directory:
    - Cell M (label 1, track 1) at (64, 64) in frames 0..1 divides hesitantly at frame 1 -> daughters 2, 3 in frame 2..4
      (p_div = 0.38 and 0.34, below 0.5, so ProGCT only linked 1 -> 2 as continuation and left 3 starting track 3).
    - Competitor cell 4 (track 4) at (92, 64) continues cleanly to label 4 across frames 0..4 (p_same = 0.99).
    - Internal vanishing cell 5 (track 5) moves (50, 30) -> (54, 30) in frames 0..1, is missed in frames 2..3
      (an unsegmented bright spot sits at (58, 30) in frame 2!), and reappears as orphan label 6 (track 6) at (66, 30)
      in frame 4 (gap = 3).
    - Border cell 7 (track 7) at (4, 64) disappears after frame 1 (near border -> must NOT trigger track_termination).
    """
    data_dir = root / 'data'
    (data_dir / 's01').mkdir(parents=True)
    tra = data_dir / 's01_GT' / 'TRA'
    tra.mkdir(parents=True)

    run_dir = root / 'run' / 's01'
    run_dir.mkdir(parents=True)

    rows = []
    for t in range(5):
        mask = np.zeros((128, 128), dtype=np.uint16)
        raw = np.full((128, 128), 100, dtype=np.uint16)

        def paint(lbl, cx, cy, half=3, intensity=900):
            mask[cy - half:cy + half + 1, cx - half:cx + half + 1] = lbl
            raw[cy - half:cy + half + 1, cx - half:cx + half + 1] = intensity

        if t <= 1:
            paint(1, 64, 64, half=4, intensity=1200)
            rows.append((t, 1, 1, 64.0, 64.0, 81.0, 1200.0))
        else:
            paint(2, 58, 64, half=3, intensity=850)
            paint(3, 70, 64, half=3, intensity=840)
            rows.append((t, 2, 1, 58.0, 64.0, 49.0, 850.0))
            rows.append((t, 3, 3, 70.0, 64.0, 49.0, 840.0))

        paint(4, 92, 64, half=3, intensity=800)
        rows.append((t, 4, 4, 92.0, 64.0, 49.0, 800.0))

        if t == 0:
            paint(5, 50, 30, half=3, intensity=820)
            rows.append((t, 5, 5, 50.0, 30.0, 49.0, 820.0))
        elif t == 1:
            paint(5, 54, 30, half=3, intensity=820)
            rows.append((t, 5, 5, 54.0, 30.0, 49.0, 820.0))
        elif t == 2:
            # Unsegmented glowing nucleus in the raw image (mask remains 0!)
            raw[27:34, 55:62] = 950
        elif t == 4:
            paint(6, 66, 30, half=3, intensity=810)
            rows.append((t, 6, 6, 66.0, 30.0, 49.0, 810.0))

        if t <= 1:
            paint(7, 4, 64, half=2, intensity=750)
            rows.append((t, 7, 7, 4.0, 64.0, 25.0, 750.0))

        tifffile.imwrite(data_dir / 's01' / f't{t:03d}.tif', raw)
        tifffile.imwrite(tra / f'man_track{t:03d}.tif', mask)

    df = pd.DataFrame(rows, columns=['frame_index', 'instance_id', 'track_id', 'x', 'y', 'area', 'mean_intensity'])
    # Inject forbidden GT-like columns to verify router/tools never expose them
    df['cell_id'] = 999
    df['mother_cell'] = 888
    df['dataset'] = 'LEAK_TEST'
    df.to_csv(run_dir / 'instance_tracks.csv', index=False)

    edge_rows = [
        # (round, src_frame, g, src_label, dst_label, dist, gate, p_same, p_div, mi, in_solver, chosen)
        (1, 0, 1, 1, 1, 0.0, 30.0, 0.99, 0.00, 0.001, True, True),
        (1, 0, 1, 4, 4, 0.0, 30.0, 0.99, 0.00, 0.001, True, True),
        (1, 0, 1, 5, 5, 4.0, 30.0, 0.98, 0.00, 0.002, True, True),
        (1, 0, 1, 7, 7, 0.0, 30.0, 0.97, 0.00, 0.002, True, True),
        # Frame 1 -> 2: hesitant division of label 1 into 2 and 3, plus a weak edge to competitor 4
        (1, 1, 1, 1, 2, 6.0, 30.0, 0.52, 0.38, 0.140, True, True),
        (1, 1, 1, 1, 3, 6.0, 30.0, 0.12, 0.34, 0.130, True, False),
        (1, 1, 1, 1, 4, 28.0, 30.0, 0.01, 0.02, 0.010, True, False),
        (1, 1, 1, 4, 4, 0.0, 30.0, 0.99, 0.00, 0.001, True, True),
        # Frame 2 -> 3: uncertain continuation on label 3
        (1, 2, 1, 2, 2, 0.0, 30.0, 0.98, 0.00, 0.001, True, True),
        (1, 2, 1, 3, 3, 0.0, 30.0, 0.61, 0.00, 0.095, True, True),
        (1, 2, 1, 4, 4, 0.0, 30.0, 0.99, 0.00, 0.001, True, True),
        # Frame 3 -> 4
        (1, 3, 1, 2, 2, 0.0, 30.0, 0.99, 0.00, 0.001, True, True),
        (1, 3, 1, 3, 3, 0.0, 30.0, 0.98, 0.00, 0.001, True, True),
        (1, 3, 1, 4, 4, 0.0, 30.0, 0.99, 0.00, 0.001, True, True),
    ]
    arr = np.array(edge_rows, dtype=object)
    np.savez_compressed(
        run_dir / 'edges.npz',
        round=arr[:, 0].astype(np.int8),
        src_frame=arr[:, 1].astype(np.int32),
        g=arr[:, 2].astype(np.int8),
        src_label=arr[:, 3].astype(np.int64),
        dst_label=arr[:, 4].astype(np.int64),
        distance=arr[:, 5].astype(np.float32),
        gate=arr[:, 6].astype(np.float32),
        p=arr[:, 7].astype(np.float32),
        p_div=arr[:, 8].astype(np.float32),
        mi=arr[:, 9].astype(np.float32),
        in_solver=arr[:, 10].astype(bool),
        chosen=arr[:, 11].astype(bool),
        logits=np.zeros((len(edge_rows), 3), dtype=np.float32),
    )
    return data_dir, run_dir.parent


class TestAgenticRouterAndTools(unittest.TestCase):
    def test_router_packages_division_link_and_internal_termination_without_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir, run_parent = _write_synthetic_ctc_and_run(root)
            res = route_well(run_parent / 's01', data_root=data_dir, well='s01', config=RouterConfig())

            serialized = json.dumps(res)
            self.assertNotIn('LEAK_TEST', serialized)
            self.assertNotIn('mother_cell', serialized)
            self.assertNotIn('cell_id', serialized)

            by_kind = {k: [e for e in res['events'] if e['kind'] == k]
                       for k in ('division_candidate', 'link_candidate', 'track_termination')}

            self.assertEqual(len(by_kind['division_candidate']), 1)
            div_ev = by_kind['division_candidate'][0]
            self.assertEqual((div_ev['frame'], div_ev['src_label']), (1, 1))
            self.assertEqual([c['dst_label'] for c in div_ev['candidates'][:2]], [2, 3])
            cand4 = [c for c in div_ev['candidates'] if c['dst_label'] == 4][0]
            self.assertEqual(cand4['best_other_predecessor']['src_label'], 4)
            self.assertTrue(cand4['best_other_predecessor']['chosen'])

            # Uncertain link at frame 2 label 3 is routed, while frame 1 label 1 is not double-routed
            link_keys = [(e['frame'], e['src_label']) for e in by_kind['link_candidate']]
            self.assertIn((2, 3), link_keys)
            self.assertNotIn((1, 1), link_keys)

            # Track 5 (internal) triggers termination with velocity [4, 0] and orphan track 6 at frame 4 (gap=3),
            # whereas border track 7 at x=4 is excluded by border_margin.
            term_labels = [e['src_label'] for e in by_kind['track_termination']]
            self.assertIn(5, term_labels)
            self.assertNotIn(7, term_labels)
            term5 = [e for e in by_kind['track_termination'] if e['src_label'] == 5][0]
            self.assertEqual(term5['velocity'], [4.0, 0.0])
            self.assertEqual(term5['predicted_next_xy'], [58.0, 30.0])
            self.assertEqual([o['label'] for o in term5['orphan_starts']], [6])

    def test_cli_refuses_overwrite_and_writes_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir, run_parent = _write_synthetic_ctc_and_run(root)
            out_dir = root / 'routed_out'
            self.assertEqual(router_main(['--run', str(run_parent), '--data-root', str(data_dir),
                                          '--output-root', str(out_dir)]), 0)
            self.assertTrue((out_dir / 'summary.json').is_file())
            self.assertTrue((out_dir / 's01_events.json').is_file())
            with self.assertRaises(FileExistsError):
                router_main(['--run', str(run_parent), '--output-root', str(out_dir)])

    def test_workspace_visual_graph_and_resegment_tools(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir, run_parent = _write_synthetic_ctc_and_run(root)
            res = route_well(run_parent / 's01', data_root=data_dir, well='s01')
            ws = VideoWorkspace(data_dir, 's01', run_parent / 's01')

            div_ev = [e for e in res['events'] if e['kind'] == 'division_candidate'][0]
            png_path = root / 'renders' / 'div.png'
            view = ws.render_event_view(div_ev, half_window=2, out_path=png_path)
            self.assertTrue(png_path.is_file())
            self.assertEqual(view['tag_map']['M'], 1)
            self.assertEqual(view['tag_map']['C1'], 2)
            self.assertEqual(view['tag_map']['C2'], 3)
            self.assertEqual(view['frames_shown'], [0, 1, 2, 3])

            ctx = ws.query_graph_context(1, 5)
            self.assertTrue(ctx['found'])
            self.assertEqual(ctx['velocity'], [4.0, 0.0])
            self.assertEqual(ctx['track_span'], [0, 1])

            # Mock segmenter thresholding raw crop > 500: should recover the unsegmented nucleus at (58, 30) in frame 2
            # while rejecting any mask that overlaps existing segmented cells!
            from scipy.ndimage import label as cc_label

            def mock_segmenter(raw_crop, prompt_local_xy=None, cellprob_threshold=-2.0, flow_threshold=0.6):
                lbls, _ = cc_label(raw_crop > 500)
                return lbls

            reseg = ws.resegment_roi(frame=2, center_xy=(58.0, 30.0), roi_radius=40,
                                     prompt_xy=(58.0, 30.0), segmenter=mock_segmenter)
            self.assertTrue(reseg['valid_frame'])
            self.assertGreater(reseg['prompt_signal_zscore'], 5.0)
            self.assertEqual(len(reseg['candidates']), 1)
            cand = reseg['candidates'][0]
            self.assertAlmostEqual(cand['x'], 58.0, delta=1.0)
            self.assertAlmostEqual(cand['y'], 30.0, delta=1.0)
            self.assertEqual(cand['overlap_with_existing'], 0.0)


if __name__ == '__main__':
    unittest.main()
