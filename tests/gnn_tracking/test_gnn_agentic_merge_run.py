"""End-to-end unit tests for models/agentic_tracking/{merge,agent,run}.py on synthetic temporary CTC data."""
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from models.agentic_tracking.agent import parse_agent_json
from models.agentic_tracking.merge import TrackingGraph
from models.agentic_tracking.run import main as agentic_main
from models.gnn_tracking.edge_record import load_edges
from models.gnn_tracking.evaluate_answers import load_well
from tests.gnn_tracking.test_gnn_agentic_router_tools import _write_synthetic_ctc_and_run
from utils.ctc import sequence
from utils.ctc_export import export_res
from utils.division_metrics import predicted_divisions


def _add_gt_track_table(data_dir):
    """Write man_track.txt matching _write_synthetic_ctc_and_run so evaluate_answers can score the merged output."""
    tra = Path(data_dir) / 's01_GT' / 'TRA'
    lines = [
        '1 0 1 0',     # mother cell divides after frame 1
        '2 2 4 1',     # daughter 1
        '3 2 4 1',     # daughter 2
        '4 0 4 0',     # steady neighbour
        '5 0 1 0',     # cell vanishing across frames 2..3
        '6 4 4 5',     # single-child continuation after 2 missed frames (g=3)
        '7 0 1 0',     # border cell leaving FOV
    ]
    (tra / 'man_track.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')


class TestAgenticMergeAndRun(unittest.TestCase):
    def test_parse_agent_json_handles_thinking_tags_and_fences(self):
        raw = "<think>Checking C1 and C2 symmetry across frames 0..3.</think>\n```json\n{\"decision\": \"DIVIDE\", \"targets\": [\"C1\", \"C2\"], \"reason\": \"symmetric split\"}\n```"
        parsed = parse_agent_json(raw)
        self.assertEqual(parsed['decision'], 'DIVIDE')
        self.assertEqual(parsed['targets'], ['C1', 'C2'])
        self.assertIsNone(parse_agent_json("no json here"))

    def test_tracking_graph_protects_confident_competitors_and_prevents_malformed_divisions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, run_parent = _write_synthetic_ctc_and_run(root)
            tracks_df = pd.read_csv(run_parent / 's01' / 'instance_tracks.csv')
            edges = load_edges(run_parent / 's01' / 'edges.npz')

            g = TrackingGraph(tracks_df, lineage_dict={}, edges=edges, protect_thresh=0.85)
            ev = dict(frame=1, src_label=1)
            # Cell 4 at frame 2 already has a p_same=0.99 link from (1, 4) -> must reject stealing it!
            status_steal = g.apply_decision(ev, dict(action='DIVIDE', target_nodes=[(2, 2), (2, 4)]))
            self.assertEqual(status_steal, 'rejected_protected_competitor')

            # Valid division 1 -> (2, 3) succeeds
            status_ok = g.apply_decision(ev, dict(action='DIVIDE', target_nodes=[(2, 2), (2, 3)]))
            self.assertEqual(status_ok, 'applied_divide')

            # If daughter (2, 3) is later re-assigned to an unprotected source, mother 1's remaining link (1 -> 2)
            # must downgrade cleanly to a continuation rather than leaving a 1-child malformed division!
            g.apply_decision(dict(frame=1, src_label=7), dict(action='LINK', target_nodes=[(2, 3)]))
            out_df, lineage = g.export()
            _, malformed = predicted_divisions(
                zip(out_df.frame_index, out_df.instance_id, out_df.track_id), lineage
            )
            self.assertEqual(malformed, [])
            self.assertEqual(lineage, {})

    def test_end_to_end_run_recovers_division_and_g3_gap_and_exports_valid_ctc(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir, run_parent = _write_synthetic_ctc_and_run(root)
            _add_gt_track_table(data_dir)

            # Baseline ProGCT run had 0 predicted divisions
            base_well = load_well(run_parent, data_dir, 's01')
            self.assertEqual(base_well['division']['true_positives'], 0)

            out_dir = root / 'agentic_out'
            rc = agentic_main([
                '--data-root', str(data_dir),
                '--progct-run', str(run_parent),
                '--output-root', str(out_dir),
                '--backend', 'heuristic',
                '--max-steps', '3',
                '--save-panels',
            ])
            self.assertEqual(rc, 0)

            # Refuses to overwrite existing output directory
            with self.assertRaises(FileExistsError):
                agentic_main([
                    '--data-root', str(data_dir),
                    '--progct-run', str(run_parent),
                    '--output-root', str(out_dir),
                    '--backend', 'heuristic',
                ])

            # Score merged output with the project's canonical evaluate_answers loader
            merged_well = load_well(out_dir, data_dir, 's01')
            self.assertEqual(merged_well['division']['malformed'], 0)
            self.assertEqual(merged_well['division']['true_positives'], 1)
            self.assertEqual(merged_well['division']['false_positives'], 0)

            # Verify g=3 gap (track 5 at frames 0..1 bridged to orphan label 6 at frame 4 via resegment_roi z-score!)
            merged_df = pd.read_csv(out_dir / 's01' / 'instance_tracks.csv')
            tid_f1_l5 = int(merged_df[(merged_df.frame_index == 1) & (merged_df.instance_id == 5)]['track_id'].iloc[0])
            tid_f4_l6 = int(merged_df[(merged_df.frame_index == 4) & (merged_df.instance_id == 6)]['track_id'].iloc[0])
            self.assertEqual(tid_f1_l5, tid_f4_l6)

            # Verify CTC RES export succeeds cleanly with gapped track + division lineage
            lineage = json.loads((out_dir / 's01' / 'lineage.json').read_text(encoding='utf-8'))
            res_info = export_res(
                zip(merged_df.frame_index, merged_df.instance_id, merged_df.track_id),
                lineage,
                [(t, m) for t, _, m in sequence(data_dir, 's01')],
                root / 'ctc_res',
            )
            self.assertGreaterEqual(res_info['segments'], res_info['tracks'] + 1)

            # Verify tool traces and panels were saved
            traces = [json.loads(line) for line in (out_dir / 's01' / 'tool_trace.jsonl').read_text().splitlines()]
            self.assertGreaterEqual(len(traces), 2)
            self.assertTrue(any((out_dir / 's01' / 'panels').glob('*.png')))

    def test_end_to_end_with_mock_multistep_vlm_backend(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir, run_parent = _write_synthetic_ctc_and_run(root)
            _add_gt_track_table(data_dir)

            def mock_vlm(messages, event, step_idx, max_steps):
                if event['kind'] == 'division_candidate':
                    if step_idx == 0:
                        return '<think>Querying C2 context first.</think> {"tool": "query_graph_context", "target_tag": "C2"}'
                    return '{"decision": "DIVIDE", "targets": ["C1", "C2"], "reason": "verified two daughters"}'
                return '{"decision": "KEEP_PROGCT", "targets": [], "reason": "confident"}'

            out_dir = root / 'vlm_mock_out'
            rc = agentic_main([
                '--data-root', str(data_dir),
                '--progct-run', str(run_parent),
                '--output-root', str(out_dir),
                '--max-steps', '3',
            ], backend_override=mock_vlm)
            self.assertEqual(rc, 0)
            merged_well = load_well(out_dir, data_dir, 's01')
            self.assertEqual(merged_well['division']['true_positives'], 1)

    def test_dataset_flag_and_exclude_held_out_via_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir, run_parent = _write_synthetic_ctc_and_run(root)
            _add_gt_track_table(data_dir)
            cfg_path = root / 'config.json'
            cfg_path.write_text(json.dumps({
                'dataset': 'synth_ds',
                'data_dir': str(root),
                'output_root': str(root / 'outputs'),
                'datasets': {
                    'synth_ds': {
                        'root': str(data_dir),
                        'test_wells': ['s01'],
                    }
                },
            }), encoding='utf-8')

            # Without --exclude-held-out, --dataset resolves synth_ds and runs s01
            out_dir = root / 'ds_out'
            rc = agentic_main([
                '--config', str(cfg_path),
                '--dataset', 'synth_ds',
                '--progct-run', str(run_parent),
                '--output-root', str(out_dir),
                '--backend', 'heuristic',
            ])
            self.assertEqual(rc, 0)
            self.assertTrue((out_dir / 's01' / 'instance_tracks.csv').is_file())

            # With --exclude-held-out, s01 is filtered out and raises ValueError (no non-held-out wells left)
            with self.assertRaises(ValueError):
                agentic_main([
                    '--config', str(cfg_path),
                    '--dataset', 'synth_ds',
                    '--progct-run', str(run_parent),
                    '--output-root', str(root / 'ds_excluded'),
                    '--backend', 'heuristic',
                    '--exclude-held-out',
                ])


if __name__ == '__main__':
    unittest.main()
