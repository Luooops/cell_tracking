"""Unit tests for models/agentic_tracking/{reward,rl_train}.py on synthetic temporary CTC training data."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
import torch.nn as nn

from models.agentic_tracking.reward import VerifiableWellGT, build_well_training_events, event_needs_override, score_episode
from models.agentic_tracking.rl_train import (
    TrainableVLMPolicy,
    collect_leak_free_training_pool,
    compute_grpo_advantages,
    extend_inputs_for_scoring,
    main as rl_main,
    sample_balanced_curriculum,
    schulman_kl_from_logps,
    sequence_token_logprobs,
)
from models.agentic_tracking.router import route_well
from tests.gnn_tracking.test_gnn_agentic_merge_run import _add_gt_track_table
from tests.gnn_tracking.test_gnn_agentic_router_tools import _write_synthetic_ctc_and_run


class _TinyTrainablePolicy:
    """Lightweight PyTorch causal-token policy exercising the exact GRPO logprob + Schulman KL + backward loop."""
    ACTIONS = (
        '{"decision": "DIVIDE", "targets": ["C1", "C2"], "reason": "split"}',
        '{"decision": "LINK", "targets": ["O1"], "reason": "bridge"}',
        '{"decision": "KEEP_PROGCT", "targets": [], "reason": "keep"}',
        '{"tool": "resegment_roi", "frame_offset": 1}',
    )

    def __init__(self, seed=0):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        # Vocab size 8: prompt tokens 0..3, action tokens 4..7
        self.model = nn.Linear(8, 8, bias=True)
        self.ref_weight = self.model.weight.detach().clone()
        self.ref_bias = self.model.bias.detach().clone()
        self._turns = None

    def start_rollout_recording(self):
        self._turns = []

    def pop_recorded_turns(self):
        out = self._turns or []
        self._turns = None
        return out

    def _ctx_token(self, event):
        return {'division_candidate': 1, 'track_termination': 2, 'link_candidate': 3}.get(event['kind'], 0)

    def _logits(self, input_ids, use_ref=False):
        x = torch.nn.functional.one_hot(input_ids, num_classes=8).float()
        if use_ref:
            return torch.nn.functional.linear(x, self.ref_weight, self.ref_bias)
        return self.model(x)

    def __call__(self, messages, event, step_idx, max_steps):
        ctx = self._ctx_token(event)
        prompt_ids = torch.tensor([[0, ctx]], dtype=torch.long)
        with torch.no_grad():
            logits = self._logits(prompt_ids)[0, -1, 4:8]
            probs = torch.softmax(logits, dim=-1).numpy()
        choice = int(self.rng.choice(4, p=probs))
        gen_ids = torch.tensor([[4 + choice]], dtype=torch.long)
        if self._turns is not None:
            self._turns.append(({'input_ids': prompt_ids, 'attention_mask': torch.ones_like(prompt_ids)}, gen_ids))
        # On step 1 after calling tool 3, emit a terminal decision so multi-turn rollouts are also tested
        if choice == 3 and step_idx > 0:
            choice = 2
        return self.ACTIONS[choice]

    def accumulate_trajectory_gradients(self, turns, advantage, group_size, grad_accum, kl_beta=0.02):
        total_tokens = sum(int(g.shape[1]) for _, g in turns)
        scale = 1.0 / float(max(1, group_size) * max(1, grad_accum) * max(1, total_tokens))
        loss_sum, kl_sum = 0.0, 0.0
        for cpu_in, gen_ids in turns:
            prompt_len = int(cpu_in['input_ids'].shape[1])
            full_ids = torch.cat([cpu_in['input_ids'], gen_ids], dim=1)
            with torch.no_grad():
                ref_lp = sequence_token_logprobs(self._logits(full_ids, use_ref=True), full_ids, prompt_len)
            cur_lp = sequence_token_logprobs(self._logits(full_ids, use_ref=False), full_ids, prompt_len)
            kl_tok = schulman_kl_from_logps(cur_lp, ref_lp)
            loss = scale * (-float(advantage) * cur_lp + float(kl_beta) * kl_tok).sum()
            loss.backward()
            loss_sum += float(loss.detach())
            kl_sum += float(kl_tok.detach().mean())
        return loss_sum, kl_sum / max(1, len(turns))

    def save_lora(self, save_dir):
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), save_dir / 'adapter_model.pt')
        (save_dir / 'adapter_config.json').write_text(json.dumps({'mock_lora': True}), encoding='utf-8')


class TestAgenticRLVR(unittest.TestCase):
    def test_verifiable_reward_matches_aogm_division_gap_and_tool_penalties(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir, run_parent = _write_synthetic_ctc_and_run(root)
            _add_gt_track_table(data_dir)

            well_gt = VerifiableWellGT(data_dir, 's01', run_parent / 's01')
            routed = route_well(run_parent / 's01', data_root=data_dir, well='s01')
            div_ev = [e for e in routed['events'] if e['kind'] == 'division_candidate'][0]
            term_ev = [e for e in routed['events'] if e['kind'] == 'track_termination'][0]
            link_ev = [e for e in routed['events'] if e['kind'] == 'link_candidate'][0]

            # 1) Verified division (extend_temporal_view -> DIVIDE): +3.50 + 0.20 = +3.70 > blind 1-step DIVIDE (+3.10)
            r_div = score_episode(
                well_gt, div_ev,
                resolved=dict(action='DIVIDE', target_nodes=[(2, 2), (2, 3)], reason='ok'),
                trace=dict(steps=[dict(tool='extend_temporal_view'), dict(decision='DIVIDE')]),
            )
            self.assertEqual(r_div['track_gain'], 3.5)
            self.assertTrue(r_div['verified'])
            self.assertAlmostEqual(r_div['total'], 3.70)

            r_div_blind = score_episode(
                well_gt, div_ev,
                resolved=dict(action='DIVIDE', target_nodes=[(2, 2), (2, 3)], reason='blind'),
                trace=dict(steps=[dict(decision='DIVIDE')]),
            )
            self.assertFalse(r_div_blind['verified'])
            self.assertAlmostEqual(r_div_blind['total'], 3.10)
            self.assertGreater(r_div['total'], r_div_blind['total'])

            # 2) KEEP_PROGCT in 1 step = 0.0; mismatched resegment_roi on g=1 link = -0.35; timeout = -1.05
            r_keep = score_episode(
                well_gt, link_ev,
                resolved=dict(action='KEEP_PROGCT', target_nodes=[], reason='ok'),
                trace=dict(steps=[dict(decision='KEEP_PROGCT')]),
            )
            self.assertEqual(r_keep['total'], 0.0)

            r_mismatch = score_episode(
                well_gt, link_ev,
                resolved=dict(action='KEEP_PROGCT', target_nodes=[], reason='ok'),
                trace=dict(steps=[dict(tool='resegment_roi'), dict(decision='KEEP_PROGCT')]),
            )
            self.assertAlmostEqual(r_mismatch['total'], -0.40)
            self.assertEqual(r_mismatch['mismatched_tools'], 1)

            r_timeout = score_episode(
                well_gt, link_ev,
                resolved=dict(action='KEEP_PROGCT', target_nodes=[], reason='fallback_no_valid_decision'),
                trace=dict(steps=[dict(tool='query_graph_context'), dict(error='tool_called_on_final_step')]),
            )
            self.assertTrue(r_timeout['timed_out'])
            self.assertAlmostEqual(r_timeout['total'], -1.05)

            # 3) Hallucinating a false division on non-dividing cell 3 at frame 2 gets <= -3.5 track_gain
            r_false_div = score_episode(
                well_gt, link_ev,
                resolved=dict(action='DIVIDE', target_nodes=[(3, 3), (3, 4)], reason='bad'),
                trace=dict(steps=[dict(decision='DIVIDE')]),
            )
            self.assertLessEqual(r_false_div['track_gain'], -5.0)

            # 4) Verified g=3 gap bridge (resegment_roi -> LINK): +1.50 + 0.20 = +1.70 > blind 1-step bridge (+1.10)
            r_bridge = score_episode(
                well_gt, term_ev,
                resolved=dict(action='LINK', target_nodes=[(4, 6)], reason='gap'),
                trace=dict(steps=[dict(tool='resegment_roi'), dict(decision='LINK')]),
            )
            self.assertEqual(r_bridge['track_gain'], 1.5)
            self.assertTrue(r_bridge['verified'])
            self.assertAlmostEqual(r_bridge['total'], 1.70)

            r_bridge_blind = score_episode(
                well_gt, term_ev,
                resolved=dict(action='LINK', target_nodes=[(4, 6)], reason='blind_gap'),
                trace=dict(steps=[dict(decision='LINK')]),
            )
            self.assertAlmostEqual(r_bridge_blind['total'], 1.10)

    def test_leakage_guards_reject_held_out_wells_and_hela(self):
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
                    'synth_ds': {'root': str(data_dir), 'test_wells': ['s01']},
                    'Fluo-N2DL-HeLa': {'root': str(data_dir)},
                },
            }), encoding='utf-8')

            with self.assertRaises(ValueError):
                collect_leak_free_training_pool([f'Fluo-N2DL-HeLa:{run_parent}'], config_path=cfg_path)

            with self.assertRaises(ValueError):
                collect_leak_free_training_pool([f'synth_ds:{run_parent}:s01'], config_path=cfg_path)

    def test_grpo_train_loop_updates_policy_and_writes_adapter(self):
        adv, flat = compute_grpo_advantages([1.0, 1.0, 1.0, 1.0])
        self.assertTrue(flat)
        self.assertTrue(np.allclose(adv, 0.0))

        # Advantage scale floor prevents tiny 0.05 tool fees from exploding into +-1.0 advantages
        adv_small, flat_small = compute_grpo_advantages([0.0, -0.05, 0.0, -0.05])
        self.assertFalse(flat_small)
        self.assertLess(float(np.abs(adv_small).max()), 0.10)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir, run_parent = _write_synthetic_ctc_and_run(root)
            _add_gt_track_table(data_dir)
            cfg_path = root / 'config.json'
            cfg_path.write_text(json.dumps({
                'dataset': 'train_ds',
                'data_dir': str(root),
                'output_root': str(root / 'outputs'),
                'datasets': {'train_ds': {'root': str(data_dir), 'test_wells': []}},
            }), encoding='utf-8')

            _, evs = build_well_training_events(data_dir, 's01', run_parent / 's01', augment_divisions=True)
            self.assertGreaterEqual(len(evs), 3)

            policy = _TinyTrainablePolicy(seed=42)
            w_before = policy.model.weight.detach().clone()
            out_dir = root / 'grpo_out'
            rc = rl_main([
                'train',
                '--config', str(cfg_path),
                '--train-source', f'train_ds:{run_parent}:s01',
                '--output-root', str(out_dir),
                '--episodes', '8',
                '--group-size', '4',
                '--grad-accum', '2',
                '--lr', '5e-2',
            ], policy_override=policy)
            self.assertEqual(rc, 0)
            self.assertFalse(torch.allclose(w_before, policy.model.weight.detach()))
            self.assertTrue((out_dir / 'lora_adapter' / 'adapter_config.json').is_file())
            self.assertTrue((out_dir / 'train_summary.json').is_file())
            lines = (out_dir / 'train_log.jsonl').read_text(encoding='utf-8').strip().splitlines()
            self.assertEqual(len(lines), 8)

    def test_extend_inputs_for_scoring_pads_mm_token_type_ids_and_runs_accumulate(self):
        prompt_len, gen_len = 1106, 26
        cpu_in = {
            'input_ids': torch.ones((1, prompt_len), dtype=torch.long),
            'attention_mask': torch.ones((1, prompt_len), dtype=torch.long),
            'mm_token_type_ids': torch.cat([torch.zeros((1, 100), dtype=torch.long),
                                            torch.ones((1, 256), dtype=torch.long),
                                            torch.zeros((1, 750), dtype=torch.long)], dim=1),
            'position_ids': torch.arange(prompt_len).unsqueeze(0),
            'pixel_values': torch.randn(256, 16),
            'image_grid_thw': torch.tensor([[1, 16, 16]], dtype=torch.long),
        }
        gen_ids = torch.full((1, gen_len), 2, dtype=torch.long)
        fwd = extend_inputs_for_scoring(cpu_in, gen_ids, torch.device('cpu'))

        self.assertEqual(fwd['input_ids'].shape, (1, prompt_len + gen_len))
        self.assertEqual(fwd['attention_mask'].shape, (1, prompt_len + gen_len))
        self.assertEqual(fwd['mm_token_type_ids'].shape, (1, prompt_len + gen_len))
        self.assertNotIn('position_ids', fwd)
        self.assertEqual(fwd['pixel_values'].shape, (256, 16))
        self.assertEqual(fwd['image_grid_thw'].shape, (1, 3))
        # Exact indexing check executed inside Qwen2.5-VL get_rope_index:
        indexed = fwd['mm_token_type_ids'][0][fwd['attention_mask'][0].bool()]
        self.assertEqual(indexed.shape[0], prompt_len + gen_len)
        self.assertTrue(torch.all(fwd['mm_token_type_ids'][0, prompt_len:] == 0))

        # Also exercise TrainableVLMPolicy.accumulate_trajectory_gradients directly with a Qwen-like mock model
        from contextlib import contextmanager
        from types import SimpleNamespace

        class _MockQwenPeft(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(use_cache=False)
                self.emb = nn.Embedding(8, 16)
                self.head = nn.Linear(16, 8)
                self._adapter_off = False

            @contextmanager
            def disable_adapter(self):
                self._adapter_off = True
                try:
                    yield
                finally:
                    self._adapter_off = False

            def forward(self, input_ids, attention_mask, mm_token_type_ids, pixel_values=None, image_grid_thw=None):
                # Reproduces Qwen2_5_VLModel.get_rope_index shape check
                _ = mm_token_type_ids[0][attention_mask[0].bool()]
                h = self.emb(input_ids % 8)
                logits = self.head(h) * (0.5 if self._adapter_off else 1.0)
                return SimpleNamespace(logits=logits)

        pol = TrainableVLMPolicy.__new__(TrainableVLMPolicy)
        pol.torch = torch
        pol.model = _MockQwenPeft()
        loss_val, kl_val = pol.accumulate_trajectory_gradients(
            turns=[(cpu_in, gen_ids)], advantage=1.25, group_size=4, grad_accum=1, kl_beta=0.02
        )
        self.assertTrue(np.isfinite(loss_val))
        self.assertGreaterEqual(kl_val, 0.0)
        self.assertIsNotNone(pol.model.head.weight.grad)

    def test_already_accepted_divisions_skip_router_and_produce_augdiv_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir, run_parent = _write_synthetic_ctc_and_run(root)
            _add_gt_track_table(data_dir)

            # Turn frame-1 mother 1 -> (2, 3) into an already-accepted confident ProGCT division (p_div = 0.96, 0.94)
            edges_path = run_parent / 's01' / 'edges.npz'
            d = dict(np.load(edges_path))
            for idx in range(len(d['round'])):
                if int(d['src_frame'][idx]) == 1 and int(d['src_label'][idx]) == 1 and int(d['dst_label'][idx]) in (2, 3):
                    d['p_div'][idx] = 0.95
                    d['p'][idx] = 0.02
                    d['mi'][idx] = 0.005
                    d['chosen'][idx] = True
            np.savez_compressed(edges_path, **d)

            # 1) Router must NOT wastefully route an already-divided confident mother as division_candidate or link_candidate
            routed = route_well(run_parent / 's01', data_root=data_dir, well='s01')
            r1_srcs = [(e['kind'], e['frame'], e['src_label']) for e in routed['events'] if e.get('round') == 1]
            self.assertNotIn(('division_candidate', 1, 1), r1_srcs)
            self.assertNotIn(('link_candidate', 1, 1), r1_srcs)

            # 2) Training event builder MUST turn it into an `augdiv_` positive-override training episode!
            well_gt, train_evs = build_well_training_events(data_dir, 's01', run_parent / 's01', augment_divisions=True)
            augdivs = [e for e in train_evs if e['event_id'].startswith('augdiv_')]
            self.assertEqual(len(augdivs), 1)
            self.assertTrue(event_needs_override(well_gt, augdivs[0]))

            # 3) Stratified curriculum balances positive-override and negative-keep items ~1:1
            fake_pool = {
                'division_candidate': (
                    [dict(needs_override=True, id=f'p{i}') for i in range(10)]
                    + [dict(needs_override=False, id=f'n{i}') for i in range(50)]
                )
            }
            sched = sample_balanced_curriculum(fake_pool, n_episodes=20, seed=0)
            pos_n = sum(1 for it in sched if it['needs_override'])
            self.assertGreaterEqual(pos_n, 9)
            self.assertLessEqual(pos_n, 13)


if __name__ == '__main__':
    unittest.main()
