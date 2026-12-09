"""
merge.py
========
Conflict-free integration of local System-2 agent decisions back into global ProGCT tracking outputs.

Represents a video's tracking state as a forward-in-time DAG over observed detections V = {(frame, label)} with strict
degree invariants:
    - every node has in-degree <= 1 (either 1 continuation predecessor, 1 division mother, or 0)
    - every node has out-degree in {0, 1, 2}: 1 = continuation, 2 = division (terminates mother track, spawns two
      distinct daughter tracks), 0 = track end
    - every edge (u -> v) satisfies frame(u) < frame(v)

Because every continuation chain has strictly increasing frame numbers and every division node has exactly two distinct
daughters starting at frames > frame(mother), exporting this DAG to (instance_tracks.csv, lineage.json) guarantees:
    1. No two detections in the same frame ever share a track_id.
    2. No malformed 1-child or >=3-child divisions ever appear in lineage.json.
    3. High-confidence ProGCT competitor links (score >= protect_thresh) cannot be stolen by local edits.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd

from models.gnn_tracking.edge_record import load_edges


class TrackingGraph:
    """In-memory detection-level tracking DAG initialized from ProGCT's instance_tracks.csv + lineage.json."""
    def __init__(self, tracks_df, lineage_dict=None, edges=None, protect_thresh=0.85):
        self.base_df = tracks_df.copy()
        self.protect_thresh = float(protect_thresh)
        lineage_dict = {int(k): int(v) for k, v in (lineage_dict or {}).items()}

        self.nodes = set()
        by_tid = defaultdict(list)
        for row in self.base_df.sort_values(['frame_index', 'instance_id']).to_dict('records'):
            u = (int(row['frame_index']), int(row['instance_id']))
            if u in self.nodes:
                raise ValueError(f'Duplicate detection {u} in instance_tracks.csv')
            self.nodes.add(u)
            by_tid[int(row['track_id'])].append(u)

        # pred[v] = (u, kind) where kind in {'continuation', 'division'}
        # succ_cont[u] = v or None; succ_div[u] = (d1, d2) or None
        self.pred = {}
        self.succ_cont = {}
        self.succ_div = {}

        for tid, seq in by_tid.items():
            frames = [u[0] for u in seq]
            if len(frames) != len(set(frames)):
                raise ValueError(f'Input track_id {tid} occurs multiple times in the same frame')
            for a, b in zip(seq[:-1], seq[1:]):
                self.succ_cont[a] = b
                self.pred[b] = (a, 'continuation')

        kids_by_mother = defaultdict(list)
        for d_tid, m_tid in sorted(lineage_dict.items()):
            if d_tid in by_tid and m_tid in by_tid:
                kids_by_mother[m_tid].append(d_tid)
        for m_tid, d_tids in kids_by_mother.items():
            if len(d_tids) != 2:
                continue
            u = by_tid[m_tid][-1]
            d1, d2 = by_tid[d_tids[0]][0], by_tid[d_tids[1]][0]
            if d1 != d2 and d1[0] > u[0] and d2[0] > u[0] and u not in self.succ_cont:
                if d1 not in self.pred and d2 not in self.pred:
                    self.succ_div[u] = (d1, d2)
                    self.pred[d1] = (u, 'division')
                    self.pred[d2] = (u, 'division')

        self.edge_conf = {}
        if edges is not None:
            n = len(edges['round'])
            p_same = edges['p']
            p_div = edges['p_div'] if 'p_div' in edges else np.zeros(n, np.float32)
            for i in range(n):
                t, g = int(edges['src_frame'][i]), int(edges['g'][i])
                key = ((t, int(edges['src_label'][i])), (t + g, int(edges['dst_label'][i])))
                score = max(float(p_same[i]), float(p_div[i]))
                if score > self.edge_conf.get(key, -1.0):
                    self.edge_conf[key] = score

    def _is_protected_incoming(self, target_node, allow_src):
        cur = self.pred.get(target_node)
        if cur is None:
            return False
        prev_u, _ = cur
        if prev_u == allow_src:
            return False
        return self.edge_conf.get((prev_u, target_node), 0.0) >= self.protect_thresh

    def _clear_outgoing(self, u):
        if u in self.succ_cont:
            v = self.succ_cont.pop(u)
            if self.pred.get(v) == (u, 'continuation'):
                self.pred.pop(v, None)
        if u in self.succ_div:
            d1, d2 = self.succ_div.pop(u)
            for d in (d1, d2):
                if self.pred.get(d) == (u, 'division'):
                    self.pred.pop(d, None)

    def _clear_incoming(self, v):
        cur = self.pred.pop(v, None)
        if cur is None:
            return
        u, kind = cur
        if kind == 'continuation':
            if self.succ_cont.get(u) == v:
                self.succ_cont.pop(u, None)
        elif kind == 'division':
            pair = self.succ_div.pop(u, None)
            if pair is not None:
                siblings = [d for d in pair if d != v]
                if len(siblings) == 1:
                    # Downgrade the remaining single daughter link to a valid continuation so no 1-child division exists
                    sib = siblings[0]
                    self.succ_cont[u] = sib
                    self.pred[sib] = (u, 'continuation')

    def apply_decision(self, event, decision):
        """Apply one resolved agent decision dict(action, target_nodes) to the DAG.
        target_nodes: list of (frame, label) tuples. -> status string."""
        action = str(decision.get('action', 'KEEP_PROGCT')).upper()
        if action == 'KEEP_PROGCT':
            return 'kept'

        u = (int(event['frame']), int(event['src_label']))
        if u not in self.nodes:
            return 'rejected_missing_source'

        targets = [tuple(map(int, x)) for x in decision.get('target_nodes', ())]

        if action == 'DIVIDE':
            if len(targets) != 2 or targets[0] == targets[1]:
                return 'rejected_invalid_divide_targets'
            d1, d2 = targets
            if d1 not in self.nodes or d2 not in self.nodes or d1[0] <= u[0] or d2[0] <= u[0]:
                return 'rejected_invalid_divide_targets'
            if self._is_protected_incoming(d1, u) or self._is_protected_incoming(d2, u):
                return 'rejected_protected_competitor'
            if self.succ_div.get(u) in ((d1, d2), (d2, d1)):
                return 'noop_already_divided'
            self._clear_outgoing(u)
            self._clear_incoming(d1)
            self._clear_incoming(d2)
            self.succ_div[u] = (d1, d2)
            self.pred[d1] = (u, 'division')
            self.pred[d2] = (u, 'division')
            return 'applied_divide'

        if action in ('LINK', 'CONTINUE', 'BRIDGE'):
            if len(targets) != 1:
                return 'rejected_invalid_link_target'
            v = targets[0]
            if v not in self.nodes or v[0] <= u[0]:
                return 'rejected_invalid_link_target'
            if self._is_protected_incoming(v, u):
                return 'rejected_protected_competitor'
            if self.succ_cont.get(u) == v:
                return 'noop_already_linked'
            self._clear_outgoing(u)
            self._clear_incoming(v)
            self.succ_cont[u] = v
            self.pred[v] = (u, 'continuation')
            return 'applied_link'

        if action == 'UNLINK':
            cur_v = self.succ_cont.get(u)
            if cur_v is not None and self.edge_conf.get((u, cur_v), 0.0) >= self.protect_thresh:
                return 'rejected_protected_link'
            if u not in self.succ_cont and u not in self.succ_div:
                return 'noop_already_unlinked'
            self._clear_outgoing(u)
            return 'applied_unlink'

        return 'rejected_unknown_action'

    def export(self):
        """Compile the DAG into (updated_tracks_df, lineage_dict) satisfying all CTC invariants."""
        # Track heads are nodes with no continuation predecessor (either no predecessor, or a division daughter)
        heads = sorted(u for u in self.nodes if self.pred.get(u, (None, None))[1] != 'continuation')
        node_to_tid = {}
        for next_tid, head in enumerate(heads, start=1):
            cur = head
            seen_frames = set()
            while cur is not None:
                if cur[0] in seen_frames:
                    raise AssertionError(f'Internal error: duplicate frame {cur[0]} in track {next_tid}')
                seen_frames.add(cur[0])
                node_to_tid[cur] = next_tid
                cur = self.succ_cont.get(cur)

        if len(node_to_tid) != len(self.nodes):
            raise AssertionError('Internal error: cycle or unreachable node in continuation chains')

        lineage = {}
        for m_node, (d1, d2) in sorted(self.succ_div.items()):
            m_tid = node_to_tid[m_node]
            t1, t2 = node_to_tid[d1], node_to_tid[d2]
            if t1 == t2 or t1 == m_tid or t2 == m_tid:
                raise AssertionError('Internal error: invalid division track IDs')
            lineage[str(t1)] = int(m_tid)
            lineage[str(t2)] = int(m_tid)

        out_df = self.base_df.copy()
        out_df['track_id'] = [node_to_tid[(int(f), int(l))]
                              for f, l in zip(out_df['frame_index'], out_df['instance_id'])]
        return out_df, lineage

    def updated_edges(self, edges):
        """Return a shallow copy of edges.npz dict with `chosen` updated to match the merged DAG."""
        chosen_pairs = set()
        for u, v in self.succ_cont.items():
            chosen_pairs.add((u[0], u[1], v[0], v[1]))
        for u, (d1, d2) in self.succ_div.items():
            chosen_pairs.add((u[0], u[1], d1[0], d1[1]))
            chosen_pairs.add((u[0], u[1], d2[0], d2[1]))

        out = {k: np.array(v, copy=True) for k, v in edges.items()}
        n = len(out['round'])
        new_chosen = np.zeros(n, dtype=bool)
        for i in range(n):
            t, g = int(out['src_frame'][i]), int(out['g'][i])
            key = (t, int(out['src_label'][i]), t + g, int(out['dst_label'][i]))
            if key in chosen_pairs:
                new_chosen[i] = True
        out['chosen'] = new_chosen
        return out


def merge_well_decisions(well_run_dir, events_with_decisions, out_well_dir, protect_thresh=0.85):
    """Apply ordered (event, decision) pairs to a ProGCT well folder and write the merged well outputs."""
    well_run_dir = Path(well_run_dir)
    out_well_dir = Path(out_well_dir)
    if (out_well_dir / 'instance_tracks.csv').exists():
        raise FileExistsError(f'Refusing to overwrite existing tracking output: {out_well_dir}')
    out_well_dir.mkdir(parents=True, exist_ok=True)

    tracks_df = pd.read_csv(well_run_dir / 'instance_tracks.csv')
    lineage_path = well_run_dir / 'lineage.json'
    lineage_in = json.loads(lineage_path.read_text(encoding='utf-8')) if lineage_path.is_file() else {}
    edges = load_edges(well_run_dir / 'edges.npz')

    graph = TrackingGraph(tracks_df, lineage_dict=lineage_in, edges=edges, protect_thresh=protect_thresh)
    statuses = Counter()
    applied_log = []
    for event, decision in sorted(events_with_decisions, key=lambda pair: -float(pair[0].get('priority', 0.0))):
        status = graph.apply_decision(event, decision)
        statuses[status] += 1
        applied_log.append(dict(
            event_id=event['event_id'],
            kind=event['kind'],
            action=decision.get('action', 'KEEP_PROGCT'),
            target_nodes=[list(x) for x in decision.get('target_nodes', ())],
            status=status,
        ))

    out_df, out_lineage = graph.export()
    out_df.to_csv(out_well_dir / 'instance_tracks.csv', index=False)
    (out_well_dir / 'lineage.json').write_text(json.dumps(out_lineage, indent=2), encoding='utf-8')
    np.savez_compressed(out_well_dir / 'edges.npz', **graph.updated_edges(edges))
    (out_well_dir / 'merge_report.json').write_text(
        json.dumps(dict(counts=dict(statuses), decisions=applied_log), indent=2),
        encoding='utf-8',
    )
    return dict(counts=dict(statuses), n_tracks=int(out_df['track_id'].nunique()), n_divisions=len(out_lineage) // 2)
