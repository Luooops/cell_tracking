"""
reward.py
=========
Verifiable tracking rewards and leak-free training-event construction for System-2 Agentic RL (GRPO).

Ground truth (`man_track.txt` via `utils.lineage.Lineage`) is read ONLY inside this module during training or offline
reward auditing -- never inside `router.py`, `tools.py`, `agent.py`, `merge.py` or `run.py`.

Reward structure R(tau) = track_gain + tool_reward:
    track_gain    exact local AOGM / BC utility difference U(agent_decision) - U(progct_baseline) on observed direct
                  GT links (`lineage.links`), so KEEP_PROGCT always gives track_gain = 0.0:
                      +1.5  per recovered direct continuation / g>=2 gap link (AOGM_EA weight)
                      +4.0  for a complete 2-daughter true division (2 x 1.5 links + 1.0 BC event bonus; +3.5 over
                            ProGCT's 1-branch continuation, and -3.5 if cancelling an already-correct division)
                      -1.5  for an unrelated or frame-skipping link (-2.5 if it collides with another cell's true link)
                      -3.5  for a false division on a non-dividing cell
    tool_reward   -tool_cost per tool call (default 0.05), -0.25 extra when calling `resegment_roi` on an adjacent
                  g=1 event without a missed frame, and -1.0 format/timeout penalty when failing to emit a valid JSON
                  decision within max_steps (`fallback_no_valid_decision`).
"""
from collections import defaultdict
import copy
from pathlib import Path

import numpy as np
import pandas as pd

from models.agentic_tracking.router import RouterConfig, _det_summary, _load_detections_and_shape, route_well
from models.gnn_tracking.edge_record import load_edges
from utils.gt_refine import relabel_lookup, translate
from utils.lineage import CONTINUATION, MOTHER_DAUGHTER, UNKNOWN, Lineage, read_track_table


class VerifiableWellGT:
    """Direct GT link index for one training video, handling refined-dataset relabel chains automatically."""
    def __init__(self, data_root, well, well_run_dir):
        self.data_root = Path(data_root)
        self.well = well
        self.well_run_dir = Path(well_run_dir)
        tracks = pd.read_csv(self.well_run_dir / 'instance_tracks.csv')
        self.entries = relabel_lookup(self.data_root, self.well_run_dir).get(well)
        obs = []
        for f, lbl in zip(tracks['frame_index'], tracks['instance_id']):
            tl = translate(self.entries, int(f), int(lbl)) if self.entries else int(lbl)
            obs.append((int(f), int(tl)))

        table = read_track_table(self.data_root / f'{well}_GT' / 'TRA' / 'man_track.txt')
        self.lineage = Lineage(table, obs)
        self.direct_from = defaultdict(list)
        self.direct_to = defaultdict(list)
        for lk in self.lineage.links:
            self.direct_from[lk.src].append(lk)
            self.direct_to[lk.dst].append(lk)

    def to_gt_node(self, node):
        f, lbl = int(node[0]), int(node[1])
        gl = translate(self.entries, f, lbl) if self.entries else lbl
        return (f, int(gl))

    def is_verifiable_source(self, node):
        gn = self.to_gt_node(node)
        lbl = gn[1]
        if not (self.lineage.known(lbl) and lbl in self.lineage.table):
            return False
        if any(lk.kind == UNKNOWN for lk in self.direct_from.get(gn, ())):
            return False
        return True

    def assignment_utility(self, src_node, mode, target_nodes, false_div_penalty=3.5):
        """Local CTC AOGM + BC utility of assigning `src_node` -> `target_nodes` under `mode`."""
        u = self.to_gt_node(src_node)
        out_links = self.direct_from.get(u, ())
        true_cont = {lk.dst for lk in out_links if lk.kind == CONTINUATION}
        true_div = {lk.dst for lk in out_links if lk.kind == MOTHER_DAUGHTER}

        if mode == 'unmatched' or not target_nodes:
            return 0.0

        gt_targets = [self.to_gt_node(t) for t in target_nodes]
        # Exclude unverifiable (>=50000) target detections from unfair penalties/rewards
        known_targets = [v for v in gt_targets if self.lineage.known(v[1]) and v[1] in self.lineage.table]
        if not known_targets:
            return 0.0

        if mode == 'continuation':
            v = gt_targets[0]
            if not (self.lineage.known(v[1]) and v[1] in self.lineage.table):
                return 0.0
            if v in true_cont:
                return 1.5
            if v in true_div:
                return 0.5
            incoming_true = [lk for lk in self.direct_to.get(v, ()) if lk.src != u and lk.kind != UNKNOWN]
            return -2.5 if incoming_true else -1.5

        if mode == 'division':
            if len(gt_targets) != 2 or gt_targets[0] == gt_targets[1]:
                return -2.0
            if len(true_div) == 2 and set(gt_targets) == true_div:
                return 4.0
            if len(true_div) == 2 and len(set(gt_targets) & true_div) == 1:
                return -1.0
            collision = sum(
                1 for v in known_targets
                if any(lk.src != u and lk.kind != UNKNOWN for lk in self.direct_to.get(v, ()))
            )
            return -float(false_div_penalty) - 0.5 * collision

        return 0.0


def _progct_baseline_assignment(event):
    if event['kind'] == 'track_termination':
        return 'unmatched', []
    dst_f = int(event['dst_frame'])
    targets = [(dst_f, int(l)) for l in event.get('progct_targets', ())]
    if len(targets) == 2:
        return 'division', targets
    if len(targets) == 1:
        return 'continuation', targets
    return 'unmatched', []


def _agent_assignment(event, resolved):
    base_mode, base_targets = _progct_baseline_assignment(event)
    action = str(resolved.get('action', 'KEEP_PROGCT')).upper()
    targets = [tuple(map(int, x)) for x in resolved.get('target_nodes', ())]

    if action == 'KEEP_PROGCT':
        return base_mode, base_targets, 0.0
    if action == 'DIVIDE':
        if len(targets) != 2 or targets[0] == targets[1]:
            return base_mode, base_targets, -0.5
        return 'division', targets, 0.0
    if action in ('LINK', 'CONTINUE', 'BRIDGE'):
        if len(targets) != 1:
            return base_mode, base_targets, -0.5
        return 'continuation', targets, 0.0
    if action == 'UNLINK':
        return 'unmatched', [], 0.0
    return base_mode, base_targets, -0.5


def event_needs_override(well_gt, event):
    """Return True iff some legal candidate action (`DIVIDE`, `LINK`, `UNLINK`) strictly improves local GT utility
    over ProGCT's current baseline assignment on `event`."""
    src_node = (int(event['frame']), int(event['src_label']))
    if not well_gt.is_verifiable_source(src_node):
        return False
    base_mode, base_targets = _progct_baseline_assignment(event)
    u_base = well_gt.assignment_utility(src_node, base_mode, base_targets)
    best_alt = u_base

    if event['kind'] == 'division_candidate':
        dst_f = int(event['dst_frame'])
        c_labels = [int(c['dst_label']) for c in event.get('candidates', ())[:4]]
        for i in range(len(c_labels)):
            for j in range(i + 1, len(c_labels)):
                pair = [(dst_f, c_labels[i]), (dst_f, c_labels[j])]
                if base_mode != 'division' or set(pair) != set(base_targets):
                    best_alt = max(best_alt, well_gt.assignment_utility(src_node, 'division', pair))
        for lbl in c_labels:
            single = [(dst_f, lbl)]
            if base_mode != 'continuation' or single != base_targets:
                best_alt = max(best_alt, well_gt.assignment_utility(src_node, 'continuation', single))
    elif event['kind'] == 'link_candidate':
        dst_f = int(event['dst_frame'])
        for c in event.get('candidates', ())[:4]:
            single = [(dst_f, int(c['dst_label']))]
            if base_mode != 'continuation' or single != base_targets:
                best_alt = max(best_alt, well_gt.assignment_utility(src_node, 'continuation', single))
        if base_mode != 'unmatched':
            best_alt = max(best_alt, well_gt.assignment_utility(src_node, 'unmatched', []))
    elif event['kind'] == 'track_termination':
        for orph in event.get('orphan_starts', ())[:4]:
            single = [(int(orph['frame']), int(orph['label']))]
            best_alt = max(best_alt, well_gt.assignment_utility(src_node, 'continuation', single))

    return bool(best_alt > u_base + 0.1)


def score_episode(well_gt, event, resolved, trace, tool_cost=0.05, mismatch_penalty=0.35, timeout_penalty=1.0,
                  verify_bonus=0.20, unverified_override_penalty=0.40,
                  missed_override_penalty=0.0, false_div_penalty=3.5):
    """Compute the verifiable scalar reward and diagnostic breakdown for one agent rollout.

    Verification-gated tool shaping:
      - `link_candidate` encourages fast 1-step KEEP_PROGCT (`-tool_cost` per tool call; `-mismatch_penalty` extra if
        `resegment_roi` is called on adjacent g=1 edges).
      - `division_candidate` rewards 2-step visual verification (`extend_temporal_view` -> valid terminal decision:
        `+verify_bonus`, first tool free) and penalizes blind 1-step overrides (`-unverified_override_penalty`).
      - `track_termination` rewards 2-step gap-signal verification (`resegment_roi` -> valid terminal decision:
        `+verify_bonus`, first tool free) and penalizes blind 1-step gap bridges (`-unverified_override_penalty`).
      - Optional GRPO v3 anti-collapse shaping: `missed_override_penalty > 0` penalizes `KEEP_PROGCT` when a strictly
        better local override exists (and withholds `verify_bonus` on missed overrides), while `false_div_penalty`
        controls the false-division penalty magnitude (default 3.5; v3 recommends 2.5).
    """
    src_node = (int(event['frame']), int(event['src_label']))
    if not well_gt.is_verifiable_source(src_node):
        return dict(verifiable=False, total=0.0, track_gain=0.0, tool_reward=0.0)

    base_mode, base_targets = _progct_baseline_assignment(event)
    ag_mode, ag_targets, invalid_pen = _agent_assignment(event, resolved)

    u_base = well_gt.assignment_utility(src_node, base_mode, base_targets, false_div_penalty=false_div_penalty)
    u_agent = well_gt.assignment_utility(src_node, ag_mode, ag_targets, false_div_penalty=false_div_penalty)
    track_gain = float(u_agent - u_base + invalid_pen)

    timed_out = resolved.get('reason') == 'fallback_no_valid_decision'
    overrode = (ag_mode != base_mode) or (set(ag_targets) != set(base_targets))
    missed_override = (not overrode) and float(missed_override_penalty) > 0.0 and event_needs_override(well_gt, event)
    if missed_override:
        track_gain -= float(missed_override_penalty)

    tool_reward = 0.0
    n_tools = 0
    mismatched_tools = 0
    tools_used = []
    for st in trace.get('steps', ()):
        if 'tool' in st:
            n_tools += 1
            tname = st['tool']
            tools_used.append(tname)
            if tname == 'resegment_roi' and event['kind'] != 'track_termination' and int(event.get('g', 1)) == 1:
                mismatched_tools += 1
                tool_reward -= float(tool_cost) + float(mismatch_penalty)
            elif event['kind'] == 'link_candidate':
                tool_reward -= float(tool_cost)
            elif n_tools > 1:
                tool_reward -= float(tool_cost)
            if isinstance(st.get('result'), dict) and 'error' in st['result']:
                tool_reward -= 0.15

    verified = False
    if event['kind'] == 'division_candidate':
        verified = 'extend_temporal_view' in tools_used
    elif event['kind'] == 'track_termination':
        verified = 'resegment_roi' in tools_used

    if not timed_out and invalid_pen == 0.0:
        if verified and mismatched_tools == 0 and not missed_override:
            tool_reward += float(verify_bonus)
        elif overrode and event['kind'] in ('division_candidate', 'track_termination') and not verified:
            tool_reward -= float(unverified_override_penalty)

    if timed_out:
        tool_reward -= float(timeout_penalty)

    total = round(track_gain + tool_reward, 4)
    return dict(
        verifiable=True,
        total=total,
        track_gain=round(track_gain, 4),
        tool_reward=round(tool_reward, 4),
        u_base=round(u_base, 4),
        u_agent=round(u_agent, 4),
        n_tools=n_tools,
        mismatched_tools=mismatched_tools,
        verified=bool(verified),
        timed_out=bool(timed_out),
        missed_override=bool(missed_override),
    )


def build_well_training_events(data_root, well, well_run_dir, router_cfg=RouterConfig(),
                               augment_divisions=True, seed=0):
    """Collect verifiable routed events for one training video, plus score-matched domain-hesitation division and
    crowded non-division boundary events so the VLM must rely on visual multi-frame evidence rather than p_div shortcuts."""
    well_gt = VerifiableWellGT(data_root, well, well_run_dir)
    routed = route_well(well_run_dir, data_root=data_root, well=well, config=router_cfg)
    events = [ev for ev in routed['events']
              if well_gt.is_verifiable_source((int(ev['frame']), int(ev['src_label'])))]

    if not augment_divisions:
        return well_gt, events

    rng = np.random.default_rng(seed)
    existing_r1 = {(int(ev['frame']), int(ev['src_label'])) for ev in events if int(ev.get('round', 1)) == 1}

    edges = load_edges(Path(well_run_dir) / 'edges.npz')
    df, _ = _load_detections_and_shape(well_run_dir, data_root=data_root, well=well)
    det_by_key = {(int(r['frame_index']), int(r['instance_id'])): r for r in df.to_dict('records')}

    n_e = len(edges['round'])
    p_same = edges['p'].astype(np.float64)
    p_div = edges['p_div'].astype(np.float64) if 'p_div' in edges else np.zeros(n_e, np.float64)
    rnd = edges['round'].astype(np.int64)
    src_f = edges['src_frame'].astype(np.int64)
    src_l = edges['src_label'].astype(np.int64)
    dst_l = edges['dst_label'].astype(np.int64)
    dist = edges['distance'].astype(np.float64)
    gate = edges['gate'].astype(np.float64)
    chosen = edges['chosen'].astype(bool)

    out_r1 = defaultdict(list)
    in_r1 = defaultdict(list)
    for i in range(n_e):
        if int(rnd[i]) == 1:
            t, sl, dl = int(src_f[i]), int(src_l[i]), int(dst_l[i])
            out_r1[(t, sl)].append(i)
            in_r1[(t + 1, dl)].append(i)

    def best_other(t_dst, dl, ex_t, ex_sl):
        best_j, best_s = None, -1.0
        for j in in_r1.get((t_dst, dl), ()):
            if int(src_f[j]) == ex_t and int(src_l[j]) == ex_sl:
                continue
            s = max(float(p_same[j]), float(p_div[j]))
            if s > best_s:
                best_j, best_s = j, s
        if best_j is None:
            return None
        return dict(
            src_frame=int(src_f[best_j]),
            src_label=int(src_l[best_j]),
            p_same=round(float(p_same[best_j]), 4),
            p_div=round(float(p_div[best_j]), 4),
            chosen=bool(chosen[best_j]),
        )

    pos_aug, neg_candidates = [], []
    for (t, sl), idxs in sorted(out_r1.items()):
        if (t, sl) in existing_r1 or len(idxs) < 2:
            continue
        src_det = det_by_key.get((t, sl))
        if src_det is None or not well_gt.is_verifiable_source((t, sl)):
            continue

        gt_u = well_gt.to_gt_node((t, sl))
        out_lks = well_gt.direct_from.get(gt_u, ())
        true_divs = {lk.dst[1] for lk in out_lks if lk.kind == MOTHER_DAUGHTER and lk.dst[0] == t + 1}
        true_conts = {lk.dst[1] for lk in out_lks if lk.kind == CONTINUATION and lk.dst[0] == t + 1}

        src_area = max(float(src_det['area']), 1.0)
        cand_gt_map = {int(dst_l[i]): well_gt.to_gt_node((t + 1, int(dst_l[i])))[1] for i in idxs}

        if len(true_divs) == 2 and true_divs.issubset(set(cand_gt_map.values())):
            # Build a simulated unseen-domain hesitant missed division (1 daughter linked as continuation, p_div in 0.12..0.46)
            d_idxs = [i for i in idxs if cand_gt_map[int(dst_l[i])] in true_divs]
            other_idxs = [i for i in idxs if i not in d_idxs]
            rng.shuffle(d_idxs)
            sim_p1 = float(rng.uniform(0.22, 0.47))
            sim_p2 = float(rng.uniform(0.10, min(0.45, sim_p1)))
            unmatched_mother = bool(rng.random() < 0.20)

            cands = []
            for rank, i in enumerate(d_idxs[:2]):
                dl = int(dst_l[i])
                dd = det_by_key.get((t + 1, dl))
                d_area = float(dd['area']) if dd else 0.0
                pd_val = sim_p1 if rank == 0 else sim_p2
                ps_val = float(rng.uniform(0.35, 0.62)) if (rank == 0 and not unmatched_mother) else float(rng.uniform(0.05, 0.28))
                is_ch = (rank == 0) and (not unmatched_mother)
                cands.append(dict(
                    dst_label=dl,
                    dst_track_id=int(dd['track_id']) if dd else -1,
                    x=round(float(dd['x']), 2) if dd else None,
                    y=round(float(dd['y']), 2) if dd else None,
                    area=d_area,
                    area_ratio=round(d_area / src_area, 3),
                    distance=round(float(dist[i]), 2),
                    gate=round(float(gate[i]), 2),
                    p_same=round(ps_val, 4),
                    p_div=round(pd_val, 4),
                    mi=round(float(rng.uniform(0.09, 0.19)), 4),
                    chosen=is_ch,
                    best_other_predecessor=best_other(t + 1, dl, t, sl),
                ))
            for i in other_idxs[:2]:
                dl = int(dst_l[i])
                dd = det_by_key.get((t + 1, dl))
                d_area = float(dd['area']) if dd else 0.0
                cands.append(dict(
                    dst_label=dl,
                    dst_track_id=int(dd['track_id']) if dd else -1,
                    x=round(float(dd['x']), 2) if dd else None,
                    y=round(float(dd['y']), 2) if dd else None,
                    area=d_area,
                    area_ratio=round(d_area / src_area, 3),
                    distance=round(float(dist[i]), 2),
                    gate=round(float(gate[i]), 2),
                    p_same=round(min(float(p_same[i]), 0.15), 4),
                    p_div=round(float(rng.uniform(0.01, 0.08)), 4),
                    mi=round(float(rng.uniform(0.01, 0.05)), 4),
                    chosen=False,
                    best_other_predecessor=best_other(t + 1, dl, t, sl),
                ))
            cands.sort(key=lambda c: (-max(c['p_div'], c['p_same']), c['distance']))
            ch_targets = [c['dst_label'] for c in cands if c['chosen']]
            pos_aug.append(dict(
                event_id=f'augdiv_t{t:04d}_m{sl}',
                kind='division_candidate',
                round=1,
                frame=t,
                g=1,
                dst_frame=t + 1,
                src_label=sl,
                src=_det_summary(src_det),
                progct_decision='division' if len(ch_targets) == 2 else 'continuation',
                progct_targets=ch_targets,
                priority=0.85,
                candidates=cands,
            ))
        elif len(true_conts) == 1:
            # Crowded non-dividing cell with >=2 nearby candidates -> hard negative against always-DIVIDE shortcut
            close_idxs = [i for i in idxs if float(dist[i]) <= 0.85 * float(gate[i])]
            if len(close_idxs) >= 2:
                neg_candidates.append((t, sl, src_det, close_idxs))

    # Also sample crowded non-dividing hard negatives from division-free training videos (e.g. ScriptaLive) so the VLM
    # practices rejecting false divisions across diverse nuclear morphologies, not only on dividing datasets.
    neg_quota = len(pos_aug) if pos_aug else min(len(neg_candidates), 24)
    if neg_quota > 0 and neg_candidates:
        n_neg = min(len(neg_candidates), neg_quota)
        picked_neg = [neg_candidates[k] for k in rng.choice(len(neg_candidates), size=n_neg, replace=False)]
        for t, sl, src_det, idxs in picked_neg:
            src_area = max(float(src_det['area']), 1.0)
            sorted_i = sorted(idxs, key=lambda i: float(dist[i]))[:3]
            cands = []
            for rank, i in enumerate(sorted_i):
                dl = int(dst_l[i])
                dd = det_by_key.get((t + 1, dl))
                d_area = float(dd['area']) if dd else 0.0
                cands.append(dict(
                    dst_label=dl,
                    dst_track_id=int(dd['track_id']) if dd else -1,
                    x=round(float(dd['x']), 2) if dd else None,
                    y=round(float(dd['y']), 2) if dd else None,
                    area=d_area,
                    area_ratio=round(d_area / src_area, 3),
                    distance=round(float(dist[i]), 2),
                    gate=round(float(gate[i]), 2),
                    p_same=round(float(p_same[i]) if rank == 0 else min(float(p_same[i]), 0.35), 4),
                    p_div=round(float(rng.uniform(0.14, 0.42)) if rank < 2 else 0.02, 4),
                    mi=round(float(rng.uniform(0.08, 0.17)), 4),
                    chosen=bool(chosen[i]),
                    best_other_predecessor=best_other(t + 1, dl, t, sl),
                ))
            cands.sort(key=lambda c: (-max(c['p_div'], c['p_same']), c['distance']))
            ch_targets = [c['dst_label'] for c in cands if c['chosen']]
            pos_aug.append(dict(
                event_id=f'augneg_t{t:04d}_m{sl}',
                kind='division_candidate',
                round=1,
                frame=t,
                g=1,
                dst_frame=t + 1,
                src_label=sl,
                src=_det_summary(src_det),
                progct_decision='continuation' if len(ch_targets) == 1 else ('division' if len(ch_targets) == 2 else 'unmatched'),
                progct_targets=ch_targets,
                priority=0.80,
                candidates=cands,
            ))

    events.extend(copy.deepcopy(pos_aug))
    return well_gt, events
