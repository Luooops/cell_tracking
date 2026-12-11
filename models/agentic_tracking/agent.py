"""
agent.py
========
Step-bounded visual tool-use agent for uncertain local cell-tracking events.

At each step the agent inspects rendered multi-frame fluorescence + contour panels and structured ProGCT edge context,
and emits one JSON object -- either invoking a deterministic tool from VideoWorkspace (`extend_temporal_view`,
`query_graph_context`, `resegment_roi`) or committing to a terminal tracking action (`DIVIDE`, `LINK`, `UNLINK`,
`KEEP_PROGCT`). All prompts and rules are strictly dataset-agnostic.
"""
import json
import re
from pathlib import Path

import numpy as np

SYSTEM_PROMPT = """You are a live-cell fluorescence microscopy tracking agent verifying uncertain local events flagged by a calibrated GNN tracker (ProGCT).

Visual panels have two rows across consecutive frames t:
- Top row: window-normalized raw fluorescence (preserving mitotic chromatin condensation brightening and faint unsegmented nuclei).
- Bottom row: same crops overlaid with cell contours and tags:
  * M (gold): candidate mother cell up to frame t.
  * S (gold): source cell up to frame t.
  * C1, C2, ... (colored): candidate target detections at the target frame and their subsequent trajectories.
  * O1, O2, ... (colored): orphan track starts appearing 2-4 frames after an internal track disappearance; red '+' marks the velocity-extrapolated position in intermediate gap frames.

Cost principles:
- False divisions are costly: choose DIVIDE only when M visibly divides into two smaller daughter nuclei (e.g. C1 and C2) separating after frame t, and neither daughter is simply the continuation of another existing neighbour cell.
- For internal track_termination events with orphan_starts, call resegment_roi on intermediate gap frame(s) to check whether an unsegmented fluorescent nucleus physically bridges S to O_k before choosing LINK.
- When evidence is ambiguous or ProGCT is already right, output KEEP_PROGCT.

Output strictly ONE JSON object per turn (no extra prose outside JSON):
- Tool call (only when more inspection is needed and steps remain):
  {"tool": "extend_temporal_view", "half_window": 2, "contrast_high": 99.5}
  {"tool": "query_graph_context", "target_tag": "C1"}
  {"tool": "resegment_roi", "frame_offset": 1, "cellprob_threshold": -2.0}
- Final decision:
  {"decision": "DIVIDE", "targets": ["C1", "C2"], "reason": "brief visual evidence"}
  {"decision": "LINK", "targets": ["C1"], "reason": "brief visual evidence"}
  {"decision": "UNLINK", "targets": [], "reason": "brief visual evidence"}
  {"decision": "KEEP_PROGCT", "targets": [], "reason": "brief visual evidence"}
"""


def _strip_thinking(text):
    return re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()


def parse_agent_json(text):
    """Extract the last valid JSON object containing 'tool' or 'decision' from a model response."""
    cleaned = _strip_thinking(str(text))
    fenced = re.findall(r'```(?:json)?\s*(\{.*?\})\s*```', cleaned, flags=re.DOTALL)
    candidates = list(fenced)
    # Brace-balanced scan for bare JSON objects
    depth, start = 0, None
    for idx, ch in enumerate(cleaned):
        if ch == '{':
            if depth == 0:
                start = idx
            depth += 1
        elif ch == '}' and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                candidates.append(cleaned[start:idx + 1])
                start = None

    for raw in reversed(candidates):
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and ('decision' in obj or 'tool' in obj):
            return obj
    return None


def build_event_prompt(event, tag_map, frames_shown, step_idx, max_steps):
    """Format the structured numerical context accompanying the initial multi-frame panel."""
    lines = [
        f"Event: {event['event_id']} | kind: {event['kind']} | frame t={event['frame']} | panel frames: {frames_shown}",
        f"Source cell ({'M' if event['kind'] == 'division_candidate' else 'S'}): label={event['src_label']}, "
        f"area={event['src']['area']:.0f}px, intensity={event['src']['mean_intensity']:.1f}",
    ]
    if event['kind'] in ('division_candidate', 'link_candidate'):
        lines.append(f"ProGCT current choice: {event['progct_decision']} -> labels {event['progct_targets']}")
        inv_tag = {int(lbl): tag for tag, lbl in tag_map.items() if tag.startswith('C')}
        lines.append("Candidates at target frame:")
        for cand in event.get('candidates', ()):
            dl = int(cand['dst_label'])
            if dl not in inv_tag:
                continue
            comp = cand.get('best_other_predecessor')
            comp_str = (f"other_pred(label={comp['src_label']}, p_same={comp['p_same']:.3f}, chosen={comp['chosen']})"
                        if comp else "other_pred=None")
            lines.append(
                f"  {inv_tag[dl]} (label={dl}): p_same={cand['p_same']:.3f}, p_div={cand['p_div']:.3f}, "
                f"mi={cand['mi']:.3f}, dist={cand['distance']:.1f}/{cand['gate']:.1f}, "
                f"area_ratio={cand['area_ratio']:.2f}, chosen={cand['chosen']}, {comp_str}"
            )
    else:
        lines.append(
            f"Track length={event['track_length']}, velocity={event['velocity']}, "
            f"extrapolated t+1 xy={event['predicted_next_xy']}, border_dist={event['border_distance']:.1f}px"
        )
        inv_tag = {int(lbl): tag for tag, lbl in tag_map.items() if tag.startswith('O')}
        if event.get('orphan_starts'):
            lines.append("Nearby orphan track starts in later frames:")
            for orph in event['orphan_starts']:
                ol = int(orph['label'])
                if ol in inv_tag:
                    lines.append(
                        f"  {inv_tag[ol]} (frame={orph['frame']}, gap={orph['gap']}, label={ol}): "
                        f"dist={orph['distance']:.1f}, area_ratio={orph['area_ratio']:.2f}"
                    )
        else:
            lines.append("Nearby orphan track starts: None")

    if step_idx + 1 >= max_steps:
        lines.append("Final step reached: you MUST output a terminal JSON decision now.")
    else:
        if event['kind'] == 'division_candidate':
            hint = "Recommended tool before DIVIDE: extend_temporal_view (or query_graph_context); do NOT call resegment_roi on g=1."
        elif event['kind'] == 'track_termination':
            hint = "Recommended tool before LINK: resegment_roi to verify unsegmented fluorescence in the gap frame."
        else:
            hint = "Output KEEP_PROGCT directly unless visual/graph evidence clearly contradicts ProGCT (do NOT call resegment_roi on g=1)."
        lines.append(f"Step {step_idx + 1}/{max_steps}: {hint}")
    return '\n'.join(lines)


def resolve_decision(event, tag_map, parsed):
    """Map an agent's JSON decision ('C1', 'O1' or raw integer labels) into (dst_frame, dst_label) target_nodes."""
    if not parsed or 'decision' not in parsed:
        return dict(action='KEEP_PROGCT', target_nodes=[], reason='fallback_no_valid_decision', raw=parsed)

    action = str(parsed['decision']).upper().strip()
    raw_targets = parsed.get('targets') or []
    if not isinstance(raw_targets, list):
        raw_targets = [raw_targets]

    orphan_by_label = {int(o['label']): int(o['frame']) for o in event.get('orphan_starts', ())}
    cand_labels = {int(c['dst_label']) for c in event.get('candidates', ())}
    target_nodes = []

    for item in raw_targets:
        lbl = None
        if isinstance(item, str) and item.strip().upper() in tag_map:
            tag_key = item.strip().upper()
            if tag_key in ('M', 'S'):
                continue
            lbl = int(tag_map[tag_key])
        else:
            try:
                lbl = int(item)
            except (TypeError, ValueError):
                lbl = None
        if lbl is None:
            continue
        if event['kind'] == 'track_termination' and lbl in orphan_by_label:
            node = (orphan_by_label[lbl], lbl)
        elif event['kind'] in ('division_candidate', 'link_candidate') and lbl in cand_labels:
            node = (int(event['dst_frame']), lbl)
        else:
            continue
        if node not in target_nodes:
            target_nodes.append(node)

    return dict(
        action=action,
        target_nodes=target_nodes,
        reason=str(parsed.get('reason', ''))[:300],
    )


class HeuristicToolBackend:
    """Dataset-agnostic rule-based tool caller for local testing and non-VLM tool ablation."""
    def __call__(self, messages, event, step_idx, max_steps):
        kind = event['kind']
        if kind == 'track_termination':
            orphans = event.get('orphan_starts', ())
            if not orphans:
                return json.dumps(dict(decision='KEEP_PROGCT', targets=[], reason='no_orphan_to_bridge'))
            if step_idx == 0 and max_steps > 1:
                return json.dumps(dict(tool='resegment_roi', frame_offset=1, cellprob_threshold=-2.0))
            last_text = str(messages[-1]['content'][-1]['text'])
            if '"prompt_signal_zscore":' in last_text:
                m = re.search(r'"prompt_signal_zscore":\s*([-0-9.]+)', last_text)
                on_ex = re.search(r'"prompt_on_existing_label":\s*([0-9]+)', last_text)
                z = float(m.group(1)) if m else 0.0
                ex = int(on_ex.group(1)) if on_ex else 0
                if z >= 3.5 and ex == 0:
                    return json.dumps(dict(decision='LINK', targets=['O1'],
                                           reason=f'unsegmented fluorescence signal z={z:.2f} in gap'))
            return json.dumps(dict(decision='KEEP_PROGCT', targets=[], reason='insufficient_gap_signal'))

        if kind == 'division_candidate':
            cands = event.get('candidates', ())
            if event['progct_decision'] != 'division' and len(cands) >= 2:
                c1, c2 = cands[0], cands[1]
                comp1 = c1.get('best_other_predecessor')
                comp2 = c2.get('best_other_predecessor')
                free1 = comp1 is None or (not comp1['chosen'] and comp1['p_same'] < 0.5)
                free2 = comp2 is None or (not comp2['chosen'] and comp2['p_same'] < 0.5)
                a1, a2 = float(c1['area_ratio']), float(c2['area_ratio'])
                sym = abs(a1 - a2) / max(a1, a2, 1e-6) <= 0.45
                if (c1['p_div'] >= 0.25 and c2['p_div'] >= 0.20 and free1 and free2
                        and 0.20 <= a1 <= 0.95 and 0.20 <= a2 <= 0.95 and sym):
                    if step_idx == 0 and max_steps > 1:
                        return json.dumps(dict(tool='extend_temporal_view', half_window=2, contrast_high=99.5))
                    return json.dumps(dict(decision='DIVIDE', targets=['C1', 'C2'],
                                           reason='symmetric daughter pair without strong external predecessors'))
            return json.dumps(dict(decision='KEEP_PROGCT', targets=[], reason='keep_progct_division_state'))

        return json.dumps(dict(decision='KEEP_PROGCT', targets=[], reason='keep_progct_link_state'))


class HuggingFaceVLMBackend:
    """Local open-weight VLM backend (supports Qwen2.5-VL / Qwen3-VL, Gemma 4, MedGemma, InternVL + optional LoRA)."""
    def __init__(self, model_name_or_path, lora_path=None, device='auto', max_new_tokens=256, temperature=0.0):
        import torch
        from transformers import AutoProcessor

        self.torch = torch
        self.max_new_tokens = int(max_new_tokens)
        self.temperature = float(temperature)
        self.processor = AutoProcessor.from_pretrained(model_name_or_path, trust_remote_code=True)

        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        device_map = 'auto' if device in ('auto', 'cuda') and torch.cuda.is_available() else None

        model = None
        errors = []
        for cls_name in ('AutoModelForImageTextToText', 'AutoModelForVision2Seq', 'Qwen2_5_VLForConditionalGeneration'):
            try:
                import transformers
                cls = getattr(transformers, cls_name, None)
                if cls is None:
                    continue
                try:
                    model = cls.from_pretrained(
                        model_name_or_path,
                        dtype=dtype,
                        device_map=device_map,
                        trust_remote_code=True,
                    )
                except TypeError:
                    model = cls.from_pretrained(
                        model_name_or_path,
                        torch_dtype=dtype,
                        device_map=device_map,
                        trust_remote_code=True,
                    )
                break
            except Exception as exc:
                errors.append(f'{cls_name}: {exc}')
        if model is None:
            detail = '; '.join(errors) or 'no compatible model class found'
            raise RuntimeError(f'Could not load multimodal model {model_name_or_path!r} via transformers ({detail})')

        if device_map is None and device not in ('auto', None):
            model = model.to(device)
        if lora_path is not None:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, str(lora_path))
            if hasattr(model, 'merge_and_unload'):
                model = model.merge_and_unload()
        self.model = model.eval()

    def __call__(self, messages, event, step_idx, max_steps):
        from PIL import Image

        pil_images = []
        hf_messages = []
        for msg in messages:
            content_list = []
            for item in msg['content']:
                if item['type'] == 'image':
                    arr = item['image']
                    pil = Image.fromarray(arr) if isinstance(arr, np.ndarray) else item['image']
                    pil_images.append(pil)
                    content_list.append(dict(type='image', image=pil))
                else:
                    content_list.append(dict(type='text', text=item['text']))
            hf_messages.append(dict(role=msg['role'], content=content_list))

        try:
            inputs = self.processor.apply_chat_template(
                hf_messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors='pt',
            )
        except Exception:
            prompt_text = self.processor.apply_chat_template(
                hf_messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self.processor(
                text=[prompt_text],
                images=pil_images if pil_images else None,
                padding=True,
                return_tensors='pt',
            )
        target_device = next(self.model.parameters()).device
        inputs = {k: (v.to(target_device) if hasattr(v, 'to') else v) for k, v in inputs.items()}

        gen_kwargs = dict(max_new_tokens=self.max_new_tokens)
        if self.temperature > 0.0:
            gen_kwargs.update(do_sample=True, temperature=self.temperature)
        else:
            gen_kwargs.update(do_sample=False)

        with self.torch.inference_mode():
            out_ids = self.model.generate(**inputs, **gen_kwargs)
        in_len = inputs['input_ids'].shape[1]
        trimmed = out_ids[:, in_len:]
        decoded = self.processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return decoded[0]


def run_event_loop(workspace, event, backend, max_steps=3, segmenter=None, panel_dir=None):
    """Execute a step-bounded tool-use episode on one routed event.
    -> (resolved_decision_dict, trace_dict)."""
    max_steps = max(1, int(max_steps))
    init_panel_path = (Path(panel_dir) / f"{event['event_id']}_step0.png") if panel_dir else None

    # Render initial compact 3-frame view (half_window=1) so easy cases stay lightweight
    t = int(event['frame'])
    view_meta = workspace.render_event_view(event, half_window=1, out_path=init_panel_path)
    tag_map = view_meta['tag_map']
    init_rgb = view_meta['image_rgb']

    prompt0 = build_event_prompt(event, tag_map, view_meta['frames_shown'], step_idx=0, max_steps=max_steps)
    messages = [
        dict(role='system', content=[dict(type='text', text=SYSTEM_PROMPT)]),
        dict(role='user', content=[
            dict(type='image', image=init_rgb),
            dict(type='text', text=prompt0),
        ]),
    ]

    steps_trace = []
    final_parsed = None
    for step_idx in range(max_steps):
        raw_reply = backend(messages, event, step_idx, max_steps)
        parsed = parse_agent_json(raw_reply)
        messages.append(dict(role='assistant', content=[dict(type='text', text=str(raw_reply))]))

        if parsed is None:
            steps_trace.append(dict(step=step_idx, raw_reply=str(raw_reply), error='unparseable_json'))
            break

        if 'decision' in parsed:
            final_parsed = parsed
            steps_trace.append(dict(step=step_idx, raw_reply=str(raw_reply), decision=parsed))
            break

        # If on the last allowed step the model still asked for a tool, stop and fall back safely to KEEP_PROGCT
        if step_idx + 1 >= max_steps:
            steps_trace.append(dict(step=step_idx, raw_reply=str(raw_reply), error='tool_called_on_final_step'))
            break

        tool_name = str(parsed.get('tool', '')).strip()
        tool_obs_content = []
        tool_record = dict(step=step_idx, tool=tool_name, args=parsed)

        if tool_name == 'extend_temporal_view':
            hw = int(np.clip(int(parsed.get('half_window', 2)), 1, 4))
            ch = float(np.clip(float(parsed.get('contrast_high', 99.5)), 90.0, 99.9))
            step_png = (Path(panel_dir) / f"{event['event_id']}_step{step_idx + 1}.png") if panel_dir else None
            ext_meta = workspace.render_event_view(event, half_window=hw, contrast_clip=(1.0, ch), out_path=step_png)
            ext_rgb = ext_meta['image_rgb']
            obs_text = (f"Extended view rendered: frames={ext_meta['frames_shown']}, contrast_high={ch}. "
                        f"{'Now output your final JSON decision.' if step_idx + 2 >= max_steps else 'Continue or decide.'}")
            tool_obs_content = [dict(type='image', image=ext_rgb), dict(type='text', text=obs_text)]
            tool_record['result'] = dict(frames_shown=ext_meta['frames_shown'], contrast_high=ch)

        elif tool_name == 'query_graph_context':
            tag = str(parsed.get('target_tag', 'M')).strip().upper()
            lbl = tag_map.get(tag)
            if lbl is None:
                obs = dict(error=f'unknown tag {tag!r}', valid_tags=list(tag_map))
            else:
                if tag in ('M', 'S'):
                    q_frame = t
                elif event['kind'] == 'track_termination':
                    orph_frames = {int(o['label']): int(o['frame']) for o in event.get('orphan_starts', ())}
                    q_frame = orph_frames.get(int(lbl), t + 1)
                else:
                    q_frame = int(event['dst_frame'])
                obs = workspace.query_graph_context(q_frame, int(lbl))
            obs_text = f"query_graph_context({tag}): {json.dumps(obs)}"
            tool_obs_content = [dict(type='text', text=obs_text)]
            tool_record['result'] = obs

        elif tool_name == 'resegment_roi':
            offset = int(np.clip(int(parsed.get('frame_offset', 1)), 1, 4))
            cp_thresh = float(np.clip(float(parsed.get('cellprob_threshold', -2.0)), -6.0, 2.0))
            vx, vy = event.get('velocity', [0.0, 0.0])
            px = float(event['src']['x']) + float(vx) * offset
            py = float(event['src']['y']) + float(vy) * offset
            obs = workspace.resegment_roi(
                frame=t + offset,
                center_xy=(px, py),
                roi_radius=max(40, int(round(float(event.get('gate', 48.0))))),
                prompt_xy=(px, py),
                cellprob_threshold=cp_thresh,
                segmenter=segmenter,
            )
            obs_text = f"resegment_roi(t+{offset}={t + offset}): {json.dumps(obs)}"
            tool_obs_content = [dict(type='text', text=obs_text)]
            tool_record['result'] = obs

        else:
            obs = dict(error=f'unknown tool {tool_name!r}')
            tool_obs_content = [dict(type='text', text=json.dumps(obs))]
            tool_record['result'] = obs

        steps_trace.append(tool_record)
        messages.append(dict(role='user', content=tool_obs_content))

    resolved = resolve_decision(event, tag_map, final_parsed)
    tool_calls_used = sum(1 for s in steps_trace if 'tool' in s)
    trace = dict(
        event_id=event['event_id'],
        kind=event['kind'],
        frame=event['frame'],
        src_label=event['src_label'],
        tag_map=tag_map,
        tool_calls=tool_calls_used,
        steps=steps_trace,
        resolved=resolved,
    )
    return resolved, trace
