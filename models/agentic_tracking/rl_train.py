"""
rl_train.py
===========
Self-contained Multi-Turn Tool-Use GRPO (Group Relative Policy Optimization) trainer with LoRA and verifiable tracking
rewards (`reward.py`) for `models/agentic_tracking`.

Two subcommands:
    prep-dnn    run frozen ProGCT checkpoints on DynamicNuclearNet training videos (`train60..train90`) to produce
                `<out>/<well>/{instance_tracks.csv, lineage.json, edges.npz}` without touching evaluation videos
    train       sample balanced local uncertain/boundary events strictly from training splits (refusing any held-out
                test wells or unseen evaluation datasets) and fine-tune a LoRA adapter on an open-weight VLM via
                online GRPO with per-turn activation freeing and adapter-disabled KL reference scoring
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time

import numpy as np

from models.agentic_tracking.agent import run_event_loop
from models.agentic_tracking.reward import build_well_training_events, event_needs_override, score_episode
from models.agentic_tracking.router import RouterConfig
from models.agentic_tracking.tools import VideoWorkspace
from utils.config import read_config, resolve_dataset

FORBIDDEN_DATASETS = {'Fluo-N2DL-HeLa'}


def _parse_train_source(spec_str):
    """Parse '<dataset>:<progct_run_dir>[:well1,well2,...]'."""
    parts = spec_str.split(':')
    if len(parts) < 2:
        raise ValueError(f'Expected --train-source <dataset>:<progct_run_dir>[:w1,w2,...], got {spec_str!r}')
    dataset = parts[0].strip()
    # Handle Windows drive letters like D:\... if ever used locally
    if len(parts) >= 3 and len(parts[1]) == 1 and parts[2].startswith(('\\', '/')):
        run_dir = f'{parts[1]}:{parts[2]}'
        wells = parts[3].split(',') if len(parts) >= 4 and parts[3] else None
    else:
        run_dir = parts[1].strip()
        wells = [w.strip() for w in parts[2].split(',') if w.strip()] if len(parts) >= 3 and parts[2].strip() else None
    return dataset, Path(run_dir), wells


def collect_leak_free_training_pool(train_sources, config_path='config.json', exclude_wells=(),
                                    router_cfg=RouterConfig(), augment_divisions=True, seed=0):
    """Build [(dataset, well, data_root, run_well_dir, well_gt, event), ...] strictly from non-held-out training data."""
    cfg, cfg_dir = read_config(config_path)
    excluded = set(exclude_wells or ())
    pool_by_kind = defaultdict(list)

    for idx, src_str in enumerate(train_sources):
        ds_name, run_dir, explicit_wells = _parse_train_source(src_str)
        if ds_name in FORBIDDEN_DATASETS:
            raise ValueError(f'Refusing to train on unseen evaluation dataset {ds_name!r}')
        ds = resolve_dataset(cfg, cfg_dir, name=ds_name, root=None)
        held_out = set(ds.get('held_out') or ())
        data_root = Path(ds['root'])

        avail = sorted(p.name for p in run_dir.iterdir() if p.is_dir() and (p / 'edges.npz').is_file())
        wells = explicit_wells if explicit_wells is not None else [w for w in avail if w not in held_out and w not in excluded]
        leaked = [w for w in wells if w in held_out]
        if leaked:
            raise ValueError(f'Refusing to include held-out test wells in RL training: {ds_name} {leaked}')
        wells = [w for w in wells if w in avail and w not in excluded]
        if not wells:
            raise ValueError(f'No valid training wells found for {src_str!r}')

        for w_idx, w in enumerate(wells):
            # Additional guard on DynamicNuclearNet: never train on val* or test* or non-RAW train45..59
            if ds_name == 'DynamicNuclearNet' and not (w.startswith('train') and int(w.replace('train', '')) >= 60):
                raise ValueError(f'Refusing non-RAW264.7 / evaluation DynamicNuclearNet sequence in training: {w!r}')
            well_gt, events = build_well_training_events(
                data_root=data_root,
                well=w,
                well_run_dir=run_dir / w,
                router_cfg=router_cfg,
                augment_divisions=augment_divisions,
                seed=seed + idx * 100 + w_idx,
            )
            for ev in events:
                item = dict(
                    dataset=ds_name,
                    well=w,
                    data_root=data_root,
                    well_run_dir=run_dir / w,
                    well_gt=well_gt,
                    event=ev,
                    needs_override=event_needs_override(well_gt, ev),
                )
                pool_by_kind[ev['kind']].append(item)

    return pool_by_kind


def sample_balanced_curriculum(pool_by_kind, n_episodes, seed=0):
    """Sample a stratified curriculum across event kinds AND 1:1 positive-override vs negative-keep within each kind,
    so neither 'always KEEP_PROGCT' nor 'always DIVIDE/LINK' can dominate expected reward."""
    rng = np.random.default_rng(seed)
    weights = {'division_candidate': 0.55, 'track_termination': 0.25, 'link_candidate': 0.20}
    pos_share_target = {'division_candidate': 0.55, 'track_termination': 0.50, 'link_candidate': 0.45}
    active = {k: list(v) for k, v in pool_by_kind.items() if v}
    if not active:
        raise ValueError('Training event pool is empty')

    total_w = sum(weights.get(k, 0.25) for k in active)
    quotas = {k: int(round(n_episodes * weights.get(k, 0.25) / total_w)) for k in active}
    schedule = []
    for k, q in quotas.items():
        items = active[k]
        pos = [it for it in items if it.get('needs_override')]
        neg = [it for it in items if not it.get('needs_override')]
        rng.shuffle(pos)
        rng.shuffle(neg)
        if pos and neg:
            q_pos = int(round(q * pos_share_target.get(k, 0.5)))
            q_neg = max(0, q - q_pos)
            for i in range(q_pos):
                schedule.append(pos[i % len(pos)])
            for i in range(q_neg):
                schedule.append(neg[i % len(neg)])
        else:
            src = pos or neg
            for i in range(q):
                schedule.append(src[i % len(src)])

    while len(schedule) < n_episodes:
        for k in sorted(active):
            if len(schedule) < n_episodes:
                schedule.append(active[k][len(schedule) % len(active[k])])
    schedule = schedule[:n_episodes]
    rng.shuffle(schedule)
    return schedule


def compute_grpo_advantages(rewards, min_std=0.5, eps=1e-4):
    """Group-normalized advantages A_i = (r_i - mean(r)) / max(std(r), min_std).
    Flooring the denominator at `min_std` prevents tiny tool-fee differences (e.g. 0.05) on tied-accuracy groups from
    being amplified 40x into +-1.0 advantages and collapsing tool usage."""
    r = np.asarray(rewards, dtype=np.float64)
    std = float(r.std())
    if std < 1e-5:
        return np.zeros_like(r), True
    denom = max(std, float(min_std)) + eps
    adv = (r - float(r.mean())) / denom
    return adv, False


def schulman_kl_from_logps(cur_logp, ref_logp, clamp_range=5.0):
    """Non-negative unbiased KL estimator exp(ref - cur) - (ref - cur) - 1, clamped for bfloat16 stability."""
    import torch
    diff = torch.clamp(ref_logp - cur_logp, -float(clamp_range), float(clamp_range))
    return torch.exp(diff) - diff - 1.0


def extend_inputs_for_scoring(cpu_in, gen_ids, device):
    """Extend prompt-only processor outputs with `gen_ids` for teacher-forced log-prob scoring.
    Pads [B, prompt_len] token-aligned masks/type-ids (`attention_mask`, `mm_token_type_ids`, `token_type_ids`) so
    multimodal RoPE indexers (e.g. Qwen2.5-VL `get_rope_index`, Gemma 3/4) see matching sequence lengths, drops stale
    prompt-only `position_ids` / `cache_position`, and preserves vision tensors (`pixel_values`, `image_grid_thw`)."""
    import torch
    prompt_len = int(cpu_in['input_ids'].shape[1])
    batch_size, gen_len = int(gen_ids.shape[0]), int(gen_ids.shape[1])
    fwd = {}
    for k, v in cpu_in.items():
        if k in ('position_ids', 'cache_position', 'past_key_values'):
            continue
        if k == 'input_ids':
            fwd[k] = torch.cat([v, gen_ids], dim=1).to(device)
        elif k == 'attention_mask':
            ext = torch.ones((batch_size, gen_len), dtype=v.dtype, device=v.device)
            fwd[k] = torch.cat([v, ext], dim=1).to(device)
        elif k in ('mm_token_type_ids', 'token_type_ids'):
            ext = torch.zeros((batch_size, gen_len), dtype=v.dtype, device=v.device)
            fwd[k] = torch.cat([v, ext], dim=1).to(device)
        elif hasattr(v, 'shape') and v.ndim == 2 and v.shape[0] == batch_size and v.shape[1] == prompt_len \
                and k not in ('pixel_values', 'image_grid_thw', 'video_grid_thw', 'image_sizes'):
            ext = torch.zeros((batch_size, gen_len), dtype=v.dtype, device=v.device)
            fwd[k] = torch.cat([v, ext], dim=1).to(device)
        else:
            fwd[k] = v.to(device) if hasattr(v, 'to') else v
    return fwd


def sequence_token_logprobs(logits, full_input_ids, prompt_len):
    """Extract per-token log-probabilities of generated assistant tokens full_input_ids[:, prompt_len:].
    logits: [1, L_total, V], full_input_ids: [1, L_total]. -> [L_gen] tensor."""
    import torch
    import torch.nn.functional as F
    # Token at position p is predicted by logits at position p - 1
    pred_logits = logits[:, prompt_len - 1:-1, :].float()
    target_ids = full_input_ids[:, prompt_len:]
    log_probs = F.log_softmax(pred_logits, dim=-1)
    token_lp = torch.gather(log_probs, dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)
    return token_lp.squeeze(0)


class TrainableVLMPolicy:
    """LoRA-wrapped HuggingFace VLM supporting stochastic rollout recording and per-turn GRPO gradient accumulation."""
    def __init__(self, model_name_or_path, lora_r=16, lora_alpha=32, lora_dropout=0.05,
                 device='auto', max_new_tokens=192, temperature=0.8):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoProcessor

        self.torch = torch
        self.max_new_tokens = int(max_new_tokens)
        self.temperature = float(temperature)
        self.processor = AutoProcessor.from_pretrained(model_name_or_path, trust_remote_code=True)

        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        device_map = 'auto' if device in ('auto', 'cuda') and torch.cuda.is_available() else None

        base_model = None
        errors = []
        for cls_name in ('AutoModelForImageTextToText', 'AutoModelForVision2Seq', 'Qwen2_5_VLForConditionalGeneration'):
            try:
                import transformers
                cls = getattr(transformers, cls_name, None)
                if cls is None:
                    continue
                try:
                    base_model = cls.from_pretrained(
                        model_name_or_path,
                        dtype=dtype,
                        device_map=device_map,
                        trust_remote_code=True,
                    )
                except TypeError:
                    base_model = cls.from_pretrained(
                        model_name_or_path,
                        torch_dtype=dtype,
                        device_map=device_map,
                        trust_remote_code=True,
                    )
                break
            except Exception as exc:
                errors.append(f'{cls_name}: {exc}')
        if base_model is None:
            raise RuntimeError(f'Could not load VLM {model_name_or_path!r} ({"; ".join(errors)})')

        if device_map is None and device not in ('auto', None):
            base_model = base_model.to(device)

        if hasattr(base_model, 'config'):
            base_model.config.use_cache = False
        for sub in (base_model, getattr(base_model, 'language_model', None)):
            if sub is not None and hasattr(sub, 'enable_input_require_grads'):
                try:
                    sub.enable_input_require_grads()
                except NotImplementedError:
                    pass
        if hasattr(base_model, 'gradient_checkpointing_enable'):
            try:
                base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            except TypeError:
                base_model.gradient_checkpointing_enable()

        lora_cfg = LoraConfig(
            r=int(lora_r),
            lora_alpha=int(lora_alpha),
            lora_dropout=float(lora_dropout),
            target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
            bias='none',
        )
        self.model = get_peft_model(base_model, lora_cfg)
        self._recorded_turns = None

    @property
    def device(self):
        return next(self.model.parameters()).device

    def _encode_messages(self, messages):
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
                hf_messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors='pt'
            )
        except Exception:
            prompt_text = self.processor.apply_chat_template(
                hf_messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self.processor(
                text=[prompt_text], images=pil_images if pil_images else None, padding=True, return_tensors='pt'
            )
        return dict(inputs)

    def start_rollout_recording(self):
        self._recorded_turns = []

    def pop_recorded_turns(self):
        turns = self._recorded_turns or []
        self._recorded_turns = None
        return turns

    def __call__(self, messages, event, step_idx, max_steps):
        """Backend callable plugged straight into agent.run_event_loop during stochastic GRPO rollouts."""
        torch = self.torch
        cpu_inputs = self._encode_messages(messages)
        dev = self.device
        gpu_inputs = {k: (v.to(dev) if hasattr(v, 'to') else v) for k, v in cpu_inputs.items()}

        self.model.eval()
        prev_cache = getattr(self.model.config, 'use_cache', False)
        self.model.config.use_cache = True
        try:
            with torch.no_grad():
                out_ids = self.model.generate(
                    **gpu_inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=(self.temperature > 0.0),
                    temperature=max(self.temperature, 1e-3),
                    top_p=0.95,
                )
        finally:
            self.model.config.use_cache = prev_cache

        prompt_len = int(gpu_inputs['input_ids'].shape[1])
        gen_ids = out_ids[:, prompt_len:].detach().cpu()
        if self._recorded_turns is not None and gen_ids.shape[1] > 0:
            stored = {k: (v.detach().cpu() if hasattr(v, 'detach') else v) for k, v in cpu_inputs.items()}
            self._recorded_turns.append((stored, gen_ids))

        decoded = self.processor.batch_decode(gen_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return decoded[0]

    def accumulate_trajectory_gradients(self, turns, advantage, group_size, grad_accum, kl_beta=0.02):
        """Accumulate per-turn GRPO + Schulman KL gradients into LoRA parameters, freeing activations every turn."""
        torch = self.torch
        total_tokens = sum(int(g.shape[1]) for _, g in turns)
        if total_tokens == 0:
            return 0.0, 0.0

        self.model.train()
        self.model.config.use_cache = False
        dev = self.device
        scale = 1.0 / float(max(1, group_size) * max(1, grad_accum) * total_tokens)
        adv_val = float(advantage)

        loss_sum = 0.0
        kl_sum = 0.0
        for cpu_in, gen_ids in turns:
            prompt_len = int(cpu_in['input_ids'].shape[1])
            fwd_kwargs = extend_inputs_for_scoring(cpu_in, gen_ids, dev)

            with torch.no_grad(), self.model.disable_adapter():
                ref_out = self.model(**fwd_kwargs)
                ref_lp = sequence_token_logprobs(ref_out.logits, fwd_kwargs['input_ids'], prompt_len).detach()
                del ref_out

            cur_out = self.model(**fwd_kwargs)
            cur_lp = sequence_token_logprobs(cur_out.logits, fwd_kwargs['input_ids'], prompt_len)
            kl_tokens = schulman_kl_from_logps(cur_lp, ref_lp)
            turn_loss = scale * (-adv_val * cur_lp + float(kl_beta) * kl_tokens).sum()
            turn_loss.backward()

            loss_sum += float(turn_loss.detach().cpu())
            kl_sum += float(kl_tokens.detach().mean().cpu())
            del cur_out, cur_lp, ref_lp, kl_tokens, turn_loss, fwd_kwargs

        return loss_sum, kl_sum / max(1, len(turns))

    def save_lora(self, save_dir):
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(save_dir)
        self.processor.save_pretrained(save_dir)


def run_prep_dnn(args):
    """Run existing ProGCT ensemble checkpoints on DynamicNuclearNet train60..train90 to produce training edges.npz."""
    out_root = Path(args.output_root)
    if out_root.exists():
        raise FileExistsError(f'Refusing to overwrite existing output directory: {out_root}')

    import pandas as pd
    from models.gnn_tracking.graph import Video
    from models.gnn_bayesian.confidence import summarize
    from models.gnn_bayesian.data import load
    from models.gnn_bayesian.model import load_model
    from models.gnn_bayesian.track import LINK_THRESH, Recorder, track_video
    from utils.runners import export_gnn_well

    ckpt_dir = Path(args.checkpoints_dir)
    models = []
    for s in args.seeds:
        p = ckpt_dir / f'{args.prefix}_seed{s}.pt'
        if not p.is_file():
            raise FileNotFoundError(f'Missing ProGCT checkpoint: {p}')
        models.append(load_model(p))

    videos = args.videos or [f'train{i}' for i in range(60, 91)]
    for v in videos:
        if not (v.startswith('train') and int(v.replace('train', '')) >= 60):
            raise ValueError(f'prep-dnn only allows RAW264.7 training sequences train60..train90, got {v!r}')

    cache = Path(args.cache_dir) if args.cache_dir else (out_root / 'cache')
    out_root.mkdir(parents=True, exist_ok=False)

    for idx, well in enumerate(videos, start=1):
        spec = f'DynamicNuclearNet/{well}'
        video = Video(*load(spec, cache))
        views = [Video(*load(spec, cache, flip)) for flip in ('h', 'v')] if args.tta else []
        recorder = Recorder(video)
        assign, parent = track_video(
            models, video, 'DynamicNuclearNet', divisions=True, recorder=recorder,
            prior='none', views=views, link_thresh=LINK_THRESH, gap_thresh=LINK_THRESH,
        )
        well_dir = out_root / well
        report = export_gnn_well(well_dir, video, assign, parent, recorder)
        links, tracks, confidence = summarize(recorder.arrays(), pd.read_csv(well_dir / 'instance_tracks.csv'))
        links.to_csv(well_dir / 'links.csv', index=False)
        tracks.to_csv(well_dir / 'tracks_confidence.csv', index=False)
        (well_dir / 'metrics.json').write_text(
            json.dumps(dict(**report, confidence=confidence, tta=args.tta, prefix=args.prefix), indent=2),
            encoding='utf-8',
        )
        print(f'[{idx}/{len(videos)}] {spec}: tracks={len(tracks)} divisions={len(parent)}', flush=True)
    return 0


def run_grpo_train(args, policy_override=None):
    out_root = Path(args.output_root)
    if out_root.exists():
        raise FileExistsError(f'Refusing to overwrite existing output directory: {out_root}')

    router_cfg = RouterConfig(
        div_low=args.div_low,
        div_high=args.div_high,
        link_low=args.link_low,
        link_high=args.link_high,
        mi_thresh=args.mi_thresh,
    )
    print('[rl_train] building leak-free training event pool ...', flush=True)
    pool_by_kind = collect_leak_free_training_pool(
        train_sources=args.train_source,
        config_path=args.config,
        exclude_wells=args.exclude_wells,
        router_cfg=router_cfg,
        augment_divisions=not args.no_augment_divisions,
        seed=args.seed,
    )
    pool_counts = {
        k: dict(total=len(v), pos_override=sum(1 for it in v if it.get('needs_override')),
                neg_keep=sum(1 for it in v if not it.get('needs_override')))
        for k, v in pool_by_kind.items()
    }
    print(f'[rl_train] training pool counts: {pool_counts}', flush=True)

    schedule = sample_balanced_curriculum(pool_by_kind, n_episodes=args.episodes, seed=args.seed)
    sched_pos = sum(1 for it in schedule if it.get('needs_override'))
    print(f'[rl_train] curriculum episodes={len(schedule)} (pos_override={sched_pos}, '
          f'neg_keep={len(schedule) - sched_pos})', flush=True)

    if policy_override is not None:
        policy = policy_override
    else:
        print(f'[rl_train] loading base VLM + LoRA (r={args.lora_r}): {args.vlm_model} ...', flush=True)
        policy = TrainableVLMPolicy(
            model_name_or_path=args.vlm_model,
            lora_r=args.lora_r,
            lora_alpha=2 * args.lora_r,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )

    import torch
    trainable_params = [p for p in policy.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=float(args.lr), weight_decay=0.01)
    optimizer.zero_grad()

    out_root.mkdir(parents=True, exist_ok=False)
    lora_dir = out_root / 'lora_adapter'
    log_file = out_root / 'train_log.jsonl'

    ws_cache = {}
    def get_ws(item):
        key = (item['dataset'], item['well'])
        if key not in ws_cache:
            if len(ws_cache) >= 6:
                ws_cache.pop(next(iter(ws_cache)))
            ws_cache[key] = VideoWorkspace(item['data_root'], item['well'], item['well_run_dir'])
        return ws_cache[key]

    try:
        from tqdm import tqdm
        iterator = tqdm(enumerate(schedule, start=1), total=len(schedule), desc='[GRPO]', unit='ep', dynamic_ncols=True)
    except ImportError:
        iterator = enumerate(schedule, start=1)

    t_start = time.time()
    accum_count = 0
    opt_steps = 0
    flat_groups = 0
    recent_rewards, recent_gains, recent_timeouts, recent_tools = [], [], [], []

    with log_file.open('w', encoding='utf-8') as log_stream:
        for ep_idx, item in iterator:
            ws = get_ws(item)
            ev = item['event']
            well_gt = item['well_gt']

            rollouts = []
            rewards = []
            for _ in range(args.group_size):
                policy.start_rollout_recording()
                resolved, trace = run_event_loop(
                    workspace=ws,
                    event=ev,
                    backend=policy,
                    max_steps=args.max_steps,
                )
                turns = policy.pop_recorded_turns()
                sc = score_episode(
                    well_gt=well_gt,
                    event=ev,
                    resolved=resolved,
                    trace=trace,
                    tool_cost=args.tool_cost,
                    mismatch_penalty=args.mismatch_penalty,
                    timeout_penalty=args.timeout_penalty,
                    missed_override_penalty=args.missed_override_penalty,
                    false_div_penalty=args.false_div_penalty,
                )
                rollouts.append((turns, resolved, trace, sc))
                rewards.append(sc['total'])

                recent_rewards.append(sc['total'])
                recent_gains.append(sc['track_gain'])
                recent_timeouts.append(1.0 if sc.get('timed_out') else 0.0)
                recent_tools.append(float(sc.get('n_tools', 0)))

            advantages, is_flat = compute_grpo_advantages(rewards)
            ep_loss, ep_kl = 0.0, 0.0
            if is_flat:
                flat_groups += 1
            else:
                for (turns, _, _, _), adv in zip(rollouts, advantages):
                    l_val, kl_val = policy.accumulate_trajectory_gradients(
                        turns=turns,
                        advantage=adv,
                        group_size=args.group_size,
                        grad_accum=args.grad_accum,
                        kl_beta=args.kl_beta,
                    )
                    ep_loss += l_val
                    ep_kl += kl_val / max(1, args.group_size)
                accum_count += 1
                if accum_count >= args.grad_accum:
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                    optimizer.step()
                    optimizer.zero_grad()
                    accum_count = 0
                    opt_steps += 1

            win = 40
            r_mean = float(np.mean(recent_rewards[-win:]))
            g_mean = float(np.mean(recent_gains[-win:]))
            to_rate = 100.0 * float(np.mean(recent_timeouts[-win:]))
            tl_mean = float(np.mean(recent_tools[-win:]))
            if hasattr(iterator, 'set_postfix_str'):
                iterator.set_postfix_str(
                    f'R={r_mean:+.2f} gain={g_mean:+.2f} tools={tl_mean:.2f} to={to_rate:.0f}% step={opt_steps}',
                    refresh=False,
                )

            rec = dict(
                episode=ep_idx,
                dataset=item['dataset'],
                well=item['well'],
                event_id=ev['event_id'],
                kind=ev['kind'],
                rewards=[round(float(x), 4) for x in rewards],
                actions=[r[1]['action'] for r in rollouts],
                is_flat=bool(is_flat),
                loss=round(ep_loss, 5),
                kl=round(ep_kl, 5),
                opt_steps=opt_steps,
            )
            log_stream.write(json.dumps(rec) + '\n')
            log_stream.flush()

            if args.save_every and ep_idx % args.save_every == 0:
                policy.save_lora(out_root / f'lora_step_{ep_idx}')

    if accum_count > 0:
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        optimizer.step()
        optimizer.zero_grad()
        opt_steps += 1

    policy.save_lora(lora_dir)
    summary = dict(
        vlm_model=args.vlm_model,
        lora_r=args.lora_r,
        episodes=len(schedule),
        group_size=args.group_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        kl_beta=args.kl_beta,
        tool_cost=args.tool_cost,
        missed_override_penalty=args.missed_override_penalty,
        false_div_penalty=args.false_div_penalty,
        pool_counts=pool_counts,
        optimizer_steps=opt_steps,
        flat_groups=flat_groups,
        final_window_reward_mean=round(float(np.mean(recent_rewards[-40:])), 4) if recent_rewards else 0.0,
        final_window_track_gain=round(float(np.mean(recent_gains[-40:])), 4) if recent_gains else 0.0,
        final_window_timeout_pct=round(100.0 * float(np.mean(recent_timeouts[-40:])), 2) if recent_timeouts else 0.0,
        seconds=round(time.time() - t_start, 2),
        lora_adapter=str(lora_dir),
    )
    (out_root / 'train_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f'[rl_train] saved LoRA adapter to {lora_dir} ({summary["seconds"]}s, opt_steps={opt_steps})', flush=True)
    return 0


def build_parser():
    p = argparse.ArgumentParser(description='Prepare training tracks and run LoRA GRPO for agentic cell tracking.')
    sub = p.add_subparsers(dest='command', required=True)

    prep = sub.add_parser('prep-dnn', help='Track DynamicNuclearNet train60..train90 with existing ProGCT checkpoints')
    prep.add_argument('--checkpoints-dir', required=True, help='Folder with <prefix>_seed{0,1,2}.pt')
    prep.add_argument('--prefix', default='fold0', help='Checkpoint prefix (e.g. fold0 or final)')
    prep.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    prep.add_argument('--videos', nargs='*', default=None, help='Defaults to train60..train90')
    prep.add_argument('--cache-dir', default=None, help='Existing gnn_bayesian cache folder to reuse')
    prep.add_argument('--tta', action='store_true', default=True)
    prep.add_argument('--no-tta', dest='tta', action='store_false')
    prep.add_argument('--output-root', required=True)

    tr = sub.add_parser('train', help='Train a LoRA VLM policy via multi-turn tool-use GRPO')
    tr.add_argument('--config', default='config.json')
    tr.add_argument('--train-source', action='append', required=True,
                    help='<dataset>:<progct_run_dir>[:well1,well2,...] (repeatable)')
    tr.add_argument('--exclude-wells', nargs='*', default=[],
                    help='Wells to hold out from RL training (e.g. validation fold wells)')
    tr.add_argument('--output-root', required=True)

    tr.add_argument('--vlm-model', default='Qwen/Qwen2.5-VL-7B-Instruct')
    tr.add_argument('--device', default='auto')
    tr.add_argument('--lora-r', type=int, default=16)
    tr.add_argument('--episodes', type=int, default=240,
                    help='Number of multi-turn training events (each sampled group-size times)')
    tr.add_argument('--group-size', type=int, default=4, help='GRPO rollouts G per event')
    tr.add_argument('--grad-accum', type=int, default=4, help='Informative event groups per optimizer step')
    tr.add_argument('--max-steps', type=int, default=3)
    tr.add_argument('--max-new-tokens', type=int, default=192)
    tr.add_argument('--temperature', type=float, default=0.8)
    tr.add_argument('--lr', type=float, default=1e-5)
    tr.add_argument('--kl-beta', type=float, default=0.02)
    tr.add_argument('--tool-cost', type=float, default=0.05)
    tr.add_argument('--mismatch-penalty', type=float, default=0.35)
    tr.add_argument('--timeout-penalty', type=float, default=1.0)
    tr.add_argument('--missed-override-penalty', type=float, default=0.0,
                    help='Penalty on KEEP_PROGCT when a strictly better override exists (GRPO v3 recommends 1.5)')
    tr.add_argument('--false-div-penalty', type=float, default=3.5,
                    help='Penalty magnitude for a false division (GRPO v3 recommends 2.5)')
    tr.add_argument('--no-augment-divisions', action='store_true')
    tr.add_argument('--save-every', type=int, default=0)
    tr.add_argument('--seed', type=int, default=0)

    tr.add_argument('--div-low', type=float, default=RouterConfig.div_low)
    tr.add_argument('--div-high', type=float, default=RouterConfig.div_high)
    tr.add_argument('--link-low', type=float, default=RouterConfig.link_low)
    tr.add_argument('--link-high', type=float, default=RouterConfig.link_high)
    tr.add_argument('--mi-thresh', type=float, default=RouterConfig.mi_thresh)
    return p


def main(argv=None, policy_override=None):
    args = build_parser().parse_args(argv)
    if args.command == 'prep-dnn':
        return run_prep_dnn(args)
    return run_grpo_train(args, policy_override=policy_override)


if __name__ == '__main__':
    raise SystemExit(main())
