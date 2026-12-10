"""
agentic_tracking
================
System-1 / System-2 cell tracking built on top of ProGCT (models/gnn_bayesian, unchanged): ProGCT scores the full
video and flags the small fraction of uncertain local events; a visual tool-use agent inspects only those events with
multi-frame crops, local graph context and on-demand ROI re-segmentation, trained with verifiable tracking rewards.

Implemented modules (Step 1-3):
    router.py    dataset-agnostic uncertainty routing from ProGCT outputs (hesitant divisions, uncertain links,
                 internal track terminations with orphan starts) into self-contained local events
    tools.py     fast NumPy/PIL multi-frame crop rendering, predecessor/competitor lookup, and on-demand ROI
                 re-segmentation tools
    agent.py     step-bounded tool-use loop backed by a local open-weight vision-language model (+ optional LoRA) or
                 heuristic baseline
    merge.py     conflict-free DAG integration of agent decisions back into global tracking outputs
                 (instance_tracks.csv, lineage.json, edges.npz, merge_report.json)
    reward.py    verifiable local CTC AOGM / division rewards, tool-mismatch & timeout penalties, and domain-hesitation
                 boundary event construction
    rl_train.py  leak-free training data preparation (prep-dnn) and multi-turn tool-use LoRA GRPO trainer
    run.py       CLI entry point for routing, tool-use inference and global merge
"""
