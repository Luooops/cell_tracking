"""
agentic_tracking
================
System-1 / System-2 cell tracking built on top of ProGCT (models/gnn_bayesian, unchanged): ProGCT scores the full
video and flags the small fraction of uncertain local events; a visual tool-use agent inspects only those events with
multi-frame crops, local graph context and on-demand ROI re-segmentation, trained with verifiable tracking rewards.

Planned modules:
    router.py    dataset-agnostic uncertainty routing from ProGCT outputs (hesitant divisions, uncertain links,
                 internal track terminations) into self-contained local events
    tools.py     visual and graph tools callable by the agent (multi-frame crop rendering, predecessor/competitor
                 lookup, on-demand ROI re-segmentation)
    agent.py     step-bounded tool-use loop backed by a local open-weight vision-language model
    merge.py     conflict-free integration of agent decisions back into global tracking outputs
                 (instance_tracks.csv, lineage.json, tool_trace.jsonl)
    rl_train.py  reinforcement learning with verifiable rewards (local AOGM / division gain minus tool-call cost)
    run.py       CLI entry point for routing, inference, re-evaluation and RL training on the server
"""
