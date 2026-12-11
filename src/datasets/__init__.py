"""Dataset command registry. Each dataset supplies its own CLI handlers."""

DATASETS = {
    "reassemble": {
        "prepare-visual": ("prepare_visual_main",),
        "prepare-reassemble": ("prepare_reassemble_main",),
        "prepare-rgb": ("prepare_rgb_main",),
        "prepare-experiment": ("experiment_main", "prepare-experiment"),
        "evaluate-experiment": ("experiment_main", "evaluate-experiment"),
        "train-visual": ("train_visual_main",),
        "prepare-phases": ("phases_main", "prepare-phases"),
        "train-phases": ("phases_main", "train-phases"),
        "evaluate-hybrid-phases": ("phases_main", "evaluate-hybrid-phases"),
        "evaluate-whole-clips": ("evaluate_whole_clips_main",),
        "evaluate-llm": ("evaluate_llm_main",),
    },
    "baxter": {
        "prepare-pilot": ("prepare_pilot_main",),
        "prepare-media": ("prepare_media_main",),
        "compare-transfer": ("compare_transfer_main",),
        "evaluate-sensors": ("evaluate_sensors_main",),
        "train-visual-cues": ("train_visual_cues_main",),
        "check-visual-cue-motion": ("check_visual_cue_motion_main",),
        "evaluate-baxter-llm": ("evaluate_llm_main",),
        "evaluate-baxter-audio": ("evaluate_baxter_audio_main",),
    },
    "atlas_dione": {
        "evaluate-rgb": ("evaluate_rgb_main",),
        "compare-prototypes": ("compare_prototypes_main",),
        "train-tip-head": ("train_tip_head_main",),
        "train-action-head": ("train_action_head_main",),
        "replay-without-overlap": ("replay_without_overlap_main",),
        "evaluate-llm": ("evaluate_llm_main",),
        "compare-sequence-rules": ("compare_sequence_rules_main",),
        "train-tools": ("train_tools_main",),
    },
}
