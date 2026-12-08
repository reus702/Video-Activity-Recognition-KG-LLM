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
        "evaluate-telemetry": ("evaluate_telemetry_main",),
        "evaluate-llm": ("evaluate_llm_main",),
    },
    "baxter": {
        "prepare-pilot": ("prepare_pilot_main",),
        "compare-windows": ("compare_windows_main",),
        "prepare-media": ("prepare_media_main",),
        "detect-objects": ("detect_objects_main",),
        "compare-transfer": ("compare_transfer_main",),
        "evaluate-ablation": ("evaluate_ablation_main",),
        "train-visual-cues": ("train_visual_cues_main",),
        "train-temporal-cues": ("train_temporal_cues_main",),
        "check-visual-cue-motion": ("check_visual_cue_motion_main",),
        "evaluate-baxter-llm": ("evaluate_llm_main",),
        "evaluate-baxter-audio": ("evaluate_baxter_audio_main",),
    },
}
