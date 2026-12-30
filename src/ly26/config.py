"""Declarative YAML experiment config loader with recursive inheritance and validation."""

from __future__ import annotations

import copy
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

KNOWN_KEYS = {
    "run_name",
    "task",
    "num_masks",
    "init_ckpt",
    "init_use_raw",
    "map_o365_head",
    "seg_weight",
    "seg_dice_weight",
    "seg_roi_weight",
    "seg_roi_edge_weight",
    "roi_mask_sz",
    "roi_mask_expand",
    "proto_fusion",
    "proto_ch",
    "proto_block",
    "mask_ch",
    "mask_tower_type",
    "box_to_mask",
    "sem_aux",
    "sem_aux_weight",
    "mask_iou",
    "mask_iou_weight",
    "mask_iou_alpha",
    "mask_prior_weight",
    "soft_masks",
    "seg_probe_epochs",
    "eval_max_masks",
    "num_keypoints",
    "kpt_ch",
    "kpt_blocks",
    "kpt_tower_type",
    "box_to_kpt",
    "pose_oks_iou",
    "pose_uncert_loss",
    "pose_p45_only",
    "pose_dcc",
    "pose_dcc_in_ch",
    "pose_dcc_feat_ch",
    "pose_dcc_bins",
    "pose_hm_aux",
    "kpt_weight",
    "kobj_weight",
    "pose_mle_weight",
    "pose_dcc_oks_weight",
    "pose_hm_aux_weight",
    "pose_proxy_switch_frac",
    "pose_oks_iou_weight",
    "pose_oks_alpha",
    "pose_tal_weight",
    "pose_cls_oks_weight",
    "pose_probe_epochs",
    "pose_bg_ratio",
    "pose_degrees",
    "obb_angle_ch",
    "obb_angle_tower_type",
    "box_to_angle",
    "obb_iou",
    "obb_iou_weight",
    "obb_iou_neg_weight",
    "obb_iou_alpha",
    "obb_ltrb_l1_weight",
    "obb_probe_epochs",
    "obb_degrees",
    "obb_vflip_prob",
    "obb_rot90_prob",
    "obb_angle_cos4_weight",
    "obb_copy_paste",
    "obb_rawfull_mult",
    "obb_rare_mult",
    "obb_min_side",
    "obb_min_long_side",
    "eval_max_det",
    "num_classes",
    "size",
    "backbone",
    "backbone_ckpt",
    "no_input_norm",
    "p2_fusion",
    "p2_bridge",
    "head_type",
    "head_act",
    "dense_p45_cls",
    "head_cls_widths",
    "head_box_widths",
    "head_p3_dw_k",
    "neck_type",
    "neck_act",
    "neck_depth",
    "neck_stage_depths",
    "neck_channels",
    "csp_shortcut",
    "neck_up4_mode",
    "p5_context",
    "dense_p45",
    "pan5_hidden",
    "neck_down",
    "sppf_shortcut",
    "pan_p5_context",
    "p4_attn_depth",
    "p5_attn_depth",
    "signed_ltrb",
    "strip_lab",
    "lab_anneal_epochs",
    "teacher_ckpt",
    "distill_weight",
    "distill_temp",
    "distill_box_weight",
    "no_freeze_stem",
    "fast_stem",
    "fast_stem_act",
    "fast_stem_mid_ch",
    "fast_stem_refine",
    "backbone_trim_s2",
    "stem_distill_steps",
    "freeze_backbone_epochs",
    "drop_path",
    "neck_drop_path",
    "multi_scale",
    "dataset",
    "data_dir",
    "imgsz",
    "epochs",
    "batch",
    "grad_accum",
    "workers",
    "prefetch",
    "channels_last",
    "compile",
    "optimizer",
    "momentum",
    "nesterov",
    "lr",
    "lr_schedule",
    "wsd_decay_epochs",
    "lr_backbone_mult",
    "backbone_stage_mults",
    "lr_neck_mult",
    "lr_head_trunk_mult",
    "l2sp_weight",
    "cls_probe_epochs",
    "neck_freeze_epochs",
    "neck_warmup_epochs",
    "neck_warmup_start",
    "weight_decay",
    "warmup_epochs",
    "ema_decay",
    "mosaic_prob",
    "mixup_prob",
    "scale_jitter",
    "scale_min",
    "scale_max",
    "clean_scale_jitter",
    "box_weight",
    "cls_weight",
    "cls_loss",
    "vfl_alpha",
    "vfl_gamma",
    "l1_weight",
    "small_p3_conflict",
    "multi_label",
    "small_box_boost",
    "nwd_weight",
    "tal_alpha",
    "tal_beta",
    "copy_paste",
    "small_cp_priority",
    "close_mosaic",
    "close_hsv",
    "no_aug_epochs",
    "no_aug_disable_hflip",
    "mosaic_stage2_epochs",
    "mosaic_stage2_prob",
    "keep_multiscale_after_close",
    "lr_min_ratio",
    "eval_interval",
    "eval_every_mosaic_off",
    "eval_every_steps",
    "save_step_ckpts",
    "stop_after_epoch",
    "eval_ema",
    "eval_iou_thresh",
    "precise_bn",
    "sync_interval",
    "seed",
    "hf_repo",
    "output_dir",
    "resume",
    "no_ddp_bf16_comm",
    "min_map50_epoch5",
}

BOOL_FLAGS = {
    "nesterov": "--nesterov",
    "p2_fusion": "--p2-fusion",
    "csp_shortcut": "--csp-shortcut",
    "sppf_shortcut": "--sppf-shortcut",
    "signed_ltrb": "--signed-ltrb",
    "dense_p45": "--dense-p45",
    "dense_p45_cls": "--dense-p45-cls",
    "strip_lab": "--strip-lab",
    "no_freeze_stem": "--no-freeze-stem",
    "fast_stem": "--fast-stem",
    "fast_stem_refine": "--fast-stem-refine",
    "no_input_norm": "--no-input-norm",
    "channels_last": "--channels-last",
    "eval_ema": "--eval-ema",
    "eval_every_mosaic_off": "--eval-every-mosaic-off",
    "save_step_ckpts": "--save-step-ckpts",
    "no_ddp_bf16_comm": "--no-ddp-bf16-comm",
    "soft_masks": "--soft-masks",
    "init_use_raw": "--init-use-raw",
    "box_to_mask": "--box-to-mask",
    "sem_aux": "--sem-aux",
    "mask_iou": "--mask-iou",
    "box_to_kpt": "--box-to-kpt",
    "pose_oks_iou": "--pose-oks-iou",
    "pose_p45_only": "--pose-p45-only",
    "pose_dcc": "--pose-dcc",
    "pose_hm_aux": "--pose-hm-aux",
    "box_to_angle": "--box-to-angle",
    "obb_iou": "--obb-iou",
    "no_aug_disable_hflip": "--no-aug-disable-hflip",
    "keep_multiscale_after_close": "--keep-multiscale-after-close",
    "small_p3_conflict": "--small-p3-conflict",
    "multi_label": "--multi-label",
    "small_cp_priority": "--small-cp-priority",
    "map_o365_head": "--map-o365-head",
}

VALUE_FLAGS = {
    "task": "--task",
    "num_masks": "--num-masks",
    "init_ckpt": "--init-ckpt",
    "seg_weight": "--seg-weight",
    "seg_dice_weight": "--seg-dice-weight",
    "seg_roi_weight": "--seg-roi-weight",
    "seg_roi_edge_weight": "--seg-roi-edge-weight",
    "roi_mask_sz": "--roi-mask-sz",
    "roi_mask_expand": "--roi-mask-expand",
    "proto_fusion": "--proto-fusion",
    "proto_ch": "--proto-ch",
    "proto_block": "--proto-block",
    "mask_ch": "--mask-ch",
    "mask_tower_type": "--mask-tower-type",
    "sem_aux_weight": "--sem-aux-weight",
    "mask_iou_weight": "--mask-iou-weight",
    "mask_iou_alpha": "--mask-iou-alpha",
    "mask_prior_weight": "--mask-prior-weight",
    "seg_probe_epochs": "--seg-probe-epochs",
    "eval_max_masks": "--eval-max-masks",
    "num_keypoints": "--num-keypoints",
    "kpt_ch": "--kpt-ch",
    "kpt_blocks": "--kpt-blocks",
    "kpt_tower_type": "--kpt-tower-type",
    "pose_uncert_loss": "--pose-uncert-loss",
    "pose_dcc_in_ch": "--pose-dcc-in-ch",
    "pose_dcc_feat_ch": "--pose-dcc-feat-ch",
    "pose_dcc_bins": "--pose-dcc-bins",
    "kpt_weight": "--kpt-weight",
    "kobj_weight": "--kobj-weight",
    "pose_mle_weight": "--pose-mle-weight",
    "pose_dcc_oks_weight": "--pose-dcc-oks-weight",
    "pose_hm_aux_weight": "--pose-hm-aux-weight",
    "pose_proxy_switch_frac": "--pose-proxy-switch-frac",
    "pose_oks_iou_weight": "--pose-oks-iou-weight",
    "pose_oks_alpha": "--pose-oks-alpha",
    "pose_tal_weight": "--pose-tal-weight",
    "pose_cls_oks_weight": "--pose-cls-oks-weight",
    "pose_probe_epochs": "--pose-probe-epochs",
    "pose_bg_ratio": "--pose-bg-ratio",
    "pose_degrees": "--pose-degrees",
    "obb_angle_ch": "--obb-angle-ch",
    "obb_angle_tower_type": "--obb-angle-tower-type",
    "obb_iou_weight": "--obb-iou-weight",
    "obb_iou_neg_weight": "--obb-iou-neg-weight",
    "obb_iou_alpha": "--obb-iou-alpha",
    "obb_ltrb_l1_weight": "--obb-ltrb-l1-weight",
    "obb_probe_epochs": "--obb-probe-epochs",
    "obb_degrees": "--obb-degrees",
    "obb_vflip_prob": "--obb-vflip-prob",
    "obb_rot90_prob": "--obb-rot90-prob",
    "obb_angle_cos4_weight": "--obb-angle-cos4-weight",
    "obb_copy_paste": "--obb-copy-paste",
    "obb_rawfull_mult": "--obb-rawfull-mult",
    "obb_rare_mult": "--obb-rare-mult",
    "obb_min_side": "--obb-min-side",
    "obb_min_long_side": "--obb-min-long-side",
    "eval_max_det": "--eval-max-det",
    "num_classes": "--num-classes",
    "size": "--size",
    "backbone": "--backbone",
    "backbone_ckpt": "--backbone-ckpt",
    "fast_stem_act": "--fast-stem-act",
    "fast_stem_mid_ch": "--fast-stem-mid-ch",
    "backbone_trim_s2": "--backbone-trim-s2",
    "stem_distill_steps": "--stem-distill-steps",
    "p2_bridge": "--p2-bridge",
    "head_type": "--head-type",
    "head_act": "--head-act",
    "head_cls_widths": "--head-cls-widths",
    "head_box_widths": "--head-box-widths",
    "head_p3_dw_k": "--head-p3-dw-k",
    "neck_type": "--neck-type",
    "neck_act": "--neck-act",
    "neck_depth": "--neck-depth",
    "neck_stage_depths": "--neck-stage-depths",
    "neck_channels": "--neck-channels",
    "neck_up4_mode": "--neck-up4-mode",
    "p5_context": "--p5-context",
    "pan5_hidden": "--pan5-hidden",
    "neck_down": "--neck-down",
    "pan_p5_context": "--pan-p5-context",
    "p4_attn_depth": "--p4-attn-depth",
    "p5_attn_depth": "--p5-attn-depth",
    "lab_anneal_epochs": "--lab-anneal-epochs",
    "teacher_ckpt": "--teacher-ckpt",
    "distill_weight": "--distill-weight",
    "distill_temp": "--distill-temp",
    "distill_box_weight": "--distill-box-weight",
    "drop_path": "--drop-path",
    "neck_drop_path": "--neck-drop-path",
    "multi_scale": "--multi-scale",
    "dataset": "--dataset",
    "data_dir": "--data-dir",
    "imgsz": "--imgsz",
    "epochs": "--epochs",
    "batch": "--batch",
    "grad_accum": "--grad-accum",
    "workers": "--workers",
    "prefetch": "--prefetch",
    "compile": "--compile",
    "optimizer": "--optimizer",
    "momentum": "--momentum",
    "lr": "--lr",
    "lr_schedule": "--lr-schedule",
    "wsd_decay_epochs": "--wsd-decay-epochs",
    "lr_backbone_mult": "--lr-backbone-mult",
    "backbone_stage_mults": "--backbone-stage-mults",
    "lr_neck_mult": "--lr-neck-mult",
    "lr_head_trunk_mult": "--lr-head-trunk-mult",
    "l2sp_weight": "--l2sp-weight",
    "cls_probe_epochs": "--cls-probe-epochs",
    "neck_freeze_epochs": "--neck-freeze-epochs",
    "neck_warmup_epochs": "--neck-warmup-epochs",
    "neck_warmup_start": "--neck-warmup-start",
    "freeze_backbone_epochs": "--freeze-backbone-epochs",
    "weight_decay": "--weight-decay",
    "warmup_epochs": "--warmup-epochs",
    "ema_decay": "--ema-decay",
    "mosaic_prob": "--mosaic-prob",
    "mixup_prob": "--mixup-prob",
    "scale_jitter": "--scale-jitter",
    "scale_min": "--scale-min",
    "scale_max": "--scale-max",
    "clean_scale_jitter": "--clean-scale-jitter",
    "box_weight": "--box-weight",
    "cls_weight": "--cls-weight",
    "cls_loss": "--cls-loss",
    "vfl_alpha": "--vfl-alpha",
    "vfl_gamma": "--vfl-gamma",
    "l1_weight": "--l1-weight",
    "small_box_boost": "--small-box-boost",
    "nwd_weight": "--nwd-weight",
    "tal_alpha": "--tal-alpha",
    "tal_beta": "--tal-beta",
    "copy_paste": "--copy-paste",
    "close_mosaic": "--close-mosaic",
    "close_hsv": "--close-hsv",
    "no_aug_epochs": "--no-aug-epochs",
    "mosaic_stage2_epochs": "--mosaic-stage2-epochs",
    "mosaic_stage2_prob": "--mosaic-stage2-prob",
    "lr_min_ratio": "--lr-min-ratio",
    "eval_interval": "--eval-interval",
    "eval_every_steps": "--eval-every-steps",
    "stop_after_epoch": "--stop-after-epoch",
    "eval_iou_thresh": "--eval-iou-thresh",
    "precise_bn": "--precise-bn",
    "sync_interval": "--sync-interval",
    "seed": "--seed",
    "hf_repo": "--hf-repo",
    "output_dir": "--output-dir",
    "run_name": "--run-name",
    "resume": "--resume",
    "min_map50_epoch5": "--min-map50-epoch5",
}


def _coerce_value(raw: str) -> Any:
    low = raw.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw


def _load_recursive(path: Path, seen: set[Path]) -> dict[str, Any]:
    resolved = path.resolve()
    if resolved in seen:
        raise ValueError(f"Circular config extends detected at {resolved}")
    seen.add(resolved)
    data = yaml.safe_load(resolved.read_text()) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config {resolved} must be a YAML mapping")

    merged: dict[str, Any] = {}
    extends = data.pop("extends", [])
    if isinstance(extends, str):
        extends = [extends]
    for rel in extends:
        parent = (resolved.parent / rel).resolve()
        merged.update(_load_recursive(parent, seen))
    merged.update(data)
    return merged


def read_config(path: Path | str) -> dict[str, Any]:
    """The settings of a config file and its parents, not checked."""
    return _load_recursive(Path(path), set())


def load_config(path: Path | str, overrides: list[str] | None = None) -> dict[str, Any]:
    cfg = read_config(path)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must be key=value, got: {item!r}")
        k, v = item.split("=", 1)
        k = k.strip()
        cfg[k] = _coerce_value(v.strip())

    unknown = sorted(set(cfg) - KNOWN_KEYS)
    if unknown:
        raise ValueError(f"Unknown config keys in {path}: {unknown}")
    if not cfg.get("run_name"):
        cfg["run_name"] = Path(path).stem
    return cfg


def config_to_cli_args(cfg: dict[str, Any]) -> list[str]:
    argv: list[str] = []
    for k, flag in VALUE_FLAGS.items():
        if k not in cfg:
            continue
        val = cfg[k]
        if val is None or val == "":
            continue
        argv.extend([flag, str(val)])
    for k, flag in BOOL_FLAGS.items():
        if bool(cfg.get(k, False)):
            argv.append(flag)
    return argv


def get_git_sha(repo_root: Path | None = None) -> str:
    try:
        cwd = str(repo_root or Path(__file__).resolve().parent.parent)
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=cwd, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def write_manifest(out_dir: Path, cfg: dict[str, Any], extra: dict[str, Any] | None = None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": get_git_sha(),
        "config": copy.deepcopy(cfg),
    }
    if extra:
        manifest.update(extra)
    path = out_dir / "run_manifest.json"
    tmp = out_dir / "run_manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    tmp.replace(path)
    return path
