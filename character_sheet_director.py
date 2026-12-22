import hashlib
import json
import random

import torch

import comfy.model_management
import comfy.samplers
import comfy.utils
import folder_paths
import nodes as comfy_nodes
from comfy_execution.graph import ExecutionBlocker

POSE_NAMES = ["01_portrait", "02_front", "03_left_profile", "04_right_profile", "05_back"]
POSE_LABELS = ["Portrait (close-up)", "Front", "Left profile", "Right profile", "Back"]
DEFAULT_SEEDS = [41001, 41002, 41003, 41004, 41005]

REFERENCE_GUIDE_SIZE = (1670, 942)
GUIDE_CROPS = {
    "01_portrait":      dict(x=0,    y=0, width=508, height=942),
    "02_front":         dict(x=508,  y=0, width=307, height=942),
    "04_right_profile": dict(x=815,  y=0, width=237, height=942),
    "03_left_profile":  dict(x=1052, y=0, width=267, height=942),
    "05_back":          dict(x=1319, y=0, width=351, height=942),
}

TARGET_SIZE = {
    "01_portrait": (544, 976),
    "02_front": (544, 1784),
    "03_left_profile": (416, 1784),
    "04_right_profile": (416, 1784),
    "05_back": (544, 1784),
}

ALIGN_GUIDE_KW = dict(width=544, height=1784, figure_height=1584, bottom_margin=100, threshold=0.1)
ALIGN_BODY_KW = dict(width=704, height=2304, figure_height=2048, bottom_margin=128, threshold=0.1)
PORTRAIT_FINAL_SIZE = (1280, 2304)

OUTPUT_SIZE_PRESETS = {
    "4096x2304 (Standard - default)": 1.0,
    "3072x1728 (Medium)": 0.75,
    "2048x1152 (Small)": 0.5,
    "1536x864 (Extra Small)": 0.375,
}

NEGATIVE_TEXT = (
    "gray mannequin skin, gray plastic, sculpture, plastic mannequin, extra people, "
    "duplicate figure, merged figures, extra limbs, cropped head, cropped feet, cut off frame, "
    "touching image border, edge clipping, off-center, clipped clothing, missing garment layers, "
    "altered outfit, mismatched clothes, text, watermark, signature, blurry, low quality, "
    "blurry edges, soft edges, color bleeding, feathering, shadows on background, dirty "
    "background, dark backdrop, hand on the face, fingers on the head, fingers close to face, "
    "hands covering face, hands touching, hands on chest, bent elbows, crossed arms, folded "
    "arms, arms crossed over chest"
)

POSE_EXTRA_NEGATIVE = {
    "05_back": (
        "front zip, front buttons, front collar, low neckline, cleavage, visible chest, "
        "front closure, front pockets, front of garment"
    ),
}

POSE_REF_BOOST_MULTIPLIER = {
    "05_back": 0.5,
}

POSE_PROMPTS = {
    "01_portrait": (
        "Use image 1 for the body orientation and crop. Then replace image with the exact "
        "person on image 2. Retain ALL clothing, facial features and hair. Final image should "
        "be on white backgrounds with arms by the side, zoomed in to head and shoulders with "
        "shoulders straight ahead."
    ),
    "02_front": (
        "Use image 1 for the body orientation and crop. Then replace image with the exact "
        "person on image 2. Retain ALL clothing, facial features and hair. Final image should "
        "be on white backgrounds with arms by the side, full body visible from head to toe, "
        "standing straight facing forward."
    ),
    "03_left_profile": (
        "Use image 1 for the body orientation and crop. Then replace image with the exact "
        "person on image 2. Retain ALL clothing, facial features and hair. Final image should "
        "be on white backgrounds with arms by the side, full body visible from head to toe, "
        "body turned to show a side profile facing left."
    ),
    "04_right_profile": (
        "Use image 1 for the body orientation and crop. Then replace image with the exact "
        "person on image 2. Retain ALL clothing, facial features and hair. Final image should "
        "be on white backgrounds with arms by the side, full body visible from head to toe, "
        "body turned to show a side profile facing right."
    ),
    "05_back": (
        "Use image 1 for the body orientation and crop. Then replace image with the rear view "
        "of the person on image 2. Keep the same hair, outfit colour and fabric, but show a "
        "plausible back of the garment - if the front has a zip, buttons, collar or print, do "
        "not repeat them on the back. Final image should be on white backgrounds with arms by "
        "the side, full body visible from head to toe, back of the body facing the camera."
    ),
}

RMBG_KW = dict(
    model="RMBG-2.0", sensitivity=1.0, process_res=1024, mask_blur=0, mask_offset=0,
    invert_output=False, refine_foreground=False, background="Color", background_color="#ffffff",
)

DEFAULT_PROMPTS = [POSE_PROMPTS[name] for name in POSE_NAMES]
DEFAULT_STATE = {
    "seeds": list(DEFAULT_SEEDS), "confirmed": [False] * 5, "action": None,
    "prompts": list(DEFAULT_PROMPTS),
}

FACE_DETAIL_DETECTOR_MODELS = {
    "face": "bbox/face_yolov8m.pt",
    "hand": "bbox/hand_yolov8s.pt",
    "person": "segm/person_yolov8m-seg.pt",
}
FACE_DETAIL_STEPS = 4
FACE_DETAIL_BBOX_KW = dict(threshold=0.50, dilation=10, crop_factor=2.0, drop_size=10, labels="all")
FACE_DETAIL_DETAILER_KW = dict(guide_size=1536.0, guide_size_for=False, max_size=1536.0, noise_mask_feather=10)
FACE_DETAIL_PASTE_KW = dict(feather=10, alpha=255)

_MODEL_CACHE = {"key": None}
_DETECTOR_CACHE = {"key": None}
_SESSIONS = {}


def _node(name):
    cls = comfy_nodes.NODE_CLASS_MAPPINGS.get(name)
    if cls is None:
        raise RuntimeError(
            f"[MuseCharacterSheetDirector] Required node '{name}' is not registered. "
            f"Check that its custom_nodes package is installed and loaded."
        )
    return cls()


def _tensor_hash(t):
    arr = t.detach().to("cpu", torch.float32).contiguous().numpy()
    return hashlib.sha1(arr.tobytes()).hexdigest()


def _signature(guide_image, character_image, unet_name, identity_lora, filter_bypass_lora,
               clip_name, vae_name, ref_boost, ref_boost_a, steps, cfg,
               face_detail, face_detail_type, face_detail_sampler, face_detail_scheduler, face_detail_denoise,
               model_override=None, clip_override=None, vae_override=None):
    payload = [
        _tensor_hash(guide_image), _tensor_hash(character_image),
        unet_name, identity_lora, filter_bypass_lora, clip_name, vae_name,
        round(float(ref_boost), 4), round(float(ref_boost_a), 4), int(steps), round(float(cfg), 4),
        bool(face_detail), face_detail_type, face_detail_sampler, face_detail_scheduler,
        round(float(face_detail_denoise), 4),
        model_override is not None, clip_override is not None, vae_override is not None,
    ]
    return hashlib.sha1(json.dumps(payload).encode("utf-8")).hexdigest()


def _get_models(unet_name, identity_lora, filter_bypass_lora, clip_name, vae_name,
                 model_override=None, clip_override=None, vae_override=None):
    key = (
        unet_name, identity_lora, filter_bypass_lora, clip_name, vae_name,
        id(model_override) if model_override is not None else None,
        id(clip_override) if clip_override is not None else None,
        id(vae_override) if vae_override is not None else None,
    )
    if _MODEL_CACHE.get("key") == key:
        return _MODEL_CACHE

    print(f"[MuseCharacterSheetDirector] loading models: {key}", flush=True)
    if model_override is not None:
        model = model_override
    else:
        model = _node("UNETLoader").load_unet(unet_name, "default")[0]
        model = _node("LoraLoaderModelOnly").load_lora_model_only(model, identity_lora, 1.0)[0]
        model = _node("LoraLoaderModelOnly").load_lora_model_only(model, filter_bypass_lora, 1.0)[0]
    clip = clip_override if clip_override is not None else _node("CLIPLoader").load_clip(clip_name, "krea2", "default")[0]
    vae = vae_override if vae_override is not None else _node("VAELoader").load_vae(vae_name)[0]
    neg_cond = _node("CLIPTextEncode").encode(clip, NEGATIVE_TEXT)[0]

    _MODEL_CACHE.clear()
    _MODEL_CACHE.update({
        "key": key, "model": model, "clip": clip, "vae": vae, "neg_cond": neg_cond,
        "extra_neg_cond": {},
    })
    return _MODEL_CACHE


def _get_neg_cond(models, pose_name):
    extra = POSE_EXTRA_NEGATIVE.get(pose_name)
    if not extra:
        return models["neg_cond"]
    cache = models["extra_neg_cond"]
    if pose_name not in cache:
        cache[pose_name] = _node("CLIPTextEncode").encode(models["clip"], NEGATIVE_TEXT + ", " + extra)[0]
    return cache[pose_name]


def _get_detector(detector_type):
    model_name = FACE_DETAIL_DETECTOR_MODELS[detector_type]
    if _DETECTOR_CACHE.get("key") == model_name:
        return _DETECTOR_CACHE
    print(f"[MuseCharacterSheetDirector] loading detector: {model_name}", flush=True)
    bbox_detector, _segm_detector = _node("UltralyticsDetectorProvider").doit(model_name)
    _DETECTOR_CACHE.clear()
    _DETECTOR_CACHE.update({"key": model_name, "bbox_detector": bbox_detector})
    return _DETECTOR_CACHE


def _scaled_crop(pose_name, guide_image):
    ref_w, ref_h = REFERENCE_GUIDE_SIZE
    actual_h, actual_w = guide_image.shape[1], guide_image.shape[2]
    sx, sy = actual_w / ref_w, actual_h / ref_h
    rect = GUIDE_CROPS[pose_name]
    x = int(round(rect["x"] * sx))
    y = int(round(rect["y"] * sy))
    w = int(round(rect["width"] * sx))
    h = int(round(rect["height"] * sy))
    x = max(0, min(x, actual_w - 1))
    y = max(0, min(y, actual_h - 1))
    w = max(1, min(w, actual_w - x))
    h = max(1, min(h, actual_h - y))
    return x, y, w, h


def _crop(image, x, y, w, h):
    return image[:, y:y + h, x:x + w, :]


def _ensure_rgb(image):
    return image[..., :3] if image.shape[-1] > 3 else image


def _resize(image, width, height, method="lanczos"):
    samples = image.movedim(-1, 1)
    samples = comfy.utils.common_upscale(samples, width, height, method, "disabled")
    return samples.movedim(1, -1)


def _face_detail(image, nag_model, positive, negative, models, seed, cfg,
                  face_detail_type, face_detail_sampler, face_detail_scheduler, face_detail_denoise):
    detector = _get_detector(face_detail_type)
    print(f"[MuseCharacterSheetDirector] >>> face-detail pass START (detect={face_detail_type}, "
          f"sampler={face_detail_sampler}, scheduler={face_detail_scheduler}, "
          f"denoise={face_detail_denoise}, steps={FACE_DETAIL_STEPS})", flush=True)
    raw_segs = _node("BboxDetectorSEGS").doit(
        bbox_detector=detector["bbox_detector"], image=image, **FACE_DETAIL_BBOX_KW,
    )[0]
    largest_seg, _ = _node("ImpactSEGSOrderedFilter").doit(
        segs=raw_segs, target="area(=w*h)", order=True, take_start=0, take_count=1,
    )
    found = len(largest_seg[1]) > 0
    if not found:
        print("[MuseCharacterSheetDirector] <<< face-detail pass END - NO region detected, image unchanged", flush=True)
        return image
    basic_pipe = _node("ToBasicPipe").doit(
        model=nag_model, clip=models["clip"], vae=models["vae"], positive=positive, negative=negative,
    )[0]
    refined_segs, _ = _node("SEGSDetailer").doit(
        image=image, segs=largest_seg, seed=int(seed), steps=FACE_DETAIL_STEPS, cfg=float(cfg),
        sampler_name=face_detail_sampler, scheduler=face_detail_scheduler, denoise=float(face_detail_denoise),
        noise_mask=True, force_inpaint=True, basic_pipe=basic_pipe, refiner_ratio=0.2, batch_size=1, cycle=1,
        **FACE_DETAIL_DETAILER_KW,
    )
    result_image = _node("SEGSPaste").doit(image=image, segs=refined_segs, **FACE_DETAIL_PASTE_KW)[0]
    print("[MuseCharacterSheetDirector] <<< face-detail pass END - region found and refined", flush=True)
    return result_image


def _generate_pose(pose_idx, guide_image, character_image, char_latent, models, seed, prompt,
                    ref_boost, ref_boost_a, steps, cfg,
                    face_detail, face_detail_type, face_detail_sampler, face_detail_scheduler, face_detail_denoise):
    pose_name = POSE_NAMES[pose_idx]
    x, y, w, h = _scaled_crop(pose_name, guide_image)
    guide_crop = _crop(guide_image, x, y, w, h)

    target_w, target_h = TARGET_SIZE[pose_name]
    if pose_idx == 0:
        guide_for_gen = guide_crop
    else:
        guide_for_gen = _node("MuseSheetAlignFigure").align(image=guide_crop, mask=None, **ALIGN_GUIDE_KW)[0]

    target_latent = _node("EmptyLatentImage").generate(width=target_w, height=target_h, batch_size=1)[0]
    guide_latent = _node("VAEEncode").encode(vae=models["vae"], pixels=guide_for_gen)[0]

    pose_ref_boost = float(ref_boost) * POSE_REF_BOOST_MULTIPLIER.get(pose_name, 1.0)

    nag_model = _node("Krea2EditNormalizedAttentionGuidance").patch(
        model=models["model"], nag_negative=_get_neg_cond(models, pose_name), source_latent=guide_latent,
        phi=4.0, tau=2.5, alpha=0.25, sigma_start=1000.0, sigma_end=0.0,
        source_latent_b=char_latent, ref_boost=pose_ref_boost, ref_boost_a=float(ref_boost_a),
        fit_mode="fit", ref_boost_mask=None, vae=models["vae"],
        source_image=guide_for_gen, source_image_b=character_image, target_latent=target_latent,
    )[0]
    positive = _node("Krea2EditGroundedEncode").encode(
        clip=models["clip"], prompt=prompt,
        image=guide_for_gen, image_b=character_image, grounding_px=768, system_prompt="",
    )[0]
    negative = _node("Krea2EditGroundedEncode").encode(
        clip=models["clip"], prompt="",
        image=guide_for_gen, image_b=character_image, grounding_px=768, system_prompt="",
    )[0]
    sampled = _node("KSampler").sample(
        model=nag_model, seed=int(seed), steps=int(steps), cfg=float(cfg),
        sampler_name="euler", scheduler="simple",
        positive=positive, negative=negative, latent_image=target_latent, denoise=1.0,
    )[0]
    decoded = _node("VAEDecode").decode(vae=models["vae"], samples=sampled)[0]

    if face_detail:
        decoded = _face_detail(
            decoded, nag_model, positive, negative, models, seed, cfg,
            face_detail_type, face_detail_sampler, face_detail_scheduler, face_detail_denoise,
        )

    clean_image, mask, _ = _node("RMBG").process_image(image=decoded, **RMBG_KW)
    return clean_image, mask


def _load_preview_pixels(state, index):
    import os
    import numpy as np
    from PIL import Image
    previews = state.get("previews") or []
    item = previews[index] if index < len(previews) else None
    if not item or item.get("type") not in ("temp", "output"):
        return None
    base = folder_paths.get_temp_directory() if item["type"] == "temp" else folder_paths.get_output_directory()
    base = os.path.realpath(base)
    path = os.path.realpath(os.path.join(base, item.get("subfolder", ""), item.get("filename", "")))
    if os.path.commonpath([base, path]) != base or not os.path.isfile(path):
        return None
    with Image.open(path) as im:
        return torch.from_numpy(np.array(im.convert("RGB"), dtype=np.float32) / 255.0).unsqueeze(0)


def _restore_confirmed_preview(state, index, seed, prompt):
    pixels = _load_preview_pixels(state, index)
    if pixels is None:
        raise ValueError(
            f"Confirmed pose {index + 1}'s saved preview file is missing on disk "
            f"(temp previews can get cleaned up over time). Unconfirm it to regenerate."
        )
    _, mask, _ = _node("RMBG").process_image(image=pixels, **RMBG_KW)
    return {"seed": seed, "prompt": prompt, "image": pixels, "mask": mask}


def _edit_pose(pose_idx, source_image, character_image, instruction, char_latent, models, seed,
               ref_boost, ref_boost_a, steps, cfg,
               face_detail, face_detail_type, face_detail_sampler, face_detail_scheduler, face_detail_denoise):
    pose_name = POSE_NAMES[pose_idx]
    target_w, target_h = TARGET_SIZE[pose_name]
    target_latent = _node("EmptyLatentImage").generate(width=target_w, height=target_h, batch_size=1)[0]
    source_latent = _node("VAEEncode").encode(vae=models["vae"], pixels=source_image)[0]

    pose_ref_boost = float(ref_boost) * POSE_REF_BOOST_MULTIPLIER.get(pose_name, 1.0)

    nag_model = _node("Krea2EditNormalizedAttentionGuidance").patch(
        model=models["model"], nag_negative=_get_neg_cond(models, pose_name), source_latent=source_latent,
        phi=4.0, tau=2.5, alpha=0.25, sigma_start=1000.0, sigma_end=0.0,
        source_latent_b=char_latent, ref_boost=pose_ref_boost, ref_boost_a=float(ref_boost_a),
        fit_mode="fit", ref_boost_mask=None, vae=models["vae"],
        source_image=source_image, source_image_b=character_image, target_latent=target_latent,
    )[0]
    positive = _node("Krea2EditGroundedEncode").encode(
        clip=models["clip"], prompt=instruction,
        image=source_image, image_b=character_image, grounding_px=768, system_prompt="",
    )[0]
    negative = _node("Krea2EditGroundedEncode").encode(
        clip=models["clip"], prompt="",
        image=source_image, image_b=character_image, grounding_px=768, system_prompt="",
    )[0]
    sampled = _node("KSampler").sample(
        model=nag_model, seed=int(seed), steps=int(steps), cfg=float(cfg),
        sampler_name="euler", scheduler="simple",
        positive=positive, negative=negative, latent_image=target_latent, denoise=1.0,
    )[0]
    decoded = _node("VAEDecode").decode(vae=models["vae"], samples=sampled)[0]

    if face_detail:
        decoded = _face_detail(
            decoded, nag_model, positive, negative, models, seed, cfg,
            face_detail_type, face_detail_sampler, face_detail_scheduler, face_detail_denoise,
        )

    clean_image, mask, _ = _node("RMBG").process_image(image=decoded, **RMBG_KW)
    return clean_image, mask


def _assemble_final(sess, models, output_scale=1.0):
    scale = float(output_scale)
    portrait_size = (round(PORTRAIT_FINAL_SIZE[0] * scale), round(PORTRAIT_FINAL_SIZE[1] * scale))
    align_kw = {**ALIGN_BODY_KW,
                "width": round(ALIGN_BODY_KW["width"] * scale),
                "height": round(ALIGN_BODY_KW["height"] * scale),
                "figure_height": round(ALIGN_BODY_KW["figure_height"] * scale),
                "bottom_margin": round(ALIGN_BODY_KW["bottom_margin"] * scale)}
    panels = []
    for i in range(5):
        pose = sess["poses"][i]
        if i == 0:
            panel = _resize(pose["image"], *portrait_size)
        else:
            panel = _node("MuseSheetAlignFigure").align(image=pose["image"], mask=pose["mask"], **align_kw)[0]
        panels.append(panel)
    return torch.cat(panels, dim=2)


def _preview(image, persist=False):
    node = _node("SaveImage") if persist else _node("PreviewImage")
    kwargs = {"images": image}
    if persist:
        kwargs["filename_prefix"] = "MuseCharacterSheet"
    result = node.save_images(**kwargs)
    return result["ui"]["images"][0]


class MuseCharacterSheetDirector:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "guide_image": ("IMAGE", {"tooltip": "5-panel mannequin pose guide sheet (portrait, front, left, right, back)."}),
                "character_image": ("IMAGE", {"tooltip": "Reference photo of the character/outfit, used for every pose."}),
                "unet_name": (folder_paths.get_filename_list("diffusion_models"),),
                "identity_lora": (folder_paths.get_filename_list("loras"),),
                "filter_bypass_lora": (folder_paths.get_filename_list("loras"),),
                "clip_name": (folder_paths.get_filename_list("text_encoders"),),
                "vae_name": (folder_paths.get_filename_list("vae"),),
                "ref_boost": ("FLOAT", {"default": 2.0, "min": 0.0, "max": 1000.0, "step": 0.01}),
                "ref_boost_a": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 1000.0, "step": 0.01}),
                "steps": ("INT", {"default": 10, "min": 1, "max": 200}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 100.0, "step": 0.1}),
                "face_detail": ("BOOLEAN", {"default": True, "tooltip": "Run a FaceDetailer pass on each pose to fix soft/plastic faces."}),
                "face_detail_type": (list(FACE_DETAIL_DETECTOR_MODELS.keys()), {"default": "face"}),
                "face_detail_sampler": (comfy.samplers.KSampler.SAMPLERS, {"default": "dpmpp_2m"}),
                "face_detail_scheduler": (comfy.samplers.KSampler.SCHEDULERS, {"default": "simple"}),
                "face_detail_denoise": ("FLOAT", {"default": 0.30, "min": 0.0, "max": 1.0, "step": 0.01}),
                "seed_mode": (["random", "fixed"], {"default": "random", "tooltip": "What starting seeds a fresh run gets AFTER a completed sheet resets (not the per-pose New seed button, which always picks a fresh random seed regardless). 'random' means running again with the same guide/character photos produces different poses without needing new images; 'fixed' always starts from the same seeds (41001-41005), so a re-run reproduces the same result."}),
                "state_json": ("STRING", {"multiline": True, "default": json.dumps(DEFAULT_STATE)}),
                "output_size": (list(OUTPUT_SIZE_PRESETS.keys()), {"default": "4096x2304 (Standard - default)", "tooltip": "Final assembled sheet size - pick the exact pixel dimensions you want. Every panel's proportions stay identical across presets, only the overall size changes. Only affects the final Build step, not the per-pose generation/preview resolution."}),
            },
            "optional": {
                "model_override": ("MODEL", {"tooltip": "Optional. Overrides unet_name/identity_lora/filter_bypass_lora when connected - LoRAs baked into this model travel with it."}),
                "clip_override": ("CLIP", {"tooltip": "Optional. Overrides clip_name when connected."}),
                "vae_override": ("VAE", {"tooltip": "Optional. Overrides vae_name when connected."}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("character_sheet",)
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "Muse/Character Sheet"
    DESCRIPTION = (
        "Generates a 5-pose Krea2 character sheet from a mannequin guide + character photo. "
        "Confirm or re-roll each pose in the node's own UI; once all five are confirmed it "
        "assembles the final 4096x2304 sheet."
    )

    def run(self, guide_image, character_image, unet_name, identity_lora, filter_bypass_lora,
            clip_name, vae_name, ref_boost, ref_boost_a, steps, cfg,
            face_detail, face_detail_type, face_detail_sampler, face_detail_scheduler, face_detail_denoise,
            seed_mode, state_json, output_size, unique_id, model_override=None, clip_override=None, vae_override=None):
        guide_image = _ensure_rgb(guide_image)
        character_image = _ensure_rgb(character_image)
        try:
            state = json.loads(state_json) if state_json else {}
        except (TypeError, ValueError):
            state = {}
        seeds = [int(s) for s in (state.get("seeds") or DEFAULT_SEEDS)]
        confirmed = list(state.get("confirmed") or [False] * 5)
        prompts = list(state.get("prompts") or DEFAULT_PROMPTS)
        if len(prompts) != 5:
            prompts = list(DEFAULT_PROMPTS)
        action = state.get("action")

        sig = _signature(guide_image, character_image, unet_name, identity_lora,
                          filter_bypass_lora, clip_name, vae_name, ref_boost, ref_boost_a, steps, cfg,
                          face_detail, face_detail_type, face_detail_sampler, face_detail_scheduler, face_detail_denoise,
                          model_override, clip_override, vae_override)
        sess = _SESSIONS.setdefault(str(unique_id), {})
        if sess.get("sig") != sig:
            retained = {i: p for i, p in sess.get("poses", {}).items() if i < len(confirmed) and confirmed[i]}
            sess.clear()
            sess["sig"] = sig
            sess["poses"] = retained
            if not (action and action.get("type") == "finalize"):
                action = None

        for i in range(5):
            if confirmed[i] and sess["poses"].get(i) is None:
                sess["poses"][i] = _restore_confirmed_preview(state, i, seeds[i], prompts[i])

        models = _get_models(unet_name, identity_lora, filter_bypass_lora, clip_name, vae_name,
                              model_override, clip_override, vae_override)

        if "char_latent" not in sess:
            sess["char_latent"] = _node("VAEEncode").encode(vae=models["vae"], pixels=character_image)[0]

        if action and action.get("type") == "reroll":
            i = int(action["pose"])
            if not confirmed[i]:
                seeds[i] = int(action["seed"])

        def run_edit(i, source_image, instruction):
            image, mask = _edit_pose(
                i, source_image, character_image, instruction, sess["char_latent"], models,
                seeds[i], ref_boost, ref_boost_a, steps, cfg,
                face_detail, face_detail_type, face_detail_sampler, face_detail_scheduler, face_detail_denoise,
            )
            sess["poses"][i] = {
                "seed": seeds[i], "prompt": prompts[i], "image": image, "mask": mask,
                "edit_instruction": instruction, "edit_source_image": source_image,
            }
            comfy.model_management.soft_empty_cache()

        def apply_edit(i, instruction):
            instruction = (instruction or "").strip()
            if confirmed[i] or not instruction:
                return False
            if sess["poses"].get(i) is None:
                pixels = _load_preview_pixels(state, i)
                if pixels is not None:
                    sess["poses"][i] = {"seed": seeds[i], "prompt": prompts[i], "image": pixels, "mask": None}
            if sess["poses"].get(i) is None:
                return False
            pose = sess["poses"][i]
            prior_instruction = pose.get("edit_instruction")
            if prior_instruction:
                base_image = pose["edit_source_image"]
                combined_instruction = f"{prior_instruction}; {instruction}"
            else:
                base_image = pose["image"]
                combined_instruction = instruction
            pose_name = POSE_NAMES[i]
            print(f"[MuseCharacterSheetDirector] editing {pose_name}: {combined_instruction}", flush=True)
            run_edit(i, base_image, combined_instruction)
            return True

        def reroll_edit(i, new_seed):
            if confirmed[i]:
                return False
            pose = sess["poses"].get(i)
            instruction = pose.get("edit_instruction") if pose else None
            source_image = pose.get("edit_source_image") if pose else None
            if not instruction or source_image is None:
                return False
            seeds[i] = int(new_seed)
            pose_name = POSE_NAMES[i]
            print(f"[MuseCharacterSheetDirector] re-rolling edit on {pose_name}: {instruction} (seed={seeds[i]})", flush=True)
            run_edit(i, source_image, instruction)
            return True

        if action and action.get("type") == "edit":
            apply_edit(int(action["pose"]), action.get("instruction"))
        elif action and action.get("type") == "edit_all":
            instruction = action.get("instruction")
            for i in range(5):
                apply_edit(i, instruction)
        elif action and action.get("type") == "reroll_edit":
            i = int(action["pose"])
            if not reroll_edit(i, action["seed"]):
                if not confirmed[i]:
                    seeds[i] = int(action["seed"])
        elif action and action.get("type") == "reset_edit":
            i = int(action["pose"])
            if not confirmed[i]:
                sess["poses"].pop(i, None)
        elif action and action.get("type") == "reset_prompt":
            i = int(action["pose"])
            if not confirmed[i]:
                prompts[i] = DEFAULT_PROMPTS[i]
        elif not action and seed_mode == "random":
            for i in range(5):
                if not confirmed[i]:
                    seeds[i] = random.randint(0, 2 ** 31 - 1)

        to_generate = [i for i in range(5)
                       if not confirmed[i] and (
                           sess["poses"].get(i) is None
                           or sess["poses"][i]["seed"] != seeds[i]
                           or sess["poses"][i]["prompt"] != prompts[i]
                       )]
        for i in to_generate:
            print(f"[MuseCharacterSheetDirector] generating {POSE_NAMES[i]} (seed={seeds[i]})", flush=True)
            image, mask = _generate_pose(i, guide_image, character_image, sess["char_latent"], models,
                                          seeds[i], prompts[i], ref_boost, ref_boost_a, steps, cfg,
                                          face_detail, face_detail_type, face_detail_sampler,
                                          face_detail_scheduler, face_detail_denoise)
            sess["poses"][i] = {"seed": seeds[i], "prompt": prompts[i], "image": image, "mask": mask}
            comfy.model_management.soft_empty_cache()

        want_finalize = bool(action) and action.get("type") == "finalize"
        final_image = None
        if want_finalize:
            if not all(confirmed):
                status = "not_all_confirmed"
            else:
                print("[MuseCharacterSheetDirector] assembling final sheet", flush=True)
                final_image = _assemble_final(sess, models, OUTPUT_SIZE_PRESETS.get(output_size, 1.0))
                status = "finalized"
        else:
            status = "generating" if to_generate else "ready"

        pose_previews = [_preview(sess["poses"][i]["image"], persist=confirmed[i]) for i in range(5)]
        ui = {
            "pose_previews": pose_previews,
            "pose_labels": POSE_LABELS,
            "seeds": seeds,
            "prompts": prompts,
            "confirmed": confirmed,
            "status": [status],
        }
        if final_image is not None:
            sess.clear()
            if seed_mode == "random":
                ui["seeds"] = [random.randint(0, 2 ** 31 - 1) for _ in range(5)]
            else:
                ui["seeds"] = list(DEFAULT_SEEDS)
            ui["confirmed"] = [False] * 5
            ui["reset"] = [True]

        result = (final_image,) if final_image is not None else (ExecutionBlocker(None),)
        return {"ui": ui, "result": result}


NODE_CLASS_MAPPINGS = {"MuseCharacterSheetDirector": MuseCharacterSheetDirector}
NODE_DISPLAY_NAME_MAPPINGS = {"MuseCharacterSheetDirector": "Muse Character Sheet"}
