import os
import random

import numpy as np
import torch
from omegaconf import DictConfig
from torch.utils.data import Dataset



def light_prob(prob, max_n):
    total_probs = (prob ** (np.arange(max_n) + 1)).astype(np.float32)
    total_probs /= np.sum(total_probs)
    return total_probs


import pickle


class RAWDataset(Dataset):
    # Fields that are uint8-quantized in npz_v2 format
    _QUANTIZED_FIELDS = ("normal", "albedo", "roughness")

    def __init__(self, cfg: DictConfig, scenes_path: str, channels_last=False):
        super().__init__()
        self.cfg = cfg
        self.scenes_path = scenes_path
        self.channels_last = channels_last

        self.scenes = sorted(os.listdir(self.scenes_path))
        self.num_scenes = len(self.scenes)
        self.num_objects = [
            len(os.listdir(os.path.join(self.scenes_path, scene))) - 1 for scene in self.scenes
        ]

        self.data_format = getattr(cfg.data.loco, "data_format", "pkl")

        if self.data_format == "npz_v2":
            # npz_v2: single {idx}.npz per frame (no _refs/_lights suffix, no _filename.txt)
            self.num_frames = [
                len(
                    [
                        f
                        for f in os.listdir(os.path.join(self.scenes_path, scene, "org"))
                        if f.endswith(".npz")
                    ]
                )
                for scene in self.scenes
            ]
        else:
            self.num_frames = [
                (len(os.listdir(os.path.join(self.scenes_path, scene, "org"))) - 1) // 3
                for scene in self.scenes
            ]

    def __len__(self):
        if self.cfg.data.loco.datalen_type == "object":
            return sum(self.num_objects)
        else:
            return 40000

    def _load_file(self, directory, name):
        if self.data_format == "npz":
            return dict(np.load(os.path.join(directory, f"{name}.npz")))
        elif self.data_format == "npz_v2":
            return self._load_npz_v2(directory, name)
        else:
            with open(os.path.join(directory, f"{name}.pkl"), "rb") as f:
                return pickle.load(f)

    # All fields that may have been quantized (current or past conversions)
    _ALL_QUANTIZABLE_FIELDS = ("reconstruct", "normal", "albedo", "roughness")

    @staticmethod
    def _decode_npz_v2(raw: dict) -> dict:
        """Decode a raw npz_v2 dict: dequantize uint8 fields and decode PNG image."""
        out = {}
        import io as _io

        from PIL import Image as _Image

        # Decode PNG image
        if "image_png" in raw:
            png_bytes = bytes(raw["image_png"])
            img = np.array(_Image.open(_io.BytesIO(png_bytes)))
            out["image"] = img.transpose(2, 0, 1)  # HWC -> CHW
        # Decode PNG object_mask
        if "object_mask_png" in raw:
            png_bytes = bytes(raw["object_mask_png"])
            mask = np.array(_Image.open(_io.BytesIO(png_bytes)))
            out["object_mask"] = mask > 127  # uint8 back to bool
        # Dequantize any field that has _scale/_offset (auto-detect from file)
        for field in RAWDataset._ALL_QUANTIZABLE_FIELDS:
            if field in raw and f"{field}_scale" in raw:
                scale = float(raw[f"{field}_scale"])
                offset = float(raw[f"{field}_offset"])
                out[field] = (raw[field].astype(np.float32) * scale + offset).astype(np.float16)
        # Pass through remaining fields
        skip_keys = {"image_png", "image_shape", "object_mask_png"}
        for field in RAWDataset._ALL_QUANTIZABLE_FIELDS:
            skip_keys.add(f"{field}_scale")
            skip_keys.add(f"{field}_offset")
        for k, v in raw.items():
            if k not in skip_keys and k not in out:
                out[k] = v
        return out

    def _load_npz_v2(self, directory, name):
        """Load npz_v2 format. name is just the frame index string (e.g., '0')."""
        # Strip _refs/_lights suffix if present (compatibility with calling code)
        frame_idx = name.split("_")[0] if "_" in name else name
        path = os.path.join(directory, f"{frame_idx}.npz")
        raw = dict(np.load(path))
        return self._decode_npz_v2(raw)

    # Keys a light frame actually needs (geometry only).
    _LIGHT_KEYS = ("depth", "focal", "w2c")

    def _load_npz_v2_light(self, directory, name, keys=_LIGHT_KEYS):
        """Load only the requested geometry keys from an npz_v2 frame.

        Light frames use nothing but geometry, so reading the PNG image and
        dequantizing albedo/normal/reconstruct is pure waste (~10x per file).
        np.load returns a lazy NpzFile; accessing only these keys avoids
        decompressing the large image/material arrays entirely. depth/focal/w2c
        are stored raw (not quantized), so values match the full decode path.
        (obj frames only store `depth`; pass keys=("depth",) for those.)
        """
        frame_idx = name.split("_")[0] if "_" in name else name
        path = os.path.join(directory, f"{frame_idx}.npz")
        with np.load(path) as raw:
            return {k: raw[k] for k in keys}

    def _extra_data_dir(self, scene_id):
        return os.path.join(self.scenes_path, self.scenes[scene_id], "org", "extra_data")

    def _load_objects_to_frames(self, scene_id):
        """{object id -> frames in which it is visible}, from org/extra_data/visible_objects.npy."""
        visible_objects = np.load(
            os.path.join(self._extra_data_dir(scene_id), "visible_objects.npy"), allow_pickle=True
        ).item()
        objects_to_frames = {}
        for frame_idx, obj_ids in visible_objects.items():
            for obj_id in obj_ids:
                objects_to_frames.setdefault(obj_id, []).append(frame_idx)
        return objects_to_frames

    def _load_light_frames(self, scene_id):
        """Optional {object id -> {reference frame -> frames usable as its light views}}
        from org/extra_data/light_frames.npy; empty if the scene has no such file."""
        path = os.path.join(self._extra_data_dir(scene_id), "light_frames.npy")
        if not os.path.exists(path):
            return {}
        return np.load(path, allow_pickle=True).item()

    def __getitem__(self, index):
        # Retry if the drawn scene has no visible object
        for _ in range(self.num_scenes):
            scene_id = random.randint(0, self.num_scenes - 1)
            objects_to_frames = self._load_objects_to_frames(scene_id)
            if objects_to_frames:
                break
        else:
            raise RuntimeError("No scene has a visible object")

        obj0 = np.random.choice(list(objects_to_frames.keys()))
        # Pick first frame randomly, second from nearby frames (prev/next few)
        idx0 = np.random.choice(objects_to_frames[obj0])
        nearby_range = getattr(self.cfg.app, "nearby_frame_range", 5)
        nearby = [f for f in objects_to_frames[obj0] if f != idx0 and abs(f - idx0) <= nearby_range]
        idx1 = np.random.choice(nearby) if nearby else idx0
        idx01 = np.array([idx0, idx1])

        # light sampling: candidates are the frames in which the object is visible
        visible_frames = np.array(objects_to_frames[obj0])
        num_visible = len(visible_frames)
        # max_num_lightviews = min(num_visible, self.cfg.app.max_num_lightviews)
        # min_num_lightviews = min(self.cfg.app.min_num_lightviews, max_num_lightviews)
        # Always use max to ensure consistent tensor shapes across batch for collation
        num_light = self.cfg.app.max_num_lightviews

        _exclude_self = getattr(self.cfg.app, "exclude_self_light", False)

        # Optional per-reference list of light frames (org/extra_data/light_frames.npy).
        # When present for (obj, ref), candidate lights are restricted to that list;
        # otherwise, or if the list would leave too few candidates, all visible frames are used.
        _allowed_lights_map = self._load_light_frames(scene_id).get(int(obj0), {})

        def _allowed_mask_for_ref(ref_frame: int) -> np.ndarray:
            """Boolean mask over visible_frames for the lights allowed for this reference frame."""
            allowed = _allowed_lights_map.get(int(ref_frame))
            if allowed is None or len(allowed) == 0:
                return np.ones(num_visible, dtype=bool)
            allowed_set = set(int(x) for x in allowed)
            mask = np.array([int(f) in allowed_set for f in visible_frames], dtype=bool)
            # Fallback: if intersection has fewer than num_light, use full set
            if mask.sum() < num_light:
                return np.ones(num_visible, dtype=bool)
            return mask

        if self.cfg.app.view_sims:
            view_sims = torch.load(
                os.path.join(
                    self.scenes_path,
                    self.scenes[scene_id],
                    "org",
                    "extra_data",
                    "view_sims.pt",
                )
            )
            # Only use similarities for visible frames
            p = view_sims[idx01][:, visible_frames].float().numpy()
            p /= np.sum(p, axis=-1, keepdims=True)
            view_sims_power = np.random.uniform(*self.cfg.app.view_sims_power)
            p = p**view_sims_power
            p /= np.sum(p, axis=-1, keepdims=True)

            light_idx01 = []
            for i in range(2):
                cand_mask = _allowed_mask_for_ref(idx01[i])
                if _exclude_self:
                    cand_mask = cand_mask & (visible_frames != idx01[i])
                    if not cand_mask.any():
                        cand_mask = np.ones(num_visible, dtype=bool)  # fallback
                cand = visible_frames[cand_mask]
                p_i = p[i][cand_mask]
                p_i /= p_i.sum()
                n_cand = len(cand)
                light_idx01.append(
                    cand[
                        np.random.choice(
                            n_cand,
                            num_light,
                            p=p_i,
                            replace=n_cand < num_light or (len(np.where(p_i > 0)[0]) < num_light),
                        )
                    ]
                )
        else:
            light_idx01 = []
            for i in range(2):
                cand_mask = _allowed_mask_for_ref(idx01[i])
                if _exclude_self:
                    cand_mask = cand_mask & (visible_frames != idx01[i])
                    if not cand_mask.any():
                        cand_mask = np.ones(num_visible, dtype=bool)  # fallback
                cand = visible_frames[cand_mask]
                n_cand = len(cand)
                light_idx01.append(
                    cand[
                        np.random.choice(
                            n_cand,
                            num_light,
                            replace=n_cand < num_light,
                        )
                    ]
                )

        data = {"bg_ref": [], "org_ref": [], "bg_light": [], "org_light": []}
        for i in range(2):
            obj_dir = os.path.join(self.scenes_path, self.scenes[scene_id], f"obj_{obj0}")
            org_dir = os.path.join(self.scenes_path, self.scenes[scene_id], "org")

            if self.data_format == "npz_v2":
                # npz_v2: single file per frame, obj has no focal/w2c
                org_data = self._load_file(org_dir, str(idx01[i]))
                obj_data = self._load_file(obj_dir, str(idx01[i]))

                # org ref = all data from org
                data["org_ref"].append(org_data)

                # bg ref = obj data + focal/w2c from org
                obj_data.setdefault("focal", org_data["focal"])
                obj_data.setdefault("w2c", org_data["w2c"])
                data["bg_ref"].append(obj_data)

                # lights
                bg_light = []
                org_light = []
                for li in light_idx01[i]:
                    # Light frames only need geometry — skip PNG/material decode.
                    org_li = self._load_npz_v2_light(org_dir, str(li))
                    org_light.append(
                        {"depth": org_li["depth"], "focal": org_li["focal"], "w2c": org_li["w2c"]}
                    )

                    # obj light: depth from obj (if frame exists), else org; focal/w2c from org
                    obj_li_path = os.path.join(obj_dir, f"{li}.npz")
                    if os.path.exists(obj_li_path):
                        obj_li = self._load_npz_v2_light(obj_dir, str(li), keys=("depth",))
                        bg_light.append(
                            {
                                "depth": obj_li["depth"],
                                "focal": org_li["focal"],
                                "w2c": org_li["w2c"],
                            }
                        )
                    else:
                        bg_light.append(
                            {
                                "depth": org_li["depth"],
                                "focal": org_li["focal"],
                                "w2c": org_li["w2c"],
                            }
                        )

                data["bg_light"].append(bg_light)
                data["org_light"].append(org_light)
            else:
                # pkl / npz: separate _refs and _lights files
                bg_ref = self._load_file(obj_dir, f"{idx01[i]}_refs")
                bg_ref.update(self._load_file(obj_dir, f"{idx01[i]}_lights"))
                data["bg_ref"].append(bg_ref)

                org_ref = self._load_file(org_dir, f"{idx01[i]}_refs")
                org_ref.update(self._load_file(org_dir, f"{idx01[i]}_lights"))
                data["org_ref"].append(org_ref)

                bg_light = []
                org_light = []
                for li in light_idx01[i]:
                    bg_light.append(self._load_file(obj_dir, f"{li}_lights"))
                    org_light.append(self._load_file(org_dir, f"{li}_lights"))

                data["bg_light"].append(bg_light)
                data["org_light"].append(org_light)

        ref_keys = list(data["org_ref"][0].keys())
        light_keys = list(data["org_light"][0][0].keys())

        ref_data = {k: [] for k in ref_keys}
        for k in ref_keys:
            _ref = []
            for i in range(len(data["org_ref"])):  # view
                _ref.extend([data["org_ref"][i][k], data["bg_ref"][i][k]])
            v = np.stack(_ref, axis=0)
            if k != "original_size":
                v = v.astype(np.float32)
            ref_data[k] = v

        light_data = {k: [] for k in light_keys}
        for k in light_keys:
            _light = []
            for i in range(len(data["org_light"])):  # view
                __light = []
                for j in range(len(data["org_light"][i])):  # light
                    __light.append(data["org_light"][i][j][k])
                for j in range(len(data["bg_light"][i])):  # light
                    __light.append(data["bg_light"][i][j][k])
                _light.append(np.stack(__light, axis=0).reshape(2, num_light, *__light[0].shape))
            v = np.concatenate(_light, axis=0)
            v = v.astype(np.float32)
            light_data[k] = v

        mask_key = "object_mask"
        mask_data = {
            "object_mask": np.stack(
                [data["bg_ref"][0][mask_key], data["bg_ref"][1][mask_key]], axis=0
            ).astype(np.float32)
        }

        ref_data["image"] = (ref_data["image"] / 255.0).astype(np.float32)

        return self.scenes[scene_id], obj0, (ref_data, light_data, mask_data)
