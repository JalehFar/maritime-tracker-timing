"""One-prompt RGB timing for the published video segmentation predictors."""

import importlib
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

PRESETS = {
    "sam2": ("sam2_hiera_tiny.pt", "sam2.build_sam",
             "build_sam2_video_predictor", "configs/sam2/sam2_hiera_t.yaml"),
    "efficienttam": ("efficienttam_s.pt", "efficient_track_anything.build_efficienttam",
                     "build_efficienttam_video_predictor", "configs/efficienttam/efficienttam_s.yaml"),
    "edgetam": ("edgetam.pt", "sam2.build_sam",
                "build_sam2_video_predictor", "configs/edgetam.yaml"),
}


class ClipFrames:
    def __init__(self, images, size, mean, std):
        self.images = images
        self.size = size
        self.mean = torch.tensor(mean)[:, None, None]
        self.std = torch.tensor(std)[:, None, None]
        self.cache = None

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        if self.cache is not None:
            return self.cache[index]
        rgb = np.array(Image.fromarray(self.images[index]).resize((self.size, self.size)))
        return torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255).sub_(self.mean).div_(self.std)


def load_frames(video_path, image_size, offload_video_to_cpu,
                img_mean=(.485, .456, .406), img_std=(.229, .224, .225),
                async_loading_frames=False, compute_device=torch.device("cuda")):
    images, cache_prepared = video_path
    frames = ClipFrames(images, image_size, img_mean, img_std)
    if cache_prepared:
        frames.cache = [frames[i] for i in range(len(frames))]
    height, width = images[0].shape[:2]
    return frames, height, width


def mask_box(masks):
    mask = (masks[0, 0] > 0).cpu().numpy()
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if rows.size and cols.size:
        return [cols[0], rows[0], cols[-1] - cols[0] + 1, rows[-1] - rows[0] + 1]
    return [np.nan] * 4


class SegmentationTracker:
    def __init__(self, name, author_root, weights, device, images, first):
        repo = Path(author_root).resolve() / name
        if not repo.is_dir():
            raise FileNotFoundError(f"Check out the author repository into {repo}")
        sys.path.insert(0, str(repo))
        _, module, constructor, config = PRESETS[name]
        builder = getattr(importlib.import_module(module), constructor)
        self.predictor = builder(config, str(weights.resolve()), device=str(device),
                                 hydra_overrides_extra=["++model.compile_image_encoder=false"])
        self.predictor.fill_hole_area = 0
        self.predictor.eval()
        importlib.import_module(type(self.predictor).__module__).load_video_frames = load_frames
        self.images = images
        self.prompt = np.r_[first[:2], first[:2] + first[2:]]
        self.generator = None

    def reset(self, *, prepared):
        if self.generator is not None:
            self.generator.close()
        state = self.predictor.init_state(video_path=(self.images, prepared),
                                          offload_video_to_cpu=True, offload_state_to_cpu=True)
        self.predictor.add_new_points_or_box(state, frame_idx=0, obj_id=1, box=self.prompt)
        self.generator = self.predictor.propagate_in_video(state)
        frame, ids, _ = next(self.generator)
        if frame != 0 or list(ids) != [1]:
            raise RuntimeError("The first-frame prompt could not be initialized.")

    def step(self, expected, *, box):
        frame, ids, masks = next(self.generator)
        if frame != expected or list(ids) != [1]:
            raise RuntimeError(f"Unexpected segmentation result at frame {expected}.")
        return mask_box(masks) if box else masks
