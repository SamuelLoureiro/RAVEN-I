from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from student_solutions.utils.xml_parser import (
    CONFIGURATIONS,
    RULES,
    load_problem,
    parse_xml,
)

MAX_COMPONENTS = 2
MAX_SLOTS = 9


def _file_sort_key(path):
    parts = path.stem.split("_")
    if len(parts) > 1 and parts[1].isdigit():
        return (0, int(parts[1]), path.stem)
    return (1, 0, path.stem)


def get_files(data_dir, configs=None, split="train", max_per_config=None):
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Invalid split: {split}")
    root = Path(data_dir)
    if configs is None or configs == "all" or configs == ["all"]:
        cfg_list = [c for c in CONFIGURATIONS if (root / c).is_dir()]
    elif isinstance(configs, str):
        cfg_list = [configs]
    else:
        cfg_list = list(configs)

    files = []
    for cfg in cfg_list:
        paths = sorted((root / cfg).glob(f"*_{split}.npz"), key=_file_sort_key)
        if max_per_config is not None:
            paths = paths[:max_per_config]
        files.extend((cfg, p) for p in paths)
    if not files:
        raise FileNotFoundError(f"No *_{split}.npz files found in {root}")
    return files


def _pack_panel(panel_comps):
    # -1 marks both absent components and non-uniform attributes (ignored by CE loss)
    type_arr = np.full(MAX_COMPONENTS, -1, dtype=np.int64)
    size_arr = np.full(MAX_COMPONENTS, -1, dtype=np.int64)
    color_arr = np.full(MAX_COMPONENTS, -1, dtype=np.int64)
    number_arr = np.full(MAX_COMPONENTS, -1, dtype=np.int64)
    pos_mask = np.zeros((MAX_COMPONENTS, MAX_SLOTS), dtype=np.float32)
    pos_valid = np.zeros((MAX_COMPONENTS, MAX_SLOTS), dtype=np.float32)
    uniform = np.full((MAX_COMPONENTS, 3), -1.0, dtype=np.float32)

    for i, comp in enumerate(panel_comps[:MAX_COMPONENTS]):
        entities = comp["entities"]
        is_u_type = len({e["type"] for e in entities}) == 1
        is_u_size = len({e["size"] for e in entities}) == 1
        is_u_color = len({e["color"] for e in entities}) == 1
        uniform[i, 0] = 1.0 if is_u_type else 0.0
        uniform[i, 1] = 1.0 if is_u_size else 0.0
        uniform[i, 2] = 1.0 if is_u_color else 0.0
        if is_u_type:
            if not 1 <= comp["type"] <= 5:
                raise ValueError(f"Unsupported entity type {comp['type']} (expected 1..5)")
            type_arr[i] = comp["type"] - 1
        if is_u_size:
            size_arr[i] = comp["size"]
        if is_u_color:
            color_arr[i] = comp["color"]
        number_arr[i] = comp["number"]
        num_slots = comp["num_slots"]
        pos_mask[i, :num_slots] = comp["position_mask"]
        pos_valid[i, :num_slots] = 1.0
    return type_arr, size_arr, color_arr, number_arr, pos_mask, pos_valid, uniform


def _pack_problem_panels(panels):
    type_arr = np.full((16, MAX_COMPONENTS), -1, dtype=np.int64)
    size_arr = np.full((16, MAX_COMPONENTS), -1, dtype=np.int64)
    color_arr = np.full((16, MAX_COMPONENTS), -1, dtype=np.int64)
    number_arr = np.full((16, MAX_COMPONENTS), -1, dtype=np.int64)
    pos_mask = np.zeros((16, MAX_COMPONENTS, MAX_SLOTS), dtype=np.float32)
    pos_valid = np.zeros((16, MAX_COMPONENTS, MAX_SLOTS), dtype=np.float32)
    uniform = np.full((16, MAX_COMPONENTS, 3), -1.0, dtype=np.float32)

    for p_idx, comps in enumerate(panels):
        packed = _pack_panel(comps)
        type_arr[p_idx], size_arr[p_idx], color_arr[p_idx] = packed[0], packed[1], packed[2]
        number_arr[p_idx], pos_mask[p_idx] = packed[3], packed[4]
        pos_valid[p_idx], uniform[p_idx] = packed[5], packed[6]
    return type_arr, size_arr, color_arr, number_arr, pos_mask, pos_valid, uniform


def _pack_rules(rules_by_comp):
    out = np.full((MAX_COMPONENTS, 4), -1, dtype=np.int64)
    slot_map = {"Number/Position": 0, "Number": 0, "Position": 0, "Type": 1, "Size": 2, "Color": 3}
    for i, comp_rules in enumerate(rules_by_comp[:MAX_COMPONENTS]):
        for rule_name, attr_name in comp_rules:
            out[i, slot_map[attr_name]] = RULES.index(rule_name)
    return out


def _resize_batch(images, image_size):
    if image_size is None or images.shape[-1] == image_size:
        return images
    return np.stack([cv2.resize(img, (image_size, image_size), interpolation=cv2.INTER_AREA) for img in images])


class RAVENDataset(Dataset):
    def __init__(self, data_dir, configs=None, split="train", image_size=None, max_per_config=None):
        self.samples = get_files(data_dir, configs, split, max_per_config)
        self.image_size = image_size

    def __len__(self):
        return len(self.samples)

    def get_problem(self, idx):
        return load_problem(self.samples[idx][1], load_images=True)

    def __getitem__(self, idx):
        cfg, npz_path = self.samples[idx]
        prob = load_problem(npz_path, load_images=True)
        imgs = _resize_batch(prob["images"], self.image_size).astype(np.float32) / 255.0
        t, s, c, n, pos, pos_valid, uni = _pack_problem_panels(prob["panels"])
        return {
            "images": torch.from_numpy(imgs),
            "target": torch.tensor(prob["target"], dtype=torch.long),
            "type": torch.from_numpy(t),
            "size": torch.from_numpy(s),
            "color": torch.from_numpy(c),
            "number": torch.from_numpy(n),
            "position_mask": torch.from_numpy(pos),
            "pos_valid": torch.from_numpy(pos_valid),
            "uniform": torch.from_numpy(uni),
            "rules": torch.from_numpy(_pack_rules(prob["rules"])),
            "num_components": prob["num_components"],
            "config_idx": CONFIGURATIONS.index(cfg),
        }


class RAVENPanelDataset(Dataset):
    def __init__(self, data_dir, configs=None, split="train", image_size=None, max_per_config=None, by_problem=False):
        self.samples = get_files(data_dir, configs, split, max_per_config)
        self.image_size = image_size
        self.by_problem = by_problem
        n_prob = len(self.samples)

        self.type = np.full((n_prob, 16, MAX_COMPONENTS), -1, dtype=np.int64)
        self.size = np.full((n_prob, 16, MAX_COMPONENTS), -1, dtype=np.int64)
        self.color = np.full((n_prob, 16, MAX_COMPONENTS), -1, dtype=np.int64)
        self.number = np.full((n_prob, 16, MAX_COMPONENTS), -1, dtype=np.int64)
        self.position_mask = np.zeros((n_prob, 16, MAX_COMPONENTS, MAX_SLOTS), dtype=np.float32)
        self.pos_valid = np.zeros((n_prob, 16, MAX_COMPONENTS, MAX_SLOTS), dtype=np.float32)
        self.uniform = np.full((n_prob, 16, MAX_COMPONENTS, 3), -1.0, dtype=np.float32)
        self.num_components = np.zeros(n_prob, dtype=np.int64)
        self.config_idx = np.zeros(n_prob, dtype=np.int64)

        for i, (cfg, npz_path) in enumerate(self.samples):
            xml = parse_xml(npz_path.with_suffix(".xml"))
            self.num_components[i] = len(xml["panels"][0])
            self.config_idx[i] = CONFIGURATIONS.index(cfg)
            t, s, c, n, pos, pos_valid, uni = _pack_problem_panels(xml["panels"])
            self.type[i], self.size[i], self.color[i] = t, s, c
            self.number[i], self.position_mask[i] = n, pos
            self.pos_valid[i], self.uniform[i] = pos_valid, uni

    def __len__(self):
        return len(self.samples) if self.by_problem else len(self.samples) * 16

    def __getitem__(self, idx):
        if self.by_problem:
            prob_idx = idx
            with np.load(self.samples[prob_idx][1], allow_pickle=False) as data:
                imgs = _resize_batch(data["image"], self.image_size)
            img_tensor = torch.from_numpy(imgs.astype(np.float32) / 255.0).unsqueeze(1)
            sl = slice(None)
        else:
            prob_idx, panel_idx = divmod(idx, 16)
            with np.load(self.samples[prob_idx][1], allow_pickle=False) as data:
                img = data["image"][panel_idx]
            if self.image_size is not None and img.shape[-1] != self.image_size:
                img = cv2.resize(img, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
            img_tensor = torch.from_numpy(img.astype(np.float32) / 255.0).unsqueeze(0)
            sl = panel_idx

        return {
            "image": img_tensor,
            "type": torch.from_numpy(self.type[prob_idx, sl]),
            "size": torch.from_numpy(self.size[prob_idx, sl]),
            "color": torch.from_numpy(self.color[prob_idx, sl]),
            "number": torch.from_numpy(self.number[prob_idx, sl]),
            "position_mask": torch.from_numpy(self.position_mask[prob_idx, sl]),
            "pos_valid": torch.from_numpy(self.pos_valid[prob_idx, sl]),
            "uniform": torch.from_numpy(self.uniform[prob_idx, sl]),
            "num_components": int(self.num_components[prob_idx]),
            "config_idx": int(self.config_idx[prob_idx]),
        }
