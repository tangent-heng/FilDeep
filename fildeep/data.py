from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from torch.utils.data import Dataset

from .geometry import resample_3d_curve


@dataclass
class FilDeepDataset(Dataset):
    strip_path: Path
    mold_path: Path
    section_path: Path
    params_path: Path
    unload_path: Path
    mode: str = "train"
    start_data_ratio: float = 2
    train_data_ratio: float = 8
    eval_data_ratio: float = 9
    n_type: int = 3
    n_points: int = 301
    is_high: bool = False
    numeric_type = np.float32

    def __post_init__(self):
        self.strip_line_paths = self._read_paths(self.strip_path)
        self.mold_line_paths = self._read_paths(self.mold_path)
        self.section_sdf_paths = self._read_paths(self.section_path)
        self.params_paths = self._read_paths(self.params_path)
        self.unload_line_paths = self._read_paths(self.unload_path)

        self.scale_factor_for_mold = [1.6669, 0.4628, -0.0002, 1.5532, 0.0002, -0.4709]
        self.scale_factor_for_unload = [1.8492, 0.4575, 0.0835, 1.6107, -0.0007, -0.4770]
        self._obtain_scale_factor(self._read_path_for_scale_factor(self.mold_path), "mold")
        self._obtain_scale_factor(self._read_path_for_scale_factor(self.unload_path), "unload")

    def __len__(self):
        return len(self.strip_line_paths)

    def __getitem__(self, index):
        strip_line_diff = self._read_line_diff(self.strip_line_paths[index]).T
        mold_line_diff = self._read_line_diff(
            self.mold_line_paths[index],
            scale_factor_type="mold",
        ).T
        unload_line_diff = self._read_line_diff(self.unload_line_paths[index]).T
        section_sdf = self._read_section_sdf(self.section_sdf_paths[index])
        params = self._read_params(self.params_paths[index])
        return [
            item.astype(self.numeric_type)
            for item in [strip_line_diff, mold_line_diff, section_sdf, params, unload_line_diff]
        ]

    def _data_split(self, count):
        if self.mode == "train":
            start, end = 0, int(count // 10 * self.start_data_ratio)
        elif self.mode == "eval":
            start, end = int(count // 10 * self.train_data_ratio), int(count // 10 * self.eval_data_ratio)
        elif self.mode == "test":
            start, end = int(count // 10 * self.eval_data_ratio), count
        else:
            raise ValueError(f"Unsupported dataset mode: {self.mode}")
        return start, end

    def _read_paths(self, root):
        paths = []
        for type_id in range(1, self.n_type + 1):
            type_path = Path(root) / f"type_{type_id}"
            files = sorted(type_path.iterdir())
            start, end = self._data_split(len(files))
            paths.extend(files[start:end])
        return paths

    def _read_path_for_scale_factor(self, root):
        paths = []
        for type_id in range(1, self.n_type + 1):
            type_path = Path(root) / f"type_{type_id}"
            paths.extend(sorted(type_path.iterdir()))
        return paths

    def _obtain_scale_factor(self, path_list, flag):
        max_values = np.array([-10.0, -10.0, -10.0])
        min_values = np.array([10.0, 10.0, 10.0])
        for path in path_list:
            points = self.read_2d_array_from_txt(path)
            resampled_curve = resample_3d_curve(points, self.n_points)
            line_diff = np.diff(resampled_curve, axis=0)
            max_values = np.maximum(max_values, np.max(line_diff, axis=0))
            min_values = np.minimum(min_values, np.min(line_diff, axis=0))
        scale_factor = [round(value, 4) for value in [*max_values, *min_values]]
        if flag == "mold":
            self.scale_factor_for_mold = scale_factor
        elif flag == "unload":
            self.scale_factor_for_unload = scale_factor
        else:
            raise ValueError(f"Unknown scale factor flag: {flag}")

    @staticmethod
    def read_2d_array_from_txt(line_path):
        with open(line_path, "r", encoding="utf8") as file:
            return np.array([[float(value) for value in line.split()] for line in file.readlines()])

    def _read_line_diff(self, path, scale_factor_type="unload"):
        line = self.read_2d_array_from_txt(path)
        if len(line) != self.n_points:
            line = resample_3d_curve(line, self.n_points)
        line_diff = np.diff(line, axis=0)
        scale_factor = (
            self.scale_factor_for_unload
            if scale_factor_type == "unload"
            else self.scale_factor_for_mold
        )
        for axis in range(3):
            line_diff[:, axis] = (
                line_diff[:, axis] - scale_factor[axis + 3]
            ) / (scale_factor[axis] - scale_factor[axis + 3])
        return line_diff

    @staticmethod
    def _read_section_sdf(path):
        return np.expand_dims(cv2.imread(str(path), cv2.IMREAD_UNCHANGED), axis=0)

    @staticmethod
    def _read_params(path):
        params = np.loadtxt(path, delimiter=",")
        params = np.expand_dims(np.sum(params, axis=0), axis=0)
        min_val, max_val = np.min(params[0, :3]), np.max(params[0, :3])
        params[0, :3] = (params[0, :3] - min_val) / (max_val - min_val)
        min_val, max_val = np.min(params[0, 3:]), np.max(params[0, 3:])
        params[0, 3:] = (params[0, 3:] - min_val) / (max_val - min_val)
        return params
