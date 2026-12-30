"""零 MXNet 依赖的人脸数据集读取器（直接解析 InsightFace train.rec / train.idx）。"""

import io
import os
import struct
from typing import Dict, List, Optional, Tuple

from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.datasets import ImageFolder

_RECORDIO_MAGIC = 0xCED7230A


class PureRecordIO:
    """纯 Python 解析 MXNet IndexedRecordIO（按 worker 懒打开文件句柄，多进程安全）。"""

    def __init__(self, idx_path: str, rec_path: str):
        self.rec_path = rec_path
        self.offsets: Dict[int, int] = {}
        with open(idx_path, "r", encoding="utf-8") as f:
            for line in f:
                k, v = line.strip().split("\t")
                self.offsets[int(k)] = int(v)
        self._fp = None

    def _get_fp(self):
        if self._fp is None:
            self._fp = open(self.rec_path, "rb")
        return self._fp

    def read_idx(self, idx: int) -> bytes:
        fp = self._get_fp()
        fp.seek(self.offsets[idx])
        chunks: List[bytes] = []
        while True:
            hdr = fp.read(8)
            if len(hdr) < 8:
                raise EOFError(f"Unexpected EOF reading record idx={idx}")
            magic, lrecord = struct.unpack("<II", hdr)
            if magic != _RECORDIO_MAGIC:
                raise ValueError(f"Invalid RecordIO magic {hex(magic)} at idx={idx}")
            cflag = (lrecord >> 29) & 7
            length = lrecord & ((1 << 29) - 1)
            payload = fp.read(length)
            pad = (4 - (length % 4)) % 4
            if pad:
                fp.seek(pad, os.SEEK_CUR)
            chunks.append(payload)
            if cflag in (0, 3):
                break
        return b"".join(chunks)

    @staticmethod
    def unpack(buf: bytes) -> Tuple[int, Tuple[float, ...], bytes]:
        flag, label, _, _ = struct.unpack_from("<IfQQ", buf, 0)
        if flag > 0:
            labels = struct.unpack_from(f"<{flag}f", buf, 24)
            img_bytes = buf[24 + 4 * flag :]
        else:
            labels = (label,)
            img_bytes = buf[24:]
        return flag, labels, img_bytes

    def close(self) -> None:
        if self._fp is not None:
            self._fp.close()
            self._fp = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_fp"] = None
        return state


class FaceRecordDataset(Dataset):
    """直接读取 faces_webface_112x112 下的 train.rec + train.idx。"""

    def __init__(self, root_dir: str, transform: Optional[transforms.Compose] = None):
        super().__init__()
        self.root_dir = root_dir
        self.transform = transform or transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
        idx_path = os.path.join(root_dir, "train.idx")
        rec_path = os.path.join(root_dir, "train.rec")
        self.record = PureRecordIO(idx_path, rec_path)

        # 读取 key=0 元数据：header0 = (img_end, id_end)
        if 0 in self.record.offsets:
            flag, labels, _ = self.record.unpack(self.record.read_idx(0))
            if flag >= 2:
                img_end, id_end = int(labels[0]), int(labels[1])
                self.img_indices = list(range(1, img_end))
                self.num_classes = id_end - img_end
            else:
                self.img_indices = sorted(k for k in self.record.offsets if k != 0)
                self.num_classes = self._read_property_classes(root_dir)
        else:
            self.img_indices = sorted(self.record.offsets.keys())
            self.num_classes = self._read_property_classes(root_dir)

        # 初始化完立刻关闭句柄，防止多进程 worker 共享文件偏移
        self.record.close()

    @staticmethod
    def _read_property_classes(root_dir: str) -> int:
        prop_path = os.path.join(root_dir, "property")
        if os.path.exists(prop_path):
            with open(prop_path, "r", encoding="utf-8") as f:
                return int(f.read().strip().split(",")[0])
        raise ValueError(f"Cannot infer num_classes from {root_dir}")

    def __len__(self) -> int:
        return len(self.img_indices)

    def __getitem__(self, index: int):
        raw = self.record.read_idx(self.img_indices[index])
        _, labels, img_bytes = self.record.unpack(raw)
        label = int(labels[0])
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, torch.tensor(label, dtype=torch.long)


def build_train_dataset(root_dir: str) -> Tuple[Dataset, int]:
    """返回 (dataset, num_classes)，优先读 RecordIO，否则退化为 ImageFolder。"""
    rec_path = os.path.join(root_dir, "train.rec")
    idx_path = os.path.join(root_dir, "train.idx")
    if os.path.exists(rec_path) and os.path.exists(idx_path):
        ds = FaceRecordDataset(root_dir)
        return ds, ds.num_classes

    transform = transforms.Compose([
        transforms.Resize((112, 112)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    ds = ImageFolder(root_dir, transform=transform)
    return ds, len(ds.classes)
