from pathlib import Path
from typing import List, Optional
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T


class EmojiDataset(Dataset):
    def __init__(
        self,
        images_folder: str,
        grayscale: bool = False,
        max_samples: Optional[int] = None,
        transform: Optional[T.Compose] = None,
    ):
        self.root_dir = Path(images_folder)
        self.grayscale = grayscale

        self.file_list: List[Path] = sorted(self.root_dir.glob("*.png"))
        if max_samples is not None:
            self.file_list = self.file_list[:max_samples]

        if not self.file_list:
            raise FileNotFoundError(f"No PNG images found in {images_folder}")

        if transform is None:
            self.transform = self._default_transform()
        else:
            self.transform = transform

    def _default_transform(self) -> T.Compose:
        transforms_list = [T.Resize((64, 64))]
        if self.grayscale:
            transforms_list.append(T.Grayscale(num_output_channels=1))
        transforms_list.append(T.ToTensor())
        if self.grayscale:
            transforms_list.append(T.Normalize((0.5,), (0.5,)))
        else:
            transforms_list.append(T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)))
        return T.Compose(transforms_list)

    def __len__(self) -> int:
        return len(self.file_list)

    def __getitem__(self, idx: int) -> torch.Tensor:
        img_path = self.file_list[idx]
        img = Image.open(img_path).convert("RGBA")
        img = Image.alpha_composite(Image.new("RGBA", img.size, (255,255,255,255)), img).convert("RGB")
        if self.grayscale:
            img = img.convert("L")
        if self.transform:
            img = self.transform(img)
        return img

