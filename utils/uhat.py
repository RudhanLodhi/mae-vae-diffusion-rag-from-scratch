"""UHaT handwritten Urdu characters (28 x 28, grayscale)
"""
from pathlib import Path
import urllib.request
import zipfile
import numpy as np
import torch
from PIL import Image
from utils.config import UHAT_ROOT

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _find_split_dir(root, kind, split):
    """find the folder whose name mentions both `kind` ('char'/'digit') and
    `split` ('train'/'test') and that contains one sub-folder per class
    
    Args:
        root (str or Path): the root folder under which to search
        kind (str): 'char' or 'digit'
        split (str): 'train' or 'test'

    Returns:
        Path: path to the folder containing the split data
    """
    for d in sorted(Path(root).rglob("*")):
        name = d.name.lower()
        if d.is_dir() and kind in name and split in name:
            if any(c.is_dir() for c in d.iterdir()):
                return d
    found = [str(d) for d in Path(root).rglob("*") if d.is_dir()][:20]
    raise FileNotFoundError(f"No '{kind}'/'{split}' folder under {root}. Folders seen: {found}")


def load_uhat_characters(root=UHAT_ROOT, split="train", class_names=None):
    """returns images (N, 1, 28, 28) float32 in [0, 1] with WHITE strokes on a
    BLACK background, labels (N,) int64, and the list of class names
    pass the training class_names when loading 'test' so labels match

    Args:
        root (str or Path): the root folder under which to search
        split (str): 'train' or 'test'
        class_names (list of str): the class names to use (if None, will be
            inferred from the folder names in the split folder)

    Returns:
        torch.Tensor: x of shape (N, 1, 28, 28),
        torch.Tensor: y of shape (N,),
        list of str: the class names in order of their label
    """
    root = Path(root)
    if not root.exists() or not any(root.iterdir()):
        root.mkdir(parents=True, exist_ok=True)
        zip_path = root.parent / "uhat.zip"
        url = "https://zenodo.org/records/3670611/files/data.zip?download=1"
        urllib.request.urlretrieve(url, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(root)
        zip_path.unlink()
    split_dir = _find_split_dir(root, "char", split)
    if class_names is None:
        class_names = sorted(c.name.lower() for c in split_dir.iterdir() if c.is_dir())
    index = {name: i for i, name in enumerate(class_names)}
    images, labels = [], []
    for cdir in sorted(split_dir.iterdir()):
        if not cdir.is_dir() or cdir.name.lower() not in index:
            continue
        for f in sorted(cdir.iterdir()):
            if f.suffix.lower() in IMG_EXT:
                im = Image.open(f).convert("L").resize((28, 28))
                images.append(np.asarray(im, dtype=np.float32) / 255.0)
                labels.append(index[cdir.name.lower()])
    x = torch.from_numpy(np.stack(images)).unsqueeze(1)
    # make polarity consistent: if most pixels are bright, the background is
    # white, so invert to get white strokes on black
    flip = x.mean(dim=(1, 2, 3)) > 0.5
    x[flip] = 1.0 - x[flip]
    y = torch.tensor(labels, dtype=torch.long)
    return x, y, class_names
