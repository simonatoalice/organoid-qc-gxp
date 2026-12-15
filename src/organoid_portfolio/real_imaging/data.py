"""Read and validate the versioned Zenodo archive without extracting it."""
from __future__ import annotations
import hashlib
import io
import re
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath
import numpy as np
import pandas as pd
from PIL import Image
from skimage.color import rgb2gray
from skimage.util import img_as_float

URL = 'https://zenodo.org/records/10301912/files/data.zip?download=1'
MD5 = '53e6b41af957ac33c03b927e0fbe69aa'
DOI = '10.5281/zenodo.10301912'


def digest(path: Path, algorithm: str = 'sha256') -> str:
    h = hashlib.new(algorithm)
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def verify(path: Path) -> None:
    if digest(path, 'md5') != MD5:
        raise ValueError('Archive differs from the published Zenodo MD5')


def download(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        verify(path)
        return
    temp = path.with_suffix('.part')
    with urllib.request.urlopen(URL, timeout=60) as response, temp.open('wb') as f:
        for chunk in iter(lambda: response.read(1024 * 1024), b''):
            f.write(chunk)
    verify(temp)
    temp.replace(path)


def image_array(raw: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(raw)) as im:
        if getattr(im, 'n_frames', 1) != 1:
            raise ValueError('Expected one image plane')
        a = np.asarray(im)
    if a.ndim == 3 and a.shape[-1] in (3, 4):
        a = rgb2gray(a[..., :3])
    elif a.ndim == 2:
        a = img_as_float(a)
    else:
        raise ValueError(f'Unsupported image shape: {a.shape}')
    a = a.astype(np.float32)
    if not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
        raise ValueError('Expected finite intensity in [0,1]')
    return a


def pair(z: zipfile.ZipFile, row: dict) -> tuple[np.ndarray, np.ndarray]:
    x = image_array(z.read(row['image_member']))
    y = np.load(io.BytesIO(z.read(row['mask_member'])), allow_pickle=False)
    if x.shape != y.shape or not np.isin(y, [0, 1]).all():
        raise ValueError('Mask shape or binary values invalid')
    if not y.any() or y.all():
        raise ValueError('Empty or full reference mask')
    return x, y.astype(bool)


def parse_id(value: str) -> tuple[str, str, int, str]:
    # Day-12 suffixes may occur around the laboratory token. Preserve full ID.
    m = re.fullmatch(r'(org\d+)_(.+?)_d(\d+)(.*)', value, re.I)
    if not m:
        raise ValueError(f'Unexpected image ID: {value}')
    labs = re.findall(r'Lab[AB]', m[4], re.I)
    if len(labs) != 1:
        raise ValueError(f'Unexpected lab token: {value}')
    return m[1].lower(), m[2], int(m[3]), 'Lab' + labs[0][-1].upper()


def manifest(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if not n.endswith('/')]
        if len(names) != len(set(names)):
            raise ValueError('Duplicate ZIP member names')
        tables = []
        for n in names:
            if n.lower().endswith('.csv') and '__MACOSX' not in n:
                for sep in (',', ';', '\t'):
                    try:
                        df = pd.read_csv(io.BytesIO(z.read(n)), sep=sep,
                                         encoding='utf-8-sig')
                    except pd.errors.ParserError:
                        continue
                    df.columns = df.columns.str.strip()
                    if 'img_id' in df.columns:
                        tables.append((n, df))
                        break
        if len(tables) != 1:
            raise ValueError('Expected exactly one CSV with img_id; inspect ZIP')
        source, df = tables[0]
        if df.img_id.isna().any() or df.img_id.duplicated().any():
            raise ValueError('Null or duplicate img_id')
        index: dict[tuple[str, str], list[str]] = {}
        for n in names:
            p = PurePosixPath(n)
            if '__MACOSX' in n or p.name.startswith('._'):
                continue
            index.setdefault((p.stem, p.suffix.lower()), []).append(n)
        rows = []
        for raw in df.img_id:
            key = str(raw).strip()
            org, clone, day, lab = parse_id(key)
            files = [n for ext in ('.jpg', '.jpeg', '.tif', '.tiff')
                     for n in index.get((key, ext), [])]
            masks = index.get((key, '.npy'), [])
            if len(files) != 1 or len(masks) != 1:
                raise ValueError(f'{key}: expected one image and one mask')
            rows.append(dict(img_id=key, organoid_id=org, clone=clone,
                             day=day, lab=lab, image_member=files[0],
                             mask_member=masks[0], source_table=source))
        result = pd.DataFrame(rows).sort_values('img_id').reset_index(drop=True)
        if result.img_id.duplicated().any():
            raise ValueError('Duplicate IDs after normalization')
        if result.groupby('organoid_id').clone.nunique().max() != 1:
            raise ValueError('Inconsistent clone assignment')
        return result
