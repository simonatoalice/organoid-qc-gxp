"""QC, segmentation baselines, grouped evaluation and longitudinal features."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.ndimage import laplace
from skimage.filters import threshold_otsu, gaussian
from skimage.measure import label, regionprops, perimeter_crofton
from skimage.morphology import closing, disk
from scipy.ndimage import binary_fill_holes


def largest(mask: np.ndarray) -> np.ndarray:
    labels = label(mask)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    if sizes.max() == 0:
        return np.zeros_like(mask, dtype=bool)
    return labels == sizes.argmax()


def classical(x: np.ndarray, method: str = 'otsu') -> np.ndarray:
    if np.ptp(x) == 0:
        return np.zeros_like(x, dtype=bool)
    smooth = gaussian(x, sigma=2, preserve_range=True)
    # Fixed prior: organoid darker than background, no test-mask selection.
    pred = smooth < threshold_otsu(smooth)
    if method == 'otsu_closed':
        pred = binary_fill_holes(closing(pred, disk(5)))
    elif method != 'otsu':
        raise ValueError(method)
    return largest(pred)


def qc(x: np.ndarray) -> dict:
    return dict(height=x.shape[0], width=x.shape[1],
                mean_intensity=float(x.mean()), contrast=float(x.std()),
                laplacian_var=float(laplace(x).var()),
                dark_fraction=float((x <= .01).mean()),
                bright_fraction=float((x >= .99).mean()),
                constant=bool(np.ptp(x) == 0))


def morphology(mask: np.ndarray) -> dict:
    area = int(mask.sum())
    if not area:
        return dict(area_px=0, area_fraction=0., perimeter_px=0.,
                    circularity=np.nan, eccentricity=np.nan, solidity=np.nan)
    main = largest(mask)
    p = float(perimeter_crofton(main, directions=4))
    r = regionprops(main.astype(np.uint8))[0]
    return dict(area_px=area, area_fraction=area / mask.size,
                perimeter_px=p, circularity=float(4*np.pi*r.area/p**2)
                if p else np.nan, eccentricity=float(r.eccentricity),
                solidity=float(r.solidity))


def scores(y: np.ndarray, pred: np.ndarray) -> dict:
    tp = int(np.logical_and(y, pred).sum())
    a, b = int(y.sum()), int(pred.sum())
    return dict(dice=2*tp/(a+b) if a+b else 1.,
                iou=tp/(a+b-tp) if a+b-tp else 1.,
                precision=tp/b if b else 0., recall=tp/a if a else 0.,
                area_rel_error=abs(b-a)/a if a else np.nan)


def grouped_split(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    # Split by organoid; clone-balanced where feasible. Not donor-disjoint.
    groups = df[['organoid_id', 'clone']].drop_duplicates()
    if groups.organoid_id.duplicated().any():
        raise ValueError('One organoid has multiple clone labels')
    rng = np.random.default_rng(seed)
    assignment = {}
    for _, sub in groups.groupby('clone', sort=True):
        ids = rng.permutation(sorted(sub.organoid_id))
        n = len(ids)
        if n < 3:
            raise ValueError('Need >=3 organoids per clone for this split')
        n_hold = max(1, round(n*.2))
        for i, key in enumerate(ids):
            assignment[key] = ('test' if i < n_hold else 'val'
                               if i < 2*n_hold else 'train')
    result = df.assign(split=df.organoid_id.map(assignment))
    if result.groupby('organoid_id').split.nunique().max() != 1:
        raise AssertionError('Group leakage')
    if 'sha256' in result and result.groupby('sha256').split.nunique().max() > 1:
        raise ValueError('Identical image bytes cross splits; investigate')
    return result


def summary(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    rows = []
    for (model, lab), sub in df.groupby(['model', 'lab']):
        means = sub.groupby('organoid_id')[['dice', 'iou', 'area_rel_error']].mean()
        rng = np.random.default_rng(seed)
        v = means.dice.to_numpy()
        boot = rng.choice(v, size=(2000, len(v)), replace=True).mean(axis=1)
        lo, hi = np.quantile(boot, [.025, .975])
        rows.append(dict(model=model, lab=lab, images=len(sub),
                         organoids=len(v), dice=means.dice.mean(),
                         dice_ci_low=lo, dice_ci_high=hi,
                         iou=means.iou.mean(),
                         area_rel_error=means.area_rel_error.mean()))
    return pd.DataFrame(rows)


def longitudinal(df: pd.DataFrame) -> pd.DataFrame:
    # Avoid day-12 plate transition and duplicate same-day observations.
    data = df.loc[df.day != 12].copy()
    rows = []
    for _, sub in data.groupby(['model', 'organoid_id', 'lab']):
        sub = sub.sort_values('day').copy()
        if sub.day.duplicated().any():
            raise ValueError('Multiple observations per day outside day 12')
        for col in ('pred_area_fraction', 'gt_area_fraction'):
            first = sub[col].iloc[0]
            sub[col + '_relative'] = sub[col] / first if first > 0 else np.nan
            sub[col + '_rate'] = sub[col].diff() / sub.day.diff()
        rows.append(sub)
    return pd.concat(rows, ignore_index=True) if rows else data
