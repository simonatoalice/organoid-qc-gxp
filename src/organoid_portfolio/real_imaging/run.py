"""Reproducible CLI. Run with python -m organoid_portfolio.real_imaging.run."""
from __future__ import annotations
import argparse
import hashlib
import json
import platform
import zipfile
from importlib.metadata import version
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .data import DOI, download, verify, digest, manifest, pair
from .analysis import classical, qc, morphology, scores, grouped_split, summary, longitudinal
from .model import train, load_model, predict


def audit(path, out, official=True):
    if official:
        verify(path)
    df = manifest(path)
    if official and (len(df) < 1400 or df.organoid_id.nunique() != 64):
        raise ValueError('Unexpected dataset cardinality; inspect original CSV')
    rows = []
    with zipfile.ZipFile(path) as z:
        for row in df.to_dict('records'):
            try:
                x, y = pair(z, row)
                metrics = qc(x)
                if metrics['constant']:
                    raise ValueError('Constant image')
                rows.append(dict(**row, **metrics, qc_pass=True, issue='',
                                 sha256=hashlib.sha256(z.read(row['image_member'])).hexdigest()))
            except Exception as e:
                rows.append(dict(**row, qc_pass=False, issue=f'{type(e).__name__}: {e}'))
    checked = pd.DataFrame(rows)
    checked.to_csv(out/'audit.csv', index=False)
    if not checked.qc_pass.all():
        raise ValueError('Audit failures: see audit.csv; no silent exclusion')
    return checked


def prepare_split(audited, out, seed, official):
    """Keep the original audit and record the known ambiguous TIFFs separately."""
    excluded = audited.iloc[:0]
    if official:
        duplicate_hash = '526cc7d03c93d1f598e0488fa70436b2c60dfcb72793722149feaf6df05612f4'
        excluded = audited[audited.sha256 == duplicate_hash]
        expected = {f'org{number:02d}_wt2D_d05_LabB' for number in range(1, 17)}
        if set(excluded.img_id) != expected or len(excluded) != len(expected):
            raise ValueError('The audited duplicate group differs from the documented exclusions')
    candidates = audited.drop(index=excluded.index)
    if candidates.organoid_id.nunique() != audited.organoid_id.nunique():
        raise ValueError('Exclusion removed an entire organoid')
    splits = grouped_split(candidates, seed)
    excluded.assign(exclusion_reason='identical_tiff_with_discordant_masks').to_csv(
        out/'excluded_acquisitions.csv', index=False)
    splits.to_csv(out/'splits.csv', index=False)
    splits.groupby(['split','lab','clone']).size().rename('images').to_csv(out/'counts.csv')
    return splits


def run(path: Path, out: Path, epochs=8, seed=42, official=True, baselines_only=False,
        expected_split_sha256=None):
    # Fresh output prevents stale checkpoints or results masquerading as current.
    out.mkdir(parents=True, exist_ok=False)
    info = dict(source=DOI if official else 'TEST FIXTURE ONLY',
                archive_sha256=digest(path), seed=seed, epochs=epochs,
                python=platform.python_version(),
                packages={p:version(p) for p in ['numpy','pandas','scipy',
                    'scikit-image','Pillow','torch','matplotlib']},
                split_unit='organoid_id', train_lab='LabA',
                mode='baselines' if baselines_only else 'full', status='started')
    (out/'run.json').write_text(json.dumps(info, indent=2))
    audited = audit(path, out, official)
    df = prepare_split(audited, out, seed, official)
    info.update(images=len(df), organoids=df.organoid_id.nunique(),
                excluded_images=len(audited)-len(df), split_sha256=digest(out/'splits.csv'))
    (out/'run.json').write_text(json.dumps(info,indent=2))
    if expected_split_sha256 is not None and info['split_sha256'] != expected_split_sha256:
        raise ValueError(f"Split hash mismatch: {info['split_sha256']} != {expected_split_sha256}")
    test = df[df.split == 'test']
    if set(test.lab) != {'LabA','LabB'}:
        raise ValueError('Both labs required in held-out test')
    model = None
    if not baselines_only:
        history = train(path, df, out/'unet.pt', epochs, seed)
        pd.DataFrame(history).to_csv(out/'history.csv', index=False)
        model = load_model(out/'unet.pt')
    rows = []
    with zipfile.ZipFile(path) as z:
        for idx, row in enumerate(test.to_dict('records')):
            x, y = pair(z, row)
            methods = {'otsu': classical(x), 'otsu_closed': classical(x, 'otsu_closed')}
            if model is not None:
                methods['unet'] = predict(model, x)
            for name, pred in methods.items():
                gt, est = morphology(y), morphology(pred)
                rows.append(dict(img_id=row['img_id'], organoid_id=row['organoid_id'],
                                 clone=row['clone'], day=row['day'], lab=row['lab'],
                                 model=name, **scores(y,pred),
                                 **{'gt_'+k:v for k,v in gt.items()},
                                 **{'pred_'+k:v for k,v in est.items()}))
            if idx < 6:
                panels = {'Image': x, 'Reference': y, **methods}
                fig, axes = plt.subplots(1,len(panels),figsize=(2.5*len(panels),3))
                for ax, (title, a) in zip(axes, panels.items()):
                    ax.imshow(a,cmap='gray'); ax.set_title(title); ax.axis('off')
                fig.tight_layout(); fig.savefig(out/f'example_{idx}.png'); plt.close(fig)
    result = pd.DataFrame(rows)
    result.to_csv(out/'metrics_per_image.csv', index=False)
    summary(result,seed).to_csv(out/'summary.csv',index=False)
    if baselines_only:
        info.update(status='complete')
        (out/'run.json').write_text(json.dumps(info,indent=2))
        return
    growth = longitudinal(result)
    growth.to_csv(out/'growth.csv',index=False)
    # Paired domain comparison on exactly matched organoid/day, excluding day 12.
    paired = growth.pivot(index=['model','organoid_id','day'],columns='lab',values='dice').dropna()
    paired['delta_B_minus_A'] = paired.LabB-paired.LabA
    paired.to_csv(out/'paired_labs.csv')
    paired.groupby(['model','organoid_id']).delta_B_minus_A.mean().to_csv(out/'paired_organoids.csv')
    for lab, sub in growth[growth.model=='unet'].groupby('lab'):
        fig, ax = plt.subplots(figsize=(7,4))
        for _, g in sub.groupby('organoid_id'):
            ax.plot(g.day,g.pred_area_fraction_relative,alpha=.5)
        ax.set(xlabel='Day',ylabel='Area fraction / first observation',title=f'Held-out U-Net: {lab}')
        fig.tight_layout(); fig.savefig(out/f'growth_{lab}.png'); plt.close(fig)
    info.update(status='complete',images=len(df),organoids=df.organoid_id.nunique(),
                checkpoint_sha256=digest(out/'unet.pt'))
    (out/'run.json').write_text(json.dumps(info,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['download','audit','baselines','run'])
    parser.add_argument('--archive',type=Path,default=Path('data/real/brain_organoids/data.zip'))
    parser.add_argument('--out',type=Path,default=Path('reports/real_imaging/run01'))
    parser.add_argument('--epochs',type=int,default=8)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--expected-split-sha256', help='Abort before training or evaluation if the split differs')
    args=parser.parse_args()
    if args.command=='download':
        download(args.archive)
    elif args.command=='audit':
        args.out.mkdir(parents=True,exist_ok=False)
        audit(args.archive,args.out)
    else:
        run(args.archive,args.out,args.epochs,args.seed,baselines_only=args.command=='baselines',
            expected_split_sha256=args.expected_split_sha256)

if __name__=='__main__':
    main()
