"""Optional, human-audited extraction of published assay values from XLSX.
No assumed worksheet names or invented experimental identifiers.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from .data import digest


def inventory(path: Path) -> list[dict]:
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        return [dict(sheet=s.title, rows=s.max_row, columns=s.max_column,
                     preview=[[str(v) if v is not None else '' for v in row]
                              for row in s.iter_rows(max_row=min(s.max_row or 10,10),
                                                     max_col=min(s.max_column or 12,12),
                                                     values_only=True)]) for s in book]
    finally:
        book.close()


def extract(path: Path, mapping: Path) -> pd.DataFrame:
    fields = ['sheet','cell','batch_id','sample_id','group','endpoint','unit']
    m = pd.read_csv(mapping,dtype=str,keep_default_na=False)
    if not set(fields).issubset(m.columns) or m.empty:
        raise ValueError('Mapping missing required columns or rows')
    if (m[fields].apply(lambda s:s.str.strip())=='').any().any():
        raise ValueError('Missing source or experimental identity')
    if m.duplicated(['sheet','cell']).any() or m.duplicated(
            ['batch_id','sample_id','endpoint']).any():
        raise ValueError('Duplicate source cell or biological sample/endpoint')
    if m.groupby('endpoint').unit.nunique().max()!=1:
        raise ValueError('Mixed endpoint units')
    book=load_workbook(path,read_only=True,data_only=True)
    try:
        vals=[]
        for row in m.to_dict('records'):
            v=book[row['sheet']][row['cell']].value
            if isinstance(v,bool) or not isinstance(v,(int,float)) or not np.isfinite(v):
                raise ValueError(f'Non-numeric cell: {row["sheet"]}/{row["cell"]}')
            vals.append(v)
    finally:
        book.close()
    return m.assign(value=vals,workbook_sha256=digest(path))


def contrasts(df: pd.DataFrame, control: str) -> pd.DataFrame:
    # Average within each documented batch; no pooled cell-level inference.
    means=df.groupby(['endpoint','unit','batch_id','group']).value.mean().unstack('group')
    if control not in means:
        raise ValueError('Control not found')
    rows=[]
    for group in means.columns:
        if group==control:
            continue
        for (endpoint,unit,batch),r in means.iterrows():
            if pd.notna(r[control]) and pd.notna(r[group]):
                rows.append(dict(endpoint=endpoint,unit=unit,batch_id=batch,
                                 treatment=group,control=control,
                                 difference=r[group]-r[control]))
    if not rows:
        raise ValueError('No documented within-batch contrasts')
    return pd.DataFrame(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('workbook',type=Path)
    p.add_argument('--mapping',type=Path)
    p.add_argument('--control',default='DMSO')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=False)
    (a.out/'inventory.json').write_text(json.dumps(inventory(a.workbook),indent=2))
    if a.mapping:
        d=extract(a.workbook,a.mapping)
        d.to_csv(a.out/'mapped_values.csv',index=False)
        c=contrasts(d,a.control)
        c.to_csv(a.out/'batch_contrasts.csv',index=False)
        c.groupby(['endpoint','unit','treatment']).difference.agg(
            ['count','mean','std']).to_csv(a.out/'descriptive_summary.csv')

if __name__=='__main__':
    main()
