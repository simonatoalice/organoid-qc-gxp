"""Separate API for the real imaging task; does not modify the V1 API."""
import os
from functools import lru_cache
from pathlib import Path
from pickle import UnpicklingError
from fastapi import FastAPI, HTTPException, Request
import numpy as np
from .data import image_array
from .analysis import morphology, qc, classical
from .model import load_model, predict

app = FastAPI(title='Organoid Imaging Research Demo')

@lru_cache(maxsize=1)
def model():
    return load_model(Path(os.environ['ORGANOID_IMAGING_CHECKPOINT']))

@app.get('/health')
def health():
    return {'status':'ok','scope':'research demo; not biologically validated'}

@app.post('/imaging/analyze')
async def analyze(request: Request, method: str='otsu'):
    if method not in ('otsu','otsu_closed','unet'):
        raise HTTPException(422,'Unknown method')
    buf=bytearray()
    async for chunk in request.stream():
        if len(buf) + len(chunk) > 20 * 1024 * 1024:
            raise HTTPException(413,'Maximum 20 MiB')
        buf.extend(chunk)
    try:
        x=image_array(bytes(buf))
        if x.size>4_000_000 or np.ptp(x)==0:
            raise ValueError('Image too large or constant')
    except Exception as e:
        raise HTTPException(422,'Invalid image') from e
    if method=='unet':
        try:
            pred=predict(model(),x)
        except (KeyError, OSError, RuntimeError, EOFError, ValueError, UnpicklingError) as e:
            raise HTTPException(503,'Checkpoint unavailable') from e
    else:
        pred=classical(x,method)
    props={k:None if isinstance(v,float) and not np.isfinite(v) else v
           for k,v in morphology(pred).items()}
    return {'method':method,'qc':qc(x),'morphology':props,
            'warning':'2D pixel measurements; not a health or drug-response prediction'}
