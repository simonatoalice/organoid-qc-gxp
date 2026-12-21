import io
import zipfile
import numpy as np
import pandas as pd
import pytest
from PIL import Image
from fastapi.testclient import TestClient
from organoid_portfolio.real_imaging.data import manifest, parse_id, pair
from organoid_portfolio.real_imaging.analysis import classical, scores, grouped_split, longitudinal
from organoid_portfolio.real_imaging.run import run
from organoid_portfolio.real_imaging.api import app, model


def fixture_archive(path):
    ids=[]
    with zipfile.ZipFile(path,'w') as z:
        for org in range(6):
            for lab in ['LabA','LabB']:
                for day in [2,30]:
                    key=f'org{org:02d}_clone_d{day:02d}_{lab}'
                    ids.append(key)
                    yy,xx=np.indices((48,64))
                    y=(xx-32)**2+(yy-24)**2<(7+day//10+org)**2
                    x=np.where(y,40+org,200+org).astype('uint8')
                    # avoid exact duplicate bytes across groups/labs/days
                    x[0,0]=org*10+day//10+(lab=='LabB')
                    b=io.BytesIO(); ext='jpg' if lab=='LabA' else 'tif'
                    Image.fromarray(x).save(b,format='JPEG' if ext=='jpg' else 'TIFF')
                    z.writestr(f'images/{key}.{ext}',b.getvalue())
                    b=io.BytesIO(); np.save(b,y.astype('uint8'))
                    z.writestr(f'masks/{key}.npy',b.getvalue())
        z.writestr('metadata.csv',pd.DataFrame({'img_id':ids}).to_csv(index=False))


def test_parse():
    assert parse_id('org64_B2A-2_d30_LabB')==('org64','B2A-2',30,'LabB')
    assert parse_id('org01_X_d12_after_LabA')[-2:]==(12,'LabA')


def test_manifest_and_split(tmp_path):
    p=tmp_path/'fixture.zip'; fixture_archive(p)
    df=manifest(p); assert len(df)==24
    with zipfile.ZipFile(p) as z:
        x,y=pair(z,df.iloc[0].to_dict())
    assert scores(y,y)['dice']==1
    assert scores(y,classical(x))['dice']>.8
    split=grouped_split(df)
    assert split.groupby('organoid_id').split.nunique().max()==1
    assert set(split.split)=={'train','val','test'}


def test_api():
    client=TestClient(app)
    assert client.get('/health').status_code==200
    assert client.post('/imaging/analyze',content=b'bad').status_code==422
    x=np.full((64,64),200,dtype='uint8'); x[20:40,20:40]=30
    b=io.BytesIO(); Image.fromarray(x).save(b,format='PNG')
    response=client.post('/imaging/analyze',content=b.getvalue())
    assert response.status_code==200
    assert response.json()['morphology']['area_px']>0


@pytest.mark.parametrize("checkpoint_state", ["missing", "corrupt"])
def test_unet_checkpoint_unavailable(tmp_path, monkeypatch, checkpoint_state):
    checkpoint = tmp_path / "weights.pt"
    if checkpoint_state == "corrupt":
        checkpoint.write_bytes(b"invalid checkpoint")
    monkeypatch.setenv("ORGANOID_IMAGING_CHECKPOINT", str(checkpoint))
    model.cache_clear()
    image = np.zeros((32, 32), dtype=np.uint8)
    image[8:24, 8:24] = 180
    with io.BytesIO() as raw:
        Image.fromarray(image).save(raw, format="PNG")
        response = TestClient(app).post("/imaging/analyze?method=unet", content=raw.getvalue())
    assert response.status_code == 503


def test_api_rejects_oversized_body():
    response = TestClient(app).post("/imaging/analyze", content=b"0" * (20 * 1024 * 1024 + 1))
    assert response.status_code == 413


@pytest.mark.parametrize("baselines_only", [False, True])
def test_end_to_end(tmp_path, baselines_only):
    p=tmp_path/'fixture.zip'; fixture_archive(p)
    out=tmp_path/'run'; run(p,out,epochs=1,official=False,baselines_only=baselines_only)
    result=pd.read_csv(out/'summary.csv')
    expected_methods = {'otsu', 'otsu_closed'}
    if not baselines_only:
        expected_methods.add('unet')
    assert set(result.model) == expected_methods
    assert len(result) == 2 * len(expected_methods)
    assert result.dice.between(0,1).all()
    assert (out/'paired_labs.csv').exists() == (not baselines_only)
    assert (out/'unet.pt').exists() == (not baselines_only)
    assert pd.read_csv(out/'excluded_acquisitions.csv').empty
    assert 'TEST FIXTURE ONLY' in (out/'run.json').read_text()


def test_invalid_mask(tmp_path):
    import pytest
    p=tmp_path/'fixture.zip'; fixture_archive(p)
    row=manifest(p).iloc[0].to_dict()
    bad=tmp_path/'bad.zip'
    with zipfile.ZipFile(p) as old, zipfile.ZipFile(bad,'w') as new:
        new.writestr(row['image_member'],old.read(row['image_member']))
        b=io.BytesIO(); np.save(b,np.ones((4,4)))
        new.writestr(row['mask_member'],b.getvalue())
    with zipfile.ZipFile(bad) as z, pytest.raises(ValueError):
        pair(z,row)


def test_split_hash_mismatch_stops_before_training(tmp_path):
    archive = tmp_path / "fixture.zip"
    fixture_archive(archive)
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="Split hash mismatch"):
        run(archive, output, epochs=1, official=False, expected_split_sha256="0" * 64)
    assert (output / "splits.csv").exists()
    assert not (output / "unet.pt").exists()


def test_cross_split_duplicate(tmp_path):
    import pytest
    p=tmp_path/'fixture.zip'; fixture_archive(p)
    df=manifest(p).assign(sha256='same')
    with pytest.raises(ValueError,match='cross splits'):
        grouped_split(df)


def test_assay_mapping(tmp_path):
    from openpyxl import Workbook
    from organoid_portfolio.real_imaging.assays import inventory,extract,contrasts
    w=Workbook(); s=w.active; s.title='fixture'; s['A1']=3; s['A2']=2
    p=tmp_path/'fixture.xlsx'; w.save(p)
    m=tmp_path/'mapping.csv'
    pd.DataFrame([['fixture','A1','b1','s1','DMSO','lactate','relative'],
                  ['fixture','A2','b1','s2','treated','lactate','relative']],
        columns=['sheet','cell','batch_id','sample_id','group','endpoint','unit']).to_csv(m,index=False)
    assert inventory(p)[0]['sheet']=='fixture'
    d=extract(p,m); assert contrasts(d,'DMSO').difference.iloc[0]==-1
