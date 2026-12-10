"""Smoke test. Run from the project folder: python tests/test_api.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient
import numpy as np
from app.main import app

c=TestClient(app)
assert c.get('/health').json()['status']=='ok'
p=c.get('/demo/presets').json()
r=p['replay'][0]['reading']
# Browser JSON POST CORS: successful preflight and actual request return the
# explicit local development origin, while an unlisted origin gets no grant.
allowed_origin='http://localhost:3000'
preflight=c.options('/api/predict',headers={
    'Origin':allowed_origin,
    'Access-Control-Request-Method':'POST',
    'Access-Control-Request-Headers':'content-type',
})
assert preflight.status_code==200,preflight.text
assert preflight.headers.get('access-control-allow-origin')==allowed_origin
assert 'POST' in preflight.headers.get('access-control-allow-methods','')
assert 'content-type' in preflight.headers.get('access-control-allow-headers','').lower()
cors_call=c.post('/api/predict',json={**p['replay'][0]['reading'],'device_id':'cors-allowed'},headers={'Origin':allowed_origin})
assert cors_call.status_code==200,cors_call.text
assert cors_call.headers.get('access-control-allow-origin')==allowed_origin
blocked_origin='https://not-allowed.example'
blocked_preflight=c.options('/api/predict',headers={
    'Origin':blocked_origin,
    'Access-Control-Request-Method':'POST',
    'Access-Control-Request-Headers':'content-type',
})
assert blocked_preflight.status_code==400,blocked_preflight.text
assert 'access-control-allow-origin' not in blocked_preflight.headers
blocked_call=c.post('/api/predict',json={**p['replay'][0]['reading'],'device_id':'cors-blocked'},headers={'Origin':blocked_origin})
assert blocked_call.status_code==200,blocked_call.text
assert 'access-control-allow-origin' not in blocked_call.headers
neutral=[q for r0 in p['calibration'] for q in [r0]*60]
assert c.get('/demo').status_code==200
assert c.get('/regression').status_code==410
assert c.post('/api/predict-time',json=r).status_code==410
assert c.post('/predict',json={'reading':{}}).status_code==422
assert c.post('/predict',json={**r,'TVOC[ppb]':-1}).status_code==422
assert c.post('/predict',json={**r,'Temperature[C]':-0.1}).json()['detail']=='Invalid Temperature[C]; enter a value from 0 to 50 °C.'
assert c.post('/predict',json={**r,'Temperature[C]':50.1}).status_code==422
assert c.post('/predict/batch',json={'readings':[r]*1801}).status_code==413
assert c.post('/api/predict',json={**r,'device':'default'}).json()['decision_valid'] is False
assert c.get('/predict',params={**r,'device_id':'get'}).status_code==200
assert c.post('/devices/default/reset').json()['readings_dropped']==1
ordered=neutral+[item['reading'] for item in p['replay'] for _ in range(60)]
a=c.post('/api/classify',json={'readings':ordered,'device_id':'batch'}).json()
outputs=[row['stage'] for row in a['results'] if row['decision_state']=='new_minute']
assert outputs==['Safe','Safe','Safe','Safe','Elevated','Pre-fire','Pre-fire','Fire','Fire'],outputs
# Temperature is accepted only for API-shape compatibility and cannot change model results.
ordered_hot=[{**reading,'Temperature[C]':35.0} for reading in ordered]
hot=c.post('/api/classify',json={'readings':ordered_hot,'device_id':'hot'}).json()
assert all(row['stage_scores'] is None if base['stage_scores'] is None else np.allclose(list(row['stage_scores'].values()),list(base['stage_scores'].values()),rtol=0,atol=1e-12) for row,base in zip(hot['results'],a['results']))
assert [row['stage'] for row in hot['results']]==[row['stage'] for row in a['results']]
assert all(0 <= item['reading']['Temperature[C]'] <= 50 for item in p['replay'])
assert all(0 <= row['Temperature[C]'] <= 50 for row in p['calibration'])
assert a['results'][178]['decision_state']=='calibrating'
assert a['results'][179]['decision_state']=='awaiting_first_minute'
assert a['results'][239]['decision_state']=='new_minute'
assert a['results'][240]['decision_state']=='holding_last_minute'
# A mixed batch/single stream yields the same decisions as one large batch.
x=c.post('/predict/batch',json={'readings':ordered[:181],'device_id':'stream'}).json()['results']
x.append(c.post('/classify',json={'reading':ordered[181],'device_id':'stream'}).json())
x.extend(c.post('/predict/batch',json={'readings':ordered[182:],'device_id':'stream'}).json()['results'])
assert [r['stage'] for r in x]==[r['stage'] for r in a['results']]
assert [r['decision_state'] for r in x]==[r['decision_state'] for r in a['results']]
for _ in range(2):
    response=c.post('/predict/batch',json={'readings':[r]*1200,'device_id':'stream'}).json()
assert response['readings_in_buffer']==1800 and response['calibration_rows']==180
assert c.get('/devices/stream').json()['readings_seen_by_device']==len(ordered)+2400
assert c.get('/devices/missing').json()['readings_seen_by_device']==0
print('PASS: health, all legacy paths tested across methods, warmup, mixed streaming/batch parity, device isolation/reset, temperature validation/invariance, and replay sequence.')
