"""Sniffy API. Start from the project folder with: python -m uvicorn app.main:app --port 8000"""
from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from .core import ACTIVE, CAL_MIN, IDX, MINUTE, SENSORS, STAGES, features, minute_median, stage_ids

HERE = Path(__file__).resolve().parent
DETECTOR_PATH = Path(os.environ.get('DETECTOR_PATH', HERE.parent / 'model' / 'sniffy_detector.joblib'))
BUFFER_MAX = 1800
DEVICE_MAX = 256
CAL_ROWS = CAL_MIN * MINUTE
EXCLUDED = [c for c in SENSORS if c not in ACTIVE] + ['UTC', 'CNT']
DISCLAIMER = 'Academic demo trained on synthetic replays. Not a fire alarm or an estimate of time to fire.'
app = FastAPI(title='Sniffy API',version='4.0.0',description=DISCLAIMER)
DEFAULT_CORS_ORIGINS = (
    'http://localhost:3000',
    'http://localhost:5173',
    'http://127.0.0.1:3000',
    'http://127.0.0.1:5173',
)
CORS_ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.environ.get('CORS_ALLOWED_ORIGINS', ','.join(DEFAULT_CORS_ORIGINS)).split(',')
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=['GET', 'POST', 'OPTIONS'],
    allow_headers=['*'],
)


def _norm(key):
    return ''.join(ch for ch in str(key).lower() if ch.isalnum())


ALIASES = {_norm(c): c for c in SENSORS}
ALIASES.update({'temperature': 'Temperature[C]', 'temp': 'Temperature[C]', 'humiditypct': 'Humidity[%]',
                'tvoc': 'TVOC[ppb]', 'eco2': 'eCO2[ppm]', 'co2': 'eCO2[ppm]', 'h2': 'Raw H2',
                'ethanol': 'Raw Ethanol', 'pressure': 'Pressure[hPa]', 'pm1': 'PM1.0',
                'nc1': 'NC1.0', 'nc2': 'NC2.5'})


def normalize_reading(obj,index=None):
    where = f' (reading {index})' if index is not None else ''
    if not isinstance(obj, dict):
        raise HTTPException(422,f'Each reading must be a JSON object{where}.')
    out = {}
    for key,value in obj.items():
        col = ALIASES.get(_norm(key))
        if col is None or value is None or value == '':
            continue
        try:
            if isinstance(value,bool):
                raise ValueError()
            f = float(value)
            if not np.isfinite(f) or abs(f) > 1e12 or (col in ACTIVE and f < 0) or (col == 'Temperature[C]' and not 0 <= f <= 50):
                raise ValueError()
        except (ValueError,TypeError,OverflowError):
            message = (f'Invalid Temperature[C]{where}; enter a value from 0 to 50 °C.' if col == 'Temperature[C]' else f'Invalid sensor value for {col}{where}; provide a finite numeric reading, nonnegative for the three model inputs.')
            raise HTTPException(422,message)
        out[col] = f
    missing = [c for c in SENSORS if c not in out]
    if missing:
        raise HTTPException(422,f'Missing sensor values{where}: {missing}. Send all 12.')
    return [out[s] for s in SENSORS]


def read_payload(request,body):
    p = dict(request.query_params)
    if isinstance(body,dict):
        p.update(body)
    elif body is not None:
        raise HTTPException(422,'Use a JSON object with a flat reading, reading, or readings.')
    device_id = str(p.get('device_id') or p.get('device') or 'default')
    if len(device_id)>100:
        raise HTTPException(422,'Use a device ID of no more than 100 characters.')
    if 'readings' in p:
        seq = p['readings']
        if not isinstance(seq,list) or not seq:
            raise HTTPException(422,"'readings' must be a non-empty list.")
        if len(seq) > BUFFER_MAX:
            raise HTTPException(413,f'Send at most {BUFFER_MAX} readings per request.')
        return device_id,[normalize_reading(r,i) for i,r in enumerate(seq)],True
    return device_id,[normalize_reading(p.get('reading',p))],False


@dataclass
class Device:
    seen: int = 0
    current: list = field(default_factory=list)
    baseline: list = field(default_factory=list)
    prev: np.ndarray | None = None
    last: dict | None = None

    def ingest(self,reading,bundle):
        self.seen += 1
        self.current.append(reading)
        t = float(bundle['threshold'])
        updated = False
        if len(self.current)==MINUTE:
            med = minute_median(self.current)
            self.current.clear()
            if len(self.baseline)<CAL_MIN:
                self.baseline.append(med)
            else:
                model = bundle['model']
                p = np.zeros(4)
                p[model.classes_] = model.predict_proba(features(med,self.baseline,self.prev)[None,:])[0]
                s = int(stage_ids(p,t)[0])
                outside = [c for c,v in zip(ACTIVE,med[IDX]) if not bundle['ranges'][c][0] <= v <= bundle['ranges'][c][1]]
                self.last = {'stage':STAGES[s], 'stage_id':s, 'score':float(p[2:].sum()),
                             'stage_scores':dict(zip(STAGES,map(float,p))), 'alarm':s>=2,
                             'out_of_observed_range':outside,'decision_minute':self.seen//MINUTE-CAL_MIN}
                updated = True
            self.prev = med
        waiting = self.last is None
        state = 'calibrating' if self.seen < CAL_ROWS else (
                'awaiting_first_minute' if waiting else ('new_minute' if updated else 'holding_last_minute'))
        # Legacy Safe sentinel retained for warmup only; no decision is made until decision_valid.
        result = self.last or {'stage':'Safe','stage_id':0,'score':0.0,'stage_scores':None,
                                'alarm':False,'out_of_observed_range':[],'decision_minute':None}
        return {**result,'thresholds':{'elevated':None,'fire':t,'prefire_or_fire':t},
                'warmup':waiting,'decision_valid':not waiting,'decision_state':state,
                'samples_in_partial_minute':len(self.current)}

    def info(self,device_id):
        return {'device_id':device_id, 'readings_in_buffer':min(self.seen,BUFFER_MAX),
                'readings_seen_by_device': self.seen,'calibration_rows':min(self.seen,CAL_ROWS),
                'calibration_complete':self.seen>=CAL_ROWS}


class Models:
    def __init__(self):
        self.lock = threading.RLock()
        self.devices = {}
        self.detector = None
        self.error = None
        try:
            candidate = joblib.load(DETECTOR_PATH)
            if candidate['kind']!='synthetic_demo_rf' or candidate['channels']!=ACTIVE or \
               candidate['calibration_rows']!=CAL_ROWS or candidate['minute_rows']!=MINUTE or \
               list(candidate['model'].classes_)!=list(range(4)) or not np.isfinite(candidate['threshold']):
                raise ValueError('incompatible Sniffy model bundle')
            self.detector = candidate
        except (FileNotFoundError,ValueError,AttributeError,KeyError,OSError,EOFError) as e:
            self.error = f'{type(e).__name__}: could not load this project model; use the bundled joblib or rerun the notebook.'

    def predict(self,device_id,readings):
        with self.lock:
            # Re-inserting on every call keeps dict order equal to recency, so the eviction
            # below drops the device that has been quiet longest, not the oldest registration.
            dev = self.devices.pop(device_id,None)
            if dev is None:
                if len(self.devices)>=DEVICE_MAX:
                    self.devices.pop(next(iter(self.devices)))
                dev = Device()
            self.devices[device_id] = dev
            results = [dev.ingest(r,self.detector) for r in readings]
            return results,dev.info(device_id)


models = Models()


def serve(request,body):
    if models.detector is None:
        raise HTTPException(503,models.error or 'Model not loaded.')
    device_id,readings,batch = read_payload(request,body)
    results,info = models.predict(device_id,readings)
    info['demo_only'] = True
    if batch:
        return JSONResponse({**info,'count':len(results),'results':results})
    return JSONResponse({**info,**results[-1]})


@app.get('/')
def root():
    return {'service':app.title,'status':'ok' if models.detector else 'degraded','version':app.version,
            'models':{'detector':models.detector is not None},'demo_only':True,
            'endpoints':{'classify':'POST /api/classify','predict':'POST /api/predict',
                         'health':'GET /health','docs':'GET /docs','demo':'GET /demo'}}


@app.get('/health')
def health():
    with models.lock:
        d = models.detector
        return {'status':'ok' if d else 'degraded','model_type':'SyntheticReplayRandomForest',
                'path':DETECTOR_PATH.name,'error':models.error,'channels':ACTIVE if d else None,
                'classes':STAGES,'excluded':EXCLUDED,'calibration_rows':CAL_ROWS if d else None,
                'samples_per_minute':MINUTE,'devices':sorted(models.devices),'demo_only':True}


@app.get('/classify')
@app.get('/predict')
def get_classify(request: Request):
    return serve(request,None)


@app.post('/api/classify')
@app.post('/classify')
@app.post('/api/predict')
@app.post('/predict')
@app.post('/predict/batch')
def post_classify(request: Request,body: Any = Body(default=None)):
    return serve(request,body)


@app.post('/api/predict-time')
@app.post('/regression')
@app.get('/regression')
def gone():
    raise HTTPException(410,'Seconds-to-fire is not served: neither the original file nor the synthetic replay provides verified ignition times.')


@app.post('/devices/{device_id}/reset')
def reset(device_id: str):
    with models.lock:
        d = models.devices.pop(device_id,None)
        return {'device_id':device_id,'readings_dropped':d.seen if d else 0,'status':'reset'}


@app.get('/devices/{device_id}')
def device_state(device_id: str):
    with models.lock:
        d = models.devices.get(device_id) or Device()
        return d.info(device_id)


@app.get('/demo',include_in_schema=False)
def demo():
    return FileResponse(HERE / 'demo.html')


@app.get('/demo/presets',include_in_schema=False)
def demo_presets():
    try:
        p = json.loads((HERE/'demo_presets.json').read_text())
    except (OSError,ValueError):
        raise HTTPException(503,'Demo presets missing. Use the full package or rerun the notebook.')
    return {'sensors':SENSORS,'active':ACTIVE,**p}
