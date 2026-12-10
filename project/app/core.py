"""Shared minute feature pipeline and alarm policy for notebook and local API."""
import numpy as np

SENSORS = ['Temperature[C]', 'Humidity[%]', 'TVOC[ppb]', 'eCO2[ppm]', 'Raw H2',
           'Raw Ethanol', 'Pressure[hPa]', 'PM1.0', 'PM2.5', 'NC0.5', 'NC1.0', 'NC2.5']
ACTIVE = ['TVOC[ppb]', 'eCO2[ppm]', 'PM2.5']
IDX = [SENSORS.index(c) for c in ACTIVE]
STAGES = ['Safe', 'Elevated', 'Pre-fire', 'Fire']
MINUTE = 60
CAL_MIN = 3
FALSE_ALARM_BUDGET = 0.05


def minute_median(rows):
    """One complete minute, represented by 12 channel-wise sample medians."""
    return np.median(np.asarray(rows, dtype=float), axis=0)


def features(current, baseline, previous, temperature='drop'):
    """Causal; the fixed calibration ends before the first prediction."""
    med = np.median(baseline, axis=0)
    offset = np.log1p(current[IDX]) - np.log1p(med[IDX])
    trend = np.log1p(current[IDX]) - np.log1p(previous[IDX])
    x = np.r_[offset, trend]
    if temperature == 'raw':
        return np.r_[x, current[0]]
    if temperature == 'relative':
        return np.r_[x, current[0] - med[0]]
    return x


def choose_threshold(scores, budget=FALSE_ALARM_BUDGET):
    """Lowest score cutoff that meets the budget on supplied safe calibration scores."""
    scores = np.asarray(scores)
    if not len(scores):
        return float(np.nextafter(1.0, np.inf))
    for t in np.unique(np.r_[0.0, np.nextafter(scores, np.inf)]):
        if np.mean(scores >= t) <= budget:
            return float(t)
    raise AssertionError('no threshold meets budget')


def stage_ids(p, threshold):
    """Alarm gate: within the selected side take the class with greatest model support."""
    p = np.atleast_2d(p)
    is_alarm = p[:, 2:].sum(axis=1) >= threshold
    return np.where(is_alarm, 2 + p[:, 2:].argmax(axis=1), p[:, :2].argmax(axis=1))
