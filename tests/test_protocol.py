import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from introcv.common import aupro, normal_threshold, evaluate

def test_aupro_perfect_and_constant():
    gt=np.zeros((2,16,16),np.uint8); gt[0,3:7,5:9]=1
    assert abs(aupro(gt,gt.astype(float))-1)<1e-9
    assert aupro(gt,np.zeros_like(gt,dtype=float))==0

def test_calibration_threshold_uses_normals_and_is_conservative():
    assert normal_threshold(np.arange(64))==61
    assert np.mean(np.arange(64)>normal_threshold(np.arange(64)))<=.05

def test_aupro_equal_region_weight():
    gt=np.zeros((1,20,20),np.uint8); gt[0,1:3,1:3]=1; gt[0,8:16,8:16]=1
    am=np.zeros_like(gt,dtype=float); am[0,1:3,1:3]=1
    # The small detected component contributes half the PRO, despite unequal sizes.
    assert .49 <= aupro(gt,am) <= .60
