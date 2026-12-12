"""NumPy 2 scalar compatibility for pyslingshot 0.2.0; unchanged distance formula."""
import sys
import numpy as np
from common import WORK
sys.path.insert(0,str(WORK/'envs/trajectory'))
import pyslingshot.slingshot as implementation
from pyslingshot import Slingshot
_original_mahalanobis=implementation.mahalanobis

def scalar_mahalanobis(*args,**kwargs):
    value=np.asarray(_original_mahalanobis(*args,**kwargs))
    if value.size!=1:raise ValueError('Expected one Mahalanobis distance')
    return value.item()

implementation.mahalanobis=scalar_mahalanobis
