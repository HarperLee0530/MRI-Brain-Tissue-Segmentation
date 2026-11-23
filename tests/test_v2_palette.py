from reports.v2_reporting import COLORS,CMAP,NORM
import numpy as np

def test_exact_discrete_segmentation_palette():
    assert COLORS==['#000000','#4FC3F7','#F5B7B1','#F7DC6F']
    colors=CMAP(NORM(np.arange(4)))
    assert len(np.unique(colors,axis=0))==4
