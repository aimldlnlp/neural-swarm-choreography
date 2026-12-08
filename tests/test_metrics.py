import numpy as np
import pytest

from hive.metrics import first_hold,formation_metrics,time_rmse


def test_formation_error_and_achievement_with_known_offsets():
    targets=np.zeros((2,2,2));positions=targets.copy();positions[1,0]=[.3,.4]
    error,achievement=formation_metrics(positions,targets)
    np.testing.assert_allclose(error,[0,np.sqrt(.25/2)])
    np.testing.assert_allclose(achievement,[1,.5])


def test_time_weighting_and_window_rejection():
    assert time_rmse([0,1,3],[1,3,100],0,3)==pytest.approx(np.sqrt(19/3))
    with pytest.raises(ValueError):time_rmse([0,1,2],[1,2,3],0,3)
    with pytest.raises(ValueError):time_rmse([0,1,1],[1,2,3],0,1)


def test_hold_requires_complete_continuous_window_and_handles_timeout():
    times=np.arange(0,5.1,.5);mask=np.array([False,True,True,True,True,True,False,True,True,True,True])
    assert first_hold(times,mask)==pytest.approx(.5)
    assert first_hold(times,mask,start_s=3.5) is None
    assert first_hold(times,np.zeros_like(mask)) is None
