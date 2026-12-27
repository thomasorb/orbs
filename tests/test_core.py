"""Light tests of ORBS: imports and small classes which do not need
any data."""
import numpy as np
import pytest


def test_imports():
    import orbs
    import orbs.core
    import orbs.orbs
    import orbs.phase
    import orbs.process
    import orbs.report
    import orbs.version
    assert isinstance(orbs.version.__version__, str)
    for name in ('RawData', 'CalibrationLaser', 'Interferogram',
                 'InterferogramMerger', 'CosmicRayDetector', 'Spectrum',
                 'CubeMask'):
        assert hasattr(orbs.process, name)
    for name in ('JobFile', 'RoadMap', 'Step', 'JobsWalker', 'RecordFile'):
        assert hasattr(orbs.core, name)
    assert hasattr(orbs.orbs, 'Orbs')


def test_cube_mask():
    import orbs.process
    mask = orbs.process.CubeMask((10, 12, 5))
    assert mask.shape == (10, 12, 5)
    with pytest.raises(TypeError):
        orbs.process.CubeMask((10, 12))
    with pytest.raises(TypeError):
        orbs.process.CubeMask((10., 12, 5))
    # no cosmic ray yet
    xy = mask._get_cr_byframe_mask(2)
    assert np.size(xy[0]) == 0
    with pytest.raises(ValueError):
        mask._get_cr_byframe_mask(5)
    mask.append(2, (np.array([1, 3]), np.array([4, 7])))
    xy = mask._get_cr_byframe_mask(2)
    assert sorted(zip(xy[0].tolist(), xy[1].tolist())) == [(1, 4), (3, 7)]
    # the mask of a spectrum is a list of frame indexes (np.nonzero format)
    np.testing.assert_array_equal(mask.get_spectrum_mask(1, 4)[0], [2])
    np.testing.assert_array_equal(mask.get_spectrum_mask(3, 7)[0], [2])
    assert np.size(mask.get_spectrum_mask(0, 0)[0]) == 0
    mask.reset()
    assert np.size(mask._get_cr_byframe_mask(2)[0]) == 0
