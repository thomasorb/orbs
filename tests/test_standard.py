"""Test of the extraction of the spectrum of a standard star.

The position of the star comes from a query to Simbad and the spectrum from
the reduced cubes. Both are replaced here: only what is done by
Orbs.extract_standard_spectrum() itself is tested (fit of the position of the
star, cropped image, position given to the extraction).
"""
import os

import numpy as np
import pytest

import orb.image
import orbs.orbs

SIZE, X, Y = 200, 90.3, 111.6


class FakeIndexer(dict):

    def set_file_group(self, file_group):
        pass

    def get_path(self, key, **kwargs):
        return key


@pytest.mark.parametrize('wcs_calibration', (True, False))
def test_extract_standard_spectrum(tmp_path, monkeypatch, wcs_calibration):
    xx, yy = np.mgrid[:SIZE, :SIZE]
    data = (np.random.RandomState(0).normal(100., 3., (SIZE, SIZE))
            + 5000. * np.exp(-((xx - X)**2 + (yy - Y)**2) / (2 * 1.3**2)))
    params = dict(
        step=2943., order=8, filter_name='SN3', exposure_time=10., step_nb=24,
        zpd_index=5, object_name='SIMU', nm_laser=543.5, binning=1, camera=1,
        target_ra=10., target_dec=41., target_x=SIZE / 2., target_y=SIZE / 2.,
        wcs_rotation=0., airmass=1.)
    deep_frame_path = str(tmp_path / 'deep_frame.hdf5')
    orb.image.Image(data, instrument='sitelle', params=params).writeto(
        deep_frame_path)
    cropped_path = str(tmp_path / 'cropped.fits')

    positions = list()

    class FakeMerger(object):

        def __init__(self, **kwargs):
            pass

        def extract_star_spectrum(self, x, y):
            positions.append((x, y))

    monkeypatch.setattr(orbs.orbs, 'InterferogramMerger', FakeMerger)
    # the position given by the astrometry is one pixel away
    monkeypatch.setattr(orb.image.Image, 'find_object',
                        lambda self, **kwargs: (X + 0.7, Y - 0.7))

    reducer = object.__new__(orbs.orbs.Orbs)
    reducer.options = dict(target_x=X, target_y=Y)
    reducer.indexer = FakeIndexer()
    reducer.instrument = 'sitelle'
    reducer.config = None
    monkeypatch.setattr(reducer, '_get_wcs_deep_frame_path',
                        lambda: deep_frame_path, raising=False)
    monkeypatch.setattr(reducer, '_get_standard_cropped_image_path',
                        lambda: cropped_path, raising=False)
    monkeypatch.setattr(reducer, '_get_data_prefix',
                        lambda data_kind: str(tmp_path / 'data.'), raising=False)

    reducer.extract_standard_spectrum(wcs_calibration=wcs_calibration)

    np.testing.assert_allclose(positions, [(X, Y)], atol=0.05)
    assert reducer.indexer['standard_cropped'] == cropped_path
    cropped = orb.image.Image(cropped_path, instrument='sitelle').data
    assert cropped.shape == (45, 45)
    assert np.unravel_index(np.argmax(cropped), cropped.shape) == (22, 22)
