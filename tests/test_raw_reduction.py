"""Test of the first part of the reduction on two simulated cubes (one for
each camera): alignment of the frames, detection of the cosmic rays,
correction of the bias, dark and flat, alignment of the cameras, transmission
and merging.

The cubes contain stars, a sky background, a drift, a variation of the
transmission, noise and cosmic rays. The simulated values must be recovered.

The whole chain takes a minute: it is run only with --runslow.
"""
import os
import warnings

import numpy as np
import pytest

import orb.core
import orb.cube
import orb.utils.image
import orb.utils.io

pytestmark = pytest.mark.slow

SIZE, STEP_NB, ZPD_INDEX = 256, 24, 5
STAR_NB, SIGMA = 45, 1.3
SKY, BIAS, DARK, FLAT = 200., 300., 1., 19700.
COSMIC_RAYS_NB = 8 # per frame, camera 1 only
ALIGNMENT = [2.3, -1.7, 0.4, 0., 0.] # dx, dy, dr, da, db
CONFIG = dict(INIT_FWHM=1., INIT_DX=2, INIT_DY=-2, INIT_ANGLE=0.3,
              ALIGNER_RANGE_COEFF=0.012)


def _simulate():
    rng = np.random.RandomState(1)
    center = SIZE / 2.
    pos1 = rng.uniform(25, SIZE - 25, (STAR_NB, 2))
    pos2 = np.array([orb.utils.image.transform_A_to_B(
        x, y, *ALIGNMENT, center, center, 1., 1.) for x, y in pos1])
    height = rng.uniform(800, 6000, STAR_NB)
    drift = np.linspace(0, 0.8, STEP_NB)
    transmission = 1 - 0.1 * np.sin(np.arange(STEP_NB) / 5.)
    steps = np.arange(STEP_NB) - ZPD_INDEX
    modulation = 0.4 * np.cos(steps * 1.1) * np.exp(-np.abs(steps) / 6.)
    cosmic_rays = rng.randint(10, SIZE - 10, (STEP_NB, COSMIC_RAYS_NB, 2))

    X, Y = np.mgrid[:SIZE, :SIZE]
    cubes = list()
    for pos, sign in ((pos1, 1), (pos2, -1)):
        cube = rng.normal(BIAS + DARK, 4., (SIZE, SIZE, STEP_NB))
        for ik in range(STEP_NB):
            frame = np.full((SIZE, SIZE), SKY)
            for (x, y), iheight in zip(pos, height):
                frame += iheight * np.exp(
                    -((X - x - drift[ik])**2 + (Y - y)**2) / (2 * SIGMA**2))
            cube[:, :, ik] += (frame * transmission[ik]
                               * (1 + sign * modulation[ik]))
            if sign > 0:
                cube[cosmic_rays[ik, :, 0], cosmic_rays[ik, :, 1], ik] += 5000.
        cubes.append(cube.astype(np.float32))
    return dict(cubes=cubes, pos=pos1, drift=drift, modulation=modulation,
                transmission=transmission, cosmic_rays=cosmic_rays)


@pytest.fixture(scope='module')
def reduction(tmp_path_factory):
    """Run the chain once"""
    import orbs.process

    truth = _simulate()
    params = dict(
        step=2943., order=8, filter_name='SN3', exposure_time=10.,
        step_nb=STEP_NB, zpd_index=ZPD_INDEX, object_name='SIMU',
        project_name='SIMU', nm_laser=543.5, binning=1, bin_cam_1=1,
        bin_cam_2=1, dark_time=10., target_ra=10., target_dec=41.,
        target_x=SIZE / 2., target_y=SIZE / 2., EXPTIME=10., airmass=1.,
        calibration_laser_map_path='laser_map.fits')
    config = dict(orb.core.Tools(instrument='sitelle').config)
    config.update(CONFIG)
    rng = np.random.RandomState(2)

    def write_cube(path, data, camera):
        cube = orb.cube.RWHDFCube(
            path, shape=data.shape, instrument='sitelle', reset=True,
            params=dict(params, camera=camera))
        cube[:, :, :] = data

    cwd = os.getcwd()
    os.chdir(str(tmp_path_factory.mktemp('orbs_raw')))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            orb.utils.io.write_fits(
                'laser_map.fits', np.full((SIZE, SIZE), 543.5 * 1.0374))
            for i in range(2):
                write_cube('raw{}.hdf5'.format(i + 1), truth['cubes'][i], i + 1)
            for name, level in (('bias', BIAS), ('dark', BIAS + DARK),
                                ('flat', BIAS + FLAT)):
                write_cube(name + '.hdf5', rng.normal(
                    level, 1., (SIZE, SIZE, 5)).astype(np.float32), 1)

            indexer = orb.core.Indexer(
                instrument='sitelle', data_prefix='./SIMU.')
            raws = list()
            for i in (1, 2):
                indexer.set_file_group(i)
                raw = orbs.process.RawData(
                    'raw{}.hdf5'.format(i), params=dict(params, camera=i),
                    instrument='sitelle', config=config, indexer=indexer,
                    data_prefix='./SIMU.cam{}.'.format(i))
                raw.detect_stars(min_star_number=30, filter_background=True,
                                 path='stars{}.hdf5'.format(i))
                raw.create_alignment_vector('stars{}.hdf5'.format(i))
                raws.append(raw)

            def get_merger(cls, path1, path2):
                indexer.set_file_group('merged')
                return cls(path1, path2, bin_A=1, bin_B=1, indexer=indexer,
                           data_prefix='./SIMU.merged.', instrument='sitelle',
                           params=dict(params), config=config)

            detector = get_merger(
                orbs.process.CosmicRayDetector, 'raw1.hdf5', 'raw2.hdf5')
            detector.compute_alignment_parameters()
            detector.create_cosmic_ray_maps(
                raws[0]._get_alignment_vector_path(), 'stars1.hdf5', 3.)
            for i in (1, 2):
                detector.clean_cosmic_ray_map(i)
                indexer.set_file_group(i)
                raws[i - 1].correct(
                    bias_path='bias.hdf5', dark_path='dark.hdf5',
                    flat_path='flat.hdf5',
                    cr_map_cube_path=detector._get_cr_map_cube_path(i))

            merger = get_merger(
                orbs.process.InterferogramMerger,
                raws[0]._get_interfero_cube_path(),
                raws[1]._get_interfero_cube_path())
            alignment = merger.compute_alignment_parameters()
            merger.transform()
            merger = get_merger(
                orbs.process.InterferogramMerger,
                raws[0]._get_interfero_cube_path(),
                merger._get_transformed_interfero_cube_path())
            merger.compute_correction_vectors(star_list_path='stars1.hdf5')
            merger.merge()
            merger.extract_star_spectrum(*truth['pos'][3])
        yield dict(truth=truth, raws=raws, detector=detector, merger=merger,
                   alignment=alignment)
    finally:
        os.chdir(cwd)


def test_alignment_vectors(reduction):
    drift = reduction['truth']['drift']
    for raw in reduction['raws']:
        np.testing.assert_allclose(raw.alignment_vector[:, 0], drift, atol=0.03)
        np.testing.assert_allclose(raw.alignment_vector[:, 1], 0., atol=0.03)


def test_cosmic_rays(reduction):
    crs = reduction['truth']['cosmic_rays']
    cr_map = orb.cube.HDFCube(
        reduction['detector']._get_cr_map_cube_path(1))[:, :, :].astype(bool)
    found = cr_map[crs[:, :, 0], crs[:, :, 1], np.arange(STEP_NB)[:, None]]
    # those which are near a star are not considered as cosmic rays
    assert np.mean(found) > 0.9
    assert np.mean(cr_map) < 1e-3


def test_camera_alignment(reduction):
    # the parameters move the camera 1 on the camera 2 in the simulation
    # and the code uses the same definition
    coeffs = reduction['alignment'][0]
    np.testing.assert_allclose(coeffs[:3], ALIGNMENT[:3], atol=0.02)


def test_transmission(reduction):
    vector = np.squeeze(orb.utils.io.read_fits(
        reduction['merger']._get_transmission_vector_path()))
    truth = reduction['truth']['transmission']
    np.testing.assert_allclose(
        vector / np.mean(vector), truth / np.mean(truth), rtol=0.01)
    ratio = np.squeeze(orb.utils.io.read_fits(
        reduction['merger']._get_modulation_ratio_path()))
    np.testing.assert_allclose(ratio, 1., atol=0.03)


def test_merged_cube(reduction):
    """The interferograms of the stars, relative to the sky, are recovered.
    (the modulation of the sky itself is removed far from the ZPD with the
    external illumination)."""
    merger = reduction['merger']
    truth = reduction['truth']
    cube = orb.cube.HDFCube(merger._get_merged_interfero_cube_path())[:, :, :]
    sky = np.nanmedian(cube[40:-40, 40:-40, :], axis=(0, 1))
    interferograms = list()
    for x, y in np.round(truth['pos']).astype(int):
        star = np.sum(cube[x-4:x+5, y-4:y+5, :] - sky, axis=(0, 1))
        interferograms.append(star / star[ZPD_INDEX])
    # an error on the modulation ratio (2 % here) shifts the interferogram
    np.testing.assert_allclose(
        np.nanmedian(interferograms, axis=0),
        truth['modulation'] / truth['modulation'][ZPD_INDEX], atol=0.05)
    assert os.path.exists(merger._get_standard_spectrum_path())
