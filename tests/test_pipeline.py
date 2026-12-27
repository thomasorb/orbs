"""Test of the core of the reduction on a synthetic interferogram cube:
phase maps, transformation to a spectral cube (with phase correction)
and wavenumber calibration.

The interferograms are simulated with orb.sim (two emission lines and
a continuum, velocity and incident angle gradients along y) and the
high order phase of the instrument, which is always subtracted during
the reduction, is added to them. The reduced cube is then opened as
any SITELLE cube and the injected velocities must be recovered.

The whole chain takes a few minutes: it is run only with --runslow.

The reference values fix the *current* behaviour of the code, they
are not a proof of correctness. They have been computed with the
corrected code: the original one could not run this chain (filter
name given as a path not recognized anymore by orb, ragged timing
list refused by numpy >= 1.24).
"""
import os
import warnings

import numpy as np
import pytest

import orb.core
import orb.cube
import orb.fft
import orb.sim
import orb.utils.io
import orb.utils.spectrum

pytestmark = pytest.mark.slow

# The size is constrained by the code: the box used to check the
# polarity of the spectrum is empty under 100 pixels and the binning of
# the phase maps is deduced from the size of the detector.
NX, NY, STEP_NB = 112, 112, 200
PHASE_BINNING = 4
SIGMA = 15.

# Pixels checked. The reduction assumes a full frame (2048x2064): the
# binning of the phase maps is then seen as 73 instead of 4 and the
# phase cannot be interpolated under half a bin (37 pixels) from the
# lower borders, where the spectra are NaNs.
PIXELS = ((56, 56), (60, 100), (80, 96))


def get_truth():
    X, Y = np.mgrid[0:NX, 0:NY].astype(float)
    theta = 15.5 + 0.01 * (Y - NY / 2.)
    return dict(
        theta=theta, corr=orb.utils.spectrum.theta2corr(theta),
        vel=50. + 2. * (Y - NY / 2.),
        flux=2. + 3. * np.exp(-((X - NX / 2.)**2 + (Y - NY / 2.)**2)
                              / (2 * 20.**2)))


def _simulate(corr, vel, flux, background):
    sim = orb.sim.Interferogram(STEP_NB, params='SN3', calib_coeff=corr)
    if flux > 0:
        sim.add_line('Halpha', flux=flux, vel=vel, sigma=SIGMA)
        sim.add_line('[NII]6584', flux=0.3 * flux, vel=vel, sigma=SIGMA)
    if background:
        sim.add_background(level=0.5)
    return sim.get_interferogram().data


def _add_phase(interf, phase):
    """Add a phase (defined on the spectral axis) to an interferogram.

    The transformation is the inverse of the phase correction made
    during the reduction: the zero-padded interferogram is
    transformed, multiplied by exp(i * phase) and transformed back
    (the spectrum of a real interferogram is hermitian). Valid for
    an even folding order (axis not reversed).
    """
    n = interf.size
    zp_interf = np.zeros(2 * n, dtype=float)
    zp_interf[:n] = interf
    fft = np.fft.fft(zp_interf)
    fft[:n] *= np.exp(1j * phase)
    fft[n + 1:] = np.conj(fft[1:n][::-1])
    fft[n] = fft[n].real
    return np.fft.ifft(fft).real[:n]


@pytest.fixture(scope='module')
def reduction(tmp_path_factory):
    """Run the reduction chain once and return the paths to its
    products."""
    import orbs.process

    workdir = tmp_path_factory.mktemp('orbs')
    cwd = os.getcwd()
    os.chdir(str(workdir))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            rng = np.random.RandomState(0)
            truth = get_truth()
            tools = orb.core.Tools(instrument='sitelle')
            nm_laser = float(tools.config['CALIB_NM_LASER'])

            # an interferogram is linear with the flux of the lines:
            # one simulation per row is enough
            ff = orb.core.FilterFile('SN3')
            assert int(ff.params.order) % 2 == 0
            high_order_phase = ff.get_high_order_phase()
            data = np.empty((NX, NY, STEP_NB), dtype=np.float32)
            for j in range(NY):
                axis = orb.utils.spectrum.create_cm1_axis(
                    STEP_NB, float(ff.params.step), int(ff.params.order),
                    corr=truth['corr'][0, j]).astype(float)
                phase = high_order_phase.get_phase(
                    NX // 2, j, asarr=True, axis=axis)
                lines = _add_phase(_simulate(
                    truth['corr'][0, j], truth['vel'][0, j], 1., False), phase)
                background = _add_phase(_simulate(
                    truth['corr'][0, j], 0., 0., True), phase)
                data[:, j, :] = (truth['flux'][:, j][:, None] * lines[None, :]
                                 + background[None, :])
            data += rng.standard_normal(data.shape) * 0.01 * data.std()

            params = dict(
                step=float(ff.params.step), order=int(ff.params.order),
                filter_name='SN3', exposure_time=10., step_nb=STEP_NB,
                zpd_index=STEP_NB // 5, object_name='SIMU',
                project_name='SIMU_SN3', nm_laser=nm_laser, camera=0,
                binning=1, target_ra=10.68, target_dec=41.27,
                target_x=NX / 2., target_y=NY / 2.)
            cube = orb.cube.RWHDFCube(
                'interf.hdf5', shape=(NX, NY, STEP_NB), instrument='sitelle',
                reset=True, params=params)
            cube[:, :, :] = data
            cube.set_calibration_laser_map(nm_laser * truth['corr'])
            del cube
            orb.utils.io.write_fits('laser_map.fits', nm_laser * truth['corr'],
                                    overwrite=True)
            params['calibration_laser_map_path'] = os.path.abspath(
                'laser_map.fits')

            indexer = orb.core.Indexer(instrument='sitelle',
                                       data_prefix='./SIMU.')
            indexer.set_file_group(0)
            interf = orbs.process.Interferogram(
                'interf.hdf5', params=params, instrument='sitelle',
                indexer=indexer, data_prefix='./SIMU.merged.')
            interf.create_phase_maps(PHASE_BINNING, 1)
            phase_maps_path = indexer.get_path('phase_maps', file_group=0)
            interf.compute_spectrum(
                phase_correction=True, window_type=1.0,
                phase_maps_path=phase_maps_path, balanced=True,
                wavenumber=True)
            spectrum_path = interf._get_spectrum_cube_path()
            spectrum = orbs.process.Spectrum(
                spectrum_path, params=params, instrument='sitelle',
                indexer=indexer, data_prefix='./SIMU.merged.')
            spectrum.calibrate(phase_maps_path=phase_maps_path)
            calibrated_path = spectrum._get_calibrated_spectrum_cube_path()
        yield dict(workdir=str(workdir), truth=truth, data=data,
                   phase_maps=os.path.abspath(phase_maps_path),
                   spectrum=os.path.abspath(spectrum_path),
                   calibrated=os.path.abspath(calibrated_path))
    finally:
        os.chdir(cwd)


def test_phase_column(reduction):
    """The phases of a column are the phases of its pixels."""
    phase_maps = orb.fft.PhaseMaps(reduction['phase_maps'])
    y_min, y_max = 1, NY - 1
    column = phase_maps.get_phase_column(3, y_min, y_max, unbin=True)
    assert len(column) == y_max - y_min
    for i in range(y_max - y_min):
        phase = phase_maps.get_phase(3, y_min + i, unbin=True)
        np.testing.assert_allclose(
            np.asarray(column[i], dtype=float), phase.data.astype(float),
            rtol=1e-10, atol=1e-10)


def test_phase_maps(reduction, ref):
    phase_maps = orb.fft.PhaseMaps(reduction['phase_maps'])
    order0 = phase_maps.get_map(0)
    order1 = phase_maps.get_map(1)
    assert order0.shape == (NX // PHASE_BINNING, NY // PHASE_BINNING)
    ref.check('order0', order0, rtol=1e-3, atol=1e-2)
    ref.check('order1', order1, rtol=1e-3,
              atol=1e-3 * np.nanmax(np.abs(order1)) + 1e-6)


def test_spectrum_cube(reduction, ref):
    cube = orb.cube.HDFCube(reduction['spectrum'], instrument='sitelle')
    assert cube.shape == (NX, NY, STEP_NB)
    assert np.iscomplexobj(cube[5, 5, :])
    for ix, iy in PIXELS + ((100, 45),):
        spectrum = cube[ix, iy, :]
        scale = np.nanmax(np.abs(spectrum))
        ref.check('spectrum_{}_{}'.format(ix, iy), spectrum, rtol=1e-3,
                  atol=1e-3 * scale)
        # phase corrected spectrum: positive emission lines
        assert np.nanmax(spectrum.real) > 3 * abs(np.nanmin(spectrum.real))


def test_calibrated_cube(reduction, ref, check_fit):
    cube = orb.cube.SpectralCube(reduction['calibrated'])
    truth = reduction['truth']
    assert cube.shape == (NX, NY, STEP_NB)
    assert cube.has_wavenumber_calibration()
    ref.check('axis_corr', cube.params.axis_corr)
    ref.check('base_axis', cube.get_base_axis().data)
    np.testing.assert_allclose(
        cube.get_calibration_laser_map_orig(),
        float(cube.params.nm_laser) * truth['corr'], rtol=1e-6)
    for ix, iy in PIXELS:
        spectrum = cube.get_spectrum(ix, iy, 1)
        spectrum.data[np.isnan(spectrum.data)] = 0.
        scale = np.nanmax(np.abs(spectrum.data))
        ref.check('spectrum_{}_{}'.format(ix, iy), spectrum.data, rtol=1e-3,
                  atol=1e-3 * scale)
        fit = spectrum.fit(['Halpha', '[NII]6584'], fmodel='sincgauss',
                           pos_def='1', pos_cov=float(truth['vel'][ix, iy]),
                           sigma_def='1', sigma_cov=10.)
        check_fit(fit, prefix='fit_{}_{}.'.format(ix, iy))
        # the injected velocity is recovered
        assert abs(fit['velocity'][0] - truth['vel'][ix, iy]) < 3.
        np.testing.assert_allclose(fit['flux'][1] / fit['flux'][0], 0.3,
                                   rtol=0.1)
