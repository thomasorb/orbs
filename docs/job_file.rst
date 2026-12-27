Job file and commands
=====================

A reduction is defined by a **job file** and is run with the command ``orbs``. This page is a
reference. The reduction itself is described step by step in :doc:`calibration_laser_map`,
:doc:`standard_spectrum`, :doc:`phase_cube` and :doc:`science_cube`.

Job file
--------

A job file is a text file with one keyword and its value by line. Everything after a ``#`` is a
comment. The observation parameters (object, filter, number of steps, step size, exposure
time, coordinates...) are read in the header of the first file, they are not in the job file.

.. code-block:: none

   CALIBMAP laser/LASER_None.cam1.calibration_laser_map.fit.fits
   STDPATH standard/GD71_SN3.merged.standard_spectrum.hdf5
   INIT_ANGLE 2.1 # rough alignment of the two cameras
   INIT_DX 1.8
   INIT_DY 8.6
   OBS data/2397792o.fits
   OBS data/2397793o.fits
   OBS data/2397794o.fits

The files are sorted by odometer number (the digits at the beginning of the CFHT file
names).

Files
~~~~~

These keywords are repeated, with one file by line.

================= ==============================================================
Keyword           Meaning
================= ==============================================================
``OBS``           Images of the scan (object, standard star or flat cube)
``COMPARISON``    Images of the calibration laser cube
``FLAT``          Flat field images
``BIAS``          Bias images. The bias of SITELLE is computed from the overscan.
``DARK``          Dark images
``STDIM``         Images of a standard star, used for the flux calibration
================= ==============================================================

Calibrations and options
~~~~~~~~~~~~~~~~~~~~~~~~

====================== =========================================================
Keyword                Meaning
====================== =========================================================
``CALIBMAP``           Path to the calibration laser map. Mandatory, except for a
                       laser cube.
``STDPATH``            Path to the spectrum of a standard star reduced with ORBS
``PHASEMAPS``          Path to the phase maps used with the option ``--extphase``
``TARGETX, TARGETY``   Position of the target in pixels (the first pixel is 0). By
                       default, the center of the image. They are needed for a
                       standard star.
``NOSKY``              If present, the external light is not computed during the merging
                       process
``STARLIST1``          List of stars used to align the frames of camera 1, instead of
                       the detected ones. ``STARLIST2`` for camera 2.
``OBJMASK1``           FITS file of a mask applied to the images of camera 1.
                       ``OBJMASK2`` for camera 2, ``STDMASK1`` and ``STDMASK2``
                       for the images of the standard star
``APOD``               Apodization coefficient (see the warning below)
====================== =========================================================

.. warning:: ``NOSKY`` is considered as true whatever its value: to turn it off, remove
   the line.

.. warning:: The keywords ``WAVENUMBER`` and ``WAVE_CALIB``, written in many job files,
   have no effect anymore: the output is always calibrated in wavenumber. The apodization is
   read, but it is currently not applied to the spectra. A spectrum can be apodized
   afterwards with :py:meth:`orb.fft.Spectrum.apodize`.

Configuration
~~~~~~~~~~~~~

Any parameter of the configuration file of the instrument
(:file:`orb/data/config.sitelle.orb`) can be changed for one reduction by writing it in the job
file. The most useful ones are:

======================================= ========================================
Keyword                                 Meaning
======================================= ========================================
``INIT_ANGLE``, ``INIT_DX``,            Rough rotation (degrees) and shift (unbinned
``INIT_DY``                             pixels) between the cameras. Change them
                                        when the alignment fails. The good values
                                        depend on the run.
``WCS_ROTATION``                        Rough rotation of the field (degrees)
``INIT_FWHM``                           Rough FWHM of the stars (arcseconds)
``DETECT_STAR_NB``                      Number of stars used for the alignment
``PSF_PROFILE``                         Model of the stars
``NCPUS``                               Number of cores (0 for all of them)
======================================= ========================================

.. _tuning-parameters:

Tuning parameters
~~~~~~~~~~~~~~~~~

Some steps have tuning parameters, for the reductions which fail with the default values. The
keyword is the full name of the parameter: ``[class].[method].[parameter]``:

.. code-block:: none

   InterferogramMerger.compute_correction_vectors.ROBUST_FIT 1

A warning says that the parameter is not recognized when the job file is read. Another one
confirms that its value has been changed when the step is run.

The following ones belong to ``InterferogramMerger.compute_correction_vectors``, i.e. the
merging of the two cameras. This step measures the flux of the stars in each frame of both
cameras to get the variations of the transmission of the sky:

============================== =================================================
Parameter                      Meaning
============================== =================================================
``ROBUST_FIT``                 If 1, the stars are not fitted: their flux is the sum of the
                               pixels in a circular aperture minus the median of a ring.
                               It is much faster, and it does not fail if some
                               stars are difficult to fit, but it may be less precise
                               (default 0).
``EXTENDED_EMISSION``          If 1, the object is considered to cover the whole field
                               with emission lines (default 0).
``FIXED_MODULATION_RATIO``     Value of the ratio between the modulation of the cameras,
                               instead of the computed one
``TRANS_ZPD_SIZE``             Part of the transmission vector which is interpolated
                               around the ZPD (default 0.01, or 0.1 with
                               ``EXTENDED_EMISSION``)
``BAD_FRAME_COEFF``            Frames with a transmission under this value are bad
                               (default 0.5).
``MIN_STAR_NUMBER``            Minimum number of stars (default 5)
``RED_CHISQ_COEFF``            Stars with a reduced chi-square higher than this
                               coefficient times the mean one are rejected
                               (default 1.5).
``NO_TRANSMISSION_CORRECTION`` If 1, the transmission is not corrected (default 0).
============================== =================================================

Two others concern the alignment of the cameras:

* ``InterferogramMerger.compute_alignment_parameters.HPFILTER``: if 1, the background of the
  frames is filtered before the alignment. Use it when a bright nebula covers the field.
* ``Image.compute_alignment_parameters.SKIP_CHECK``: if 1, the reduction continues even if
  the alignment seems to be wrong.

Command orbs
------------

.. code-block:: bash

   orbs sitelle science.job start

The first argument is the instrument, the second one is the path to the job file and the
third one is the operation:

============= ==================================================================
Operation     Meaning
============= ==================================================================
``start``     Start the reduction. If a part of it has already been done, ORBS asks if
              it must be resumed.
``resume``    Continue the last reduction from the last completed step
``status``    Print the steps and their state
``report``    Create a PDF report with the most important outputs. It can be used
              during the reduction. ``--fast`` skips the longest checks.
``clean``     Delete the temporary files. The final products are kept.
============= ==================================================================

The type of the cube is given by an option of ``start``:

================ ===============================================================
Option           Target
================ ===============================================================
(none)           Object: gives a calibrated spectral cube
``--laser``      Calibration laser cube: gives a calibration laser map
``--standard``   Standard star: gives its spectrum
``--flat``       Flat cube: gives the phase maps and the high order phase
``--extphase``   Object, with the phase maps given by the keyword ``PHASEMAPS`` instead of
                 those computed from the cube. Use it when the object covers the
                 whole field with emission lines.
================ ===============================================================

The other options of ``start`` are:

* ``--step N``: start from the step N. The steps are numbered by the operation ``status``.
* ``--nowcs``: no astrometric calibration (it needs an internet connection).
* ``--noflux``: the images of the standard star are not used for the flux calibration.

The number of cores is set before the operation:
``orbs sitelle --ncpus 8 science.job start``.

Command orbs-fit-calibration-laser-map
--------------------------------------

.. code-block:: bash

   orbs-fit-calibration-laser-map sitelle LASER_None.cam1.calibration_laser_map.fits

It fits a model of the interferometer on a calibration laser map. The fitted map
(:file:`*.fit.fits`) must be used in place of the original one, because it is not affected by the
noise. See :doc:`calibration_laser_map`.
