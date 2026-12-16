# gammapy-mwl

**gammapy-mwl** is a [Gammapy](https://gammapy.org) affiliated package that extends Gammapy
beyond gamma rays, so that data from other wavebands can be analysed in the same modelling
and fitting framework. It currently focuses on **X-rays**: X-ray telescopes record event lists
much like gamma-ray instruments do, and their reduced spectra follow the common
[OGIP standard](https://heasarc.gsfc.nasa.gov/docs/heasarc/ofwg/docs/spectra/ogip_92_007/node5.html)
(PHA, ARF, RMF), so they map naturally onto Gammapy datasets.

## Why gammapy-mwl?

- **One tool for all datasets.** X-ray spectra are read into standard Gammapy
  `SpectrumDatasetOnOff` objects and can sit in the same `Datasets` container as Fermi-LAT,
  H.E.S.S., MAGIC, VERITAS, LST or CTAO data.
- **Forward folding from keV to TeV.** A single physical model (e.g. synchrotron + inverse
  Compton) is folded through each instrument's response (exposure and energy dispersion) and
  fitted jointly to the counts with Poisson statistics (`wstat` / `cash`). You don't need to fit
  flux points, which lose the information carried by the instrument response and by
  low-statistics bins.
- **Reproducibility.** Once the data are reduced, the Gammapy datasets can be written to disk and
  shared. Anyone can redo or extend the multi-wavelength fit with only Gammapy and gammapy-mwl
  installed, without the instrument-specific analysis software (HEASoft, SAS, CIAO, ...) or the
  original raw data.

## Features

- **OGIP spectral reader** (`gammapy_mwl.io.StandardOGIPDatasetReader`): reads a source PHA
  file and its associated background, ARF and RMF (found from the `BACKFILE`, `ANCRFILE` and
  `RESPFILE` header keywords, or given explicitly), as well as combined RSP files, and returns a
  `SpectrumDatasetOnOff`. Tested on:
  - Swift-XRT and Swift-UVOT
  - XMM-Newton EPIC (MOS1, MOS2, pn)
  - Chandra ACIS
  - NuSTAR
  - eROSITA
- **Absorption and extinction models, no XSPEC required**
  - `gammapy_mwl.models.hydrogen.get_tbabs_template_model`: photoelectric absorption by the
    Galactic ISM (TBabs, [Wilms et al. 2000](https://doi.org/10.1086/317016)), with a free or
    frozen `nh` parameter.
  - `gammapy_mwl.models.dustextinction.get_xredden_template_model`: optical/UV dust extinction
    (Cardelli, Clayton & Mathis 1989), with an `ebv` parameter.

  Both are pre-computed tables wrapped as Gammapy `TemplateNDSpectralModel`s. They multiply any
  Gammapy spectral model, e.g. `PowerLawSpectralModel(...) * get_tbabs_template_model(nh=...)`.
- **Sherpa / XSPEC bridge (optional)** (`gammapy_mwl.models.SherpaSpectralModel`): wraps any
  [Sherpa](https://sherpa.readthedocs.io) model, including XSPEC models, as a Gammapy spectral
  model. You can then fit with the full XSPEC model library inside Gammapy.

See [`gammapy_mwl/models/README.md`](https://github.com/gammapy/gammapy-mwl/blob/main/gammapy_mwl/models/README.md)
for more details on the models.

## Installation

gammapy-mwl requires Python ≥ 3.12 and Gammapy ≥ 2.1. If you don't have Gammapy yet, follow the
[Gammapy installation instructions](https://docs.gammapy.org/2.1/getting-started/index.html#recommended-setup).

Install the released version from PyPI:

```bash
pip install gammapy-mwl
```

Or install the development version from GitHub:

```bash
git clone https://github.com/gammapy/gammapy-mwl.git
cd gammapy-mwl
pip install -e .
```

### Optional: Sherpa and XSPEC models

The OGIP reader and the tabulated absorption models need only Gammapy. To use
`SherpaSpectralModel`, install Sherpa separately (not available on Windows), for example with
conda:

```bash
conda install -c https://cxc.cfa.harvard.edu/conda/sherpa -c conda-forge sherpa
```

XSPEC models (`sherpa.astro.xspec`) also require a Sherpa build with XSPEC support, for
example the one in [CIAO](https://cxc.cfa.harvard.edu/ciao/), or the
[`xspec-models-cxc`](https://github.com/cxcsds/xspec-models-cxc) package with a local
HEASoft/XSPEC installation.

## Quick start

```python
import astropy.units as u
from gammapy.modeling import Fit
from gammapy.modeling.models import PowerLawSpectralModel, SkyModel

from gammapy_mwl.io import StandardOGIPDatasetReader
from gammapy_mwl.models.hydrogen import get_tbabs_template_model

# Read a Swift-XRT spectrum (background, ARF and RMF are found from the PHA header)
dataset = StandardOGIPDatasetReader("data/swift/xrt/swift_xrt_00036384074_src.pha").read(name="xrt")
dataset.mask_fit = dataset.counts.geom.energy_mask(0.3 * u.keV, 10 * u.keV)

# Absorbed power law
powerlaw = PowerLawSpectralModel(
    index=1.5, amplitude=1e-3 * u.Unit("keV-1 cm-2 s-1"), reference=1 * u.keV
)
absorption = get_tbabs_template_model(nh=1.2e20 * u.Unit("cm-2"), freeze=True)
dataset.models = [SkyModel(spectral_model=powerlaw * absorption, name="source")]

# Forward-folding fit
result = Fit().run(datasets=[dataset])
print(result.parameters.to_table())

# Save the reduced dataset to share it, or to combine it later with gamma-ray datasets
dataset.write("xrt_dataset.fits", overwrite=True)
```

## Tutorials

The [`tutorials`](https://github.com/gammapy/gammapy-mwl/tree/main/tutorials) folder contains
example notebooks:

- [**1D spectral analysis of Swift-XRT data**](https://github.com/gammapy/gammapy-mwl/blob/main/tutorials/1D-XRT_tutorial/1D-XRT_tutorial_OP313.ipynb):
  read OGIP files, inspect the data, fit an absorbed power law, plot the results, and save the
  dataset (FSRQ OP 313).
- [**3D analysis of Swift-XRT event data**](https://github.com/gammapy/gammapy-mwl/tree/main/tutorials/3D-XRT_tutorials):
  morphological and spectral analysis of Swift-XRT event lists and images (Mrk 876).

Test data for all supported instruments are in the
[`data`](https://github.com/gammapy/gammapy-mwl/tree/main/data) folder of the repository.
The [HEACIT curated list of X-ray test data](https://github.com/HEACIT/curated-test-data) is
another useful source of example datasets.

## Publications using gammapy-mwl

gammapy-mwl has already been used in published multi-wavelength studies, for example:

- HESS J1702-420 (Giunti et al. 2022, A&A) —
  [doi:10.1051/0004-6361/202244696](https://doi.org/10.1051/0004-6361/202244696)
- OP 313 (M. Nieves et al. 2025, A&A) —
  [2025A&A...693A.287N](https://scixplorer.org/abs/2025A%26A...693A.287N/abstract)
- PSR J0855-4644 nebula (H.E.S.S. Collaboration 2026, *H.E.S.S. detection of the
  PSR J0855-4644 nebula*) — [arXiv:2602.14640](https://arxiv.org/abs/2602.14640)

If you use gammapy-mwl in a publication, let us know (open an issue or pull request) and we
will add it to this list.

## Citing

If you use gammapy-mwl, please cite the Gammapy paper
([Donath et al. 2023, A&A 678, A157](https://doi.org/10.1051/0004-6361/202346488)) and the
Gammapy version you used, following the recommendations on the
[Gammapy acknowledging page](https://gammapy.org/acknowledging.html). Please also mention
gammapy-mwl and cite the papers for the physical models you use (e.g. Wilms et al. 2000 for
TBabs).

## Related projects

- [gammapy_mwl_workflow](https://github.com/mireianievas/gammapy_mwl_workflow): a
  multi-wavelength workflow from optical to GeV with Gammapy.
- [gammapy-ogip-spectra](https://github.com/mireianievas/gammapy-ogip-spectra): earlier work on
  OGIP X-ray spectra in Gammapy (fork of gammapyXray), from which this package evolved.

## Contributing

Contributions are very welcome: new instrument readers, models, tutorials, bug reports, and
documentation improvements. Please open an
[issue](https://github.com/gammapy/gammapy-mwl/issues) or a
[pull request](https://github.com/gammapy/gammapy-mwl/pulls).

To run the tests:

```bash
pip install -e ".[test]"
pytest gammapy_mwl
```

**Imposter syndrome disclaimer**: We want your help. No, really. There may be a little voice
inside your head telling you that you're not ready to be an open source contributor, that your
skills aren't nearly good enough to contribute. We assure you, the little voice in your head is
wrong. Being an open source contributor doesn't just mean writing code: you can help by writing
documentation, tests, or giving feedback about the project. (This disclaimer was originally
written by [Adrienne Lowe](https://github.com/adriennefriend) for a
[PyCon talk](https://www.youtube.com/watch?v=6Uj746j9Heo) and adapted from the
[MetPy project](https://github.com/Unidata/MetPy).)

## License

This project is Copyright (c) gammapy-mwl team and licensed under the terms of the BSD
3-Clause license; see [`licenses/LICENSE.rst`](https://github.com/gammapy/gammapy-mwl/blob/main/licenses/LICENSE.rst).
This package is based on the
[OpenAstronomy packaging guide](https://github.com/OpenAstronomy/packaging-guide), which is
licensed under the BSD 3-clause license; see the `licenses` folder for more information.
