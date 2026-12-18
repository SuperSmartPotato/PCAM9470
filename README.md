PCAM 94.70 reproducibility files
================================

Contents
--------

This repository contains the processed spectra, PCAM source code, model parameters, data partitions, configuration files, and prediction records used for the manuscript PCAM: Physics-constrained cross-attention for SERS mixture spectrum simulation and identification. Instrument-exported raw spectra are not included.

Reported results
----------------

The laboratory mixture set contains 4,504 processed spectra. One spectrum from each of the ten binary classes was used as a calibration reference and excluded from testing. The saved prediction record contains 4,256 correct classifications among the remaining 4,494 spectra, giving 94.70 percent accuracy. The wastewater evaluation contains 900 processed spectra, of which 888 were correctly identified, giving 98.67 percent accuracy.

Data
----

data/processed/pure.npz contains all 2,224 processed pure-component spectra. The selection fields identify the 2,000 spectra used for PCAM development, with 400 spectra per component and random seed 42.

data/processed/purepcam.npz contains the selected 2,000 pure-component spectra in model-input order. data/processed/mix.npz contains all 4,504 laboratory mixture spectra, class labels, component abundances, reference flags, and split labels. data/augmented/pcam.npz contains the 12,000 PCAM-generated training spectra. data/processed/waste.npz contains the 900 spectra used for wastewater evaluation and their saved predictions.

data/processed/purebase.npz, data/processed/mixbase.npz, and data/processed/wastebase.npz contain the baseline-corrected spectra used for display and supplementary analysis. These files were not used as classifier inputs for the reported 94.70 percent result.

data/metadata contains the sample identifiers, source identifiers, labels, concentrations or mixture ratios, component abundances, reference status, evaluation status, and ten-fold assignments. The source identifiers provide traceability to the internal experimental records; the corresponding raw instrument files are not distributed.

Reference spectra
-----------------

One measured mixture spectrum per binary class was used to calibrate PCAM. The same ten spectra were included in LinearSVC training, with each spectrum repeated 200 times. All ten references were excluded from the 4,494-spectrum test set.

Code and models
---------------

The pcam directory contains the network, physical mixing functions, training procedure, preprocessing, classifier, and evaluation code. The models directory contains the trained PCAM generator, the saved classifier, and a numerical export of the scaler, PCA, and LinearSVC parameters.

Only the PCAM implementation is included. config/baseline.json records the shared baseline experiment design and the settings used for comparison. results/metrics.csv contains the final aggregate values reported in the manuscript.

Verification
------------

Create the environment from environment.yml and run these commands from the project root.

    python scripts/main.py
    python scripts/waste.py
    python scripts/check.py

The first two scripts report the saved laboratory and wastewater results. The third checks array dimensions, sample counts, reference exclusion, metadata rows, file sizes, file names, and the release manifest.

The following optional command retrains the PCA and LinearSVC stage from the saved PCAM spectra and calibration references. It does not replace the archived predictions in results/pred.npz.

    python scripts/train.py

The archived prediction record is retained because numerical library versions can change a sample located close to a decision boundary. The manuscript result is based on results/pred.npz.

Environment
-----------

The required package versions are listed in requirements.txt and environment.yml. The saved classifier was created with scikit-learn 1.9.1.

License
-------

LICENSE.txt applies the MIT License to the PCAM source code. Reuse of the spectral data should cite the associated manuscript and repository record.
