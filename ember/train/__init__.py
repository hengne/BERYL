# Author: Hengne Li <Hengne.Li@cern.ch>
"""Training-side utilities of EMBER (optional extra; requires torch).

Tools (each a ``python3 -m ember.train.<name>`` command):

* ``extract_training`` - simulated Z -> ee ntuples -> ``{train,val,test}.npz`` + ``pf_{split}.npz`` (features from
  ``ember.features.compute_features`` + the truth-based electron selection and per-cell truth).
* ``train`` - trains one seed (``ember.model.PFMDN``, mixture NLL + per-cell log-cosh supervision) and writes
  ``best.pt``, ``val_pred.npz``, ``test_pred.npz``, ``history.json`` into a run directory.
* ``make_bundle`` - three run directories -> a model bundle (seed state_dicts, stats, calibration, provenance, ONNX).

Full chain::

    ntuples --extract_training--> data dir --train x 3 seeds (42, 7, 123)--> 3 run dirs --make_bundle--> bundle

    python3 -m ember.train.extract_training --root-dir NTUPLES --out DATA
    for s in 42 7 123; do python3 -m ember.train.train --data DATA --out runs/s$s --seed $s; done
    python3 -m ember.train.make_bundle --runs runs/s42 runs/s7 runs/s123 --out models/EMBER-vX.Y.Z
"""
