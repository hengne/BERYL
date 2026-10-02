"""BERYL - Bremsstrahlung-aware Electron Regression Yielding Likelihoods.

A learned correction of the reconstructed electron momentum for LHCb, trained on Z -> ee simulation.
The network sees the ECAL cells of the electron's clusters, the neighbouring reconstructed clusters and a set of
track / calorimeter summary quantities and emits a Gaussian-mixture density for log(p_true / p_reco).

Author: Hengne Li <Hengne.Li@cern.ch>
"""
__version__ = "1.0.0"
__author__ = "Hengne Li"
__email__ = "Hengne.Li@cern.ch"
