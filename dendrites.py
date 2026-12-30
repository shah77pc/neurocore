"""Dendritic branch neuron (standalone; not yet wired into the cortex).

Corrected form of the spec's Layer 4. Each branch k owns a disjoint subset B_k of synapses
and applies its own sigmoidal nonlinearity (an NMDA-spike-like threshold) before the soma sums:

    soma = sum_k  sigma_k( sum_{i in B_k} W_i x_i )
    sigma_k(u) = 1 / (1 + exp(-(u - th_k) / slope))

The original g(sum W x) * d_k collapses to a point neuron times a gain. This form doesn't:
two inputs clustered on one branch beat the same two inputs split across branches.
"""
import numpy as np


class BranchNeuron:
    def __init__(self, branch_of, W, th_branch=1.5, slope=0.1, n_branches=None):
        self.branch_of = np.asarray(branch_of)          # branch index for each synapse
        self.W = np.asarray(W, float)
        self.K = n_branches or int(self.branch_of.max()) + 1
        self.th = np.broadcast_to(np.asarray(th_branch, float), (self.K,))
        self.slope = slope

    def branch_input(self, x):
        return np.bincount(self.branch_of, weights=self.W * np.asarray(x, float), minlength=self.K)

    def soma(self, x):
        u = self.branch_input(x)
        return float((1.0 / (1.0 + np.exp(-(u - self.th) / self.slope))).sum())
