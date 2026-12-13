"""Public API for causal-inference-lab."""
from .study import Study
from .results import Estimate
from .simulation import simulate_discount, simulate_panel, simulate_rdd, FEATURES
from .estimators import difference_in_means, g_computation, ipw, aipw, fit_nuisances
from .diagnostics import balance_table, overlap_summary
from .design import continuous_sample_size, binary_sample_size, sample_ratio_mismatch
from .quasi import difference_in_differences, pretrend_placebo, regression_discontinuity
from .policy import fit_policy, evaluate_policy, policy_experiment

__version__ = "1.1.0"
__all__ = ["Study", "Estimate", "simulate_discount", "simulate_panel", "simulate_rdd", "FEATURES",
           "difference_in_means", "g_computation", "ipw", "aipw", "fit_nuisances",
           "balance_table", "overlap_summary", "continuous_sample_size", "binary_sample_size",
           "sample_ratio_mismatch", "difference_in_differences", "pretrend_placebo",
           "regression_discontinuity", "fit_policy", "evaluate_policy", "policy_experiment"]
