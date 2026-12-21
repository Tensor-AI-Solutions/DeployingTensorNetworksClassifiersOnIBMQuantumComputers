from qiskit.transpiler import StagedPassManager
from qiskit.transpiler.passes import RemoveBarriers
from qiskit.quantum_info import SparsePauliOp
from qiskit_ibm_runtime import EstimatorV2 as Estimator

import numpy as np

def get_qpu_time(job):
    """Return QPU usage time if available."""

    try:
        return float(job.usage())
    except Exception:
        return float("nan")




def get_precision_number(desired_shots: int):
    """
    Define shot precision via number of shots
    """
    return desired_shots ** (-0.5)


def transpile_circuits(circuits, pm:StagedPassManager, depth_level:int, barriers:bool=False):

    if barriers:
        return pm.run(circuits)
    filtered_circuits = RemoveBarriers()(circuits[depth_level])
    return pm.run(filtered_circuits)



def predict_binary(X, transpiled_circuits, shots: int, estimator: Estimator, observable_physical: SparsePauliOp):
    """ Predict the conditional probability
        p_y = max(p_0 | y = 0; p_1 | y = 1)
    """
    X = np.asarray(X, dtype=float)
    job = estimator.run(
        [(transpiled_circuits, [observable_physical], X)],
        precision=get_precision_number(shots),
    )

    #Collect mean and standard deviation
    pub = job.result()[0]
    evs = np.atleast_1d(np.asarray(pub.data.evs, dtype=float)).ravel()
    stds = np.atleast_1d(np.asarray(pub.data.stds, dtype=float)).ravel()
    if stds.size != evs.size:
        stds = np.full_like(evs, np.nan)

    evs = np.clip(evs, -1.0, 1.0)
    p1 = (1.0 - evs) / 2.0
    p0 = 1.0 - p1
    probabilities = np.column_stack([p0, p1])
    prob_stds = np.column_stack([stds / 2.0, stds / 2.0])

    for i, (e, s, pr) in enumerate(zip(evs, stds, probabilities)):
      print(f"{i}: <Z>={e:.4f} ± {s:.4f}  P0={pr[0]:.4f}  P1={pr[1]:.4f}")
    return probabilities, prob_stds, job


def mean_std_sem(values, shot_stds=None):
    """ Collection of values
      - mean
      - standard deviation of sample
      - standard error of the mean of sample
      - standard error of the mean from finite shots
    """
    values = np.asarray(values, dtype=float)
    n = values.size
    if n == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")
    mean = float(np.mean(values))
    sample_std = float(np.std(values, ddof=1)) if n > 1 else 0.0
    sample_sem = sample_std / np.sqrt(n) if n > 1 else 0.0
    if shot_stds is None:
        shot_sem = float("nan") 
    else:
        shot_stds = np.asarray(shot_stds, dtype=float)
        shot_sem = float(np.sqrt(np.nansum(shot_stds**2)) / n)
    return mean, sample_std, sample_sem, shot_sem
