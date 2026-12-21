from qiskit import QuantumCircuit

SINGLE_QUBIT_GATES = {
    'u', 'u1', 'u2', 'u3', 'rx', 'ry', 'rz', 'x', 'y', 'z',
    'h', 's', 'sdg', 't', 'tdg', 'sx', 'sxdg', 'id'
}

TWO_QUBIT_GATES = {
    'cx', 'cz', 'cy', 'swap', 'iswap', 'ecr', 'rxx',
    'ryy', 'rzz', 'cp', 'crx', 'cry', 'crz'
}

def max_cz_per_qubit(qc):
    """
    Returns:
    - max_count: the maximum number of CZ gates any qubit experiences
    - qubit_indices: list of qubit indices that have this maximum count
    """
    if qc.num_qubits == 0:
        return 0, []

    cz_counts = [0] * qc.num_qubits

    for instr in qc.data:
        if instr.operation.name == 'cz':
            for qubit in instr.qubits:
                cz_counts[qubit._index] += 1

    if not cz_counts:
        return 0, []

    max_count = max(cz_counts)
    qubit_indices = [q for q, count in enumerate(cz_counts) if count == max_count]

    return max_count, qubit_indices


def count_1q_gates_per_qubit(qc: QuantumCircuit) -> dict:
    """
    Count single-qubit gates acting on each qubit, broken down by gate type.
    :return: {qubit_index: {gate_name: count, ...}, ...}
    """
    counts = {q: {} for q in range(qc.num_qubits)}
    for instr in qc.data:
        name = instr.operation.name
        if name in SINGLE_QUBIT_GATES and len(instr.qubits) == 1:
            q = qc.find_bit(instr.qubits[0]).index
            counts[q][name] = counts[q].get(name, 0) + 1
    return counts


def count_2q_gates(qc):
    # Get the count of every operation
    ops = qc.count_ops()
    # Two-qubit gates: sum of all two-qubit entangling gates
    n_2q = sum(
        count for gate, count in ops.items()
        if gate in TWO_QUBIT_GATES
    )
    return n_2q


def count_operations(qc):
    # Get the count of every operation
    ops = qc.count_ops()
    # One-qubit gates: sum of all single-qubit gates
    n_1q = sum(
        count for gate, count in ops.items()
        if gate in SINGLE_QUBIT_GATES
    )
    # Two-qubit gates: sum of all two-qubit entangling gates
    n_2q = sum(
        count for gate, count in ops.items()
        if gate in TWO_QUBIT_GATES
    )

    print(f"One-qubit gates: {n_1q}")
    print(f"Two-qubit gates: {n_2q}")
    return n_1q, n_2q


def accumulate_cz_error(qc: QuantumCircuit, cz_error_dict: dict) -> float:
  """
  Return total accumulated  CZ error using calibration data.

  :param qc: QuantumCircuit
  :param cz_error_dict: dict
  """
  total = 0.0
  for instr in qc.data:
    if instr.operation.name.lower() == 'cz':
      q1, q2 = [qc.find_bit(q).index for q in instr.qubits]
      q1, q2 = sorted([q1, q2])
      error = cz_error_dict.get((q1, q2), 0.0)
      total *= error
  return total

def per_qubit_cz_error(qc: QuantumCircuit, cz_error_dict: dict) -> dict:
    """
    Per-qubit breakdown of accumulated CZ error using calibration data.

    :param qc: QuantumCircuit
    :param cz_error_dict: dict
    """
    qubit_error = {q: 0.0 for q in range(qc.num_qubits)}
    for instr in qc.data:
        if instr.operation.name.lower() == 'cz':
            q1, q2 = [qc.find_bit(q).index for q in instr.qubits]
            q1, q2 = sorted([q1, q2])
            error = cz_error_dict.get((q1, q2), 0.0)
            qubit_error[q1] *= error
            qubit_error[q2] *= error
    return qubit_error


