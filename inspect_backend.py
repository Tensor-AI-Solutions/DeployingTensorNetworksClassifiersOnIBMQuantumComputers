def get_t1_values(backend)->dict:
    """
    Retrieve T1 coherence times from available backend.

    :param backend: fake backend used for the simulation
    :return: T1 coherence times per qubit

    """
    target = backend.target
    qubits_t1_values = {}
    for q, qp in enumerate(target.qubit_properties):
        qubits_t1_values[q] = qp.t1
    return qubits_t1_values


def get_t2_values(backend)->dict:
    """
    Retrieve T2 coherence times from available backend.

    :param backend: fake backend used for the simulation
    :return: T2 coherence times per qubit
    """
    target = backend.target
    qubits_t2_values = {}
    for q, qp in enumerate(target.qubit_properties):
        qubits_t2_values[q] = qp.t2
    return qubits_t2_values


def get_gate_duration_lookup(backend) -> dict:
    """
    Build a duration lookup keyed by (gate_name, qubits_tuple) -> duration (s).
    Fixes the overwrite bug of get_duration_gates by not collapsing per-qubit
    calibration entries into a single gate-name key.

    :param backend: fake backend used for the simulation
    :return: duration lookup keyed by (gate_name, qubits_tuple) -> duration (s).
    """
    properties = backend.properties()
    if properties is None:
        raise ValueError("Backend properties not available")

    duration_lookup = {}
    for gate in properties.gates:
        key = (gate.gate, tuple(gate.qubits))
        duration_lookup[key] = properties.gate_length(gate.gate, gate.qubits)
    return duration_lookup


def get_cz_error_dict(backend) -> dict:
    """
    Extract CZ error rates from backend properties.

    :param backend: fake backend used for the simulation
    :return: CZ error rates
    """
    cz_error_dict = {}
    properties = backend.properties()
    if properties is None:
        raise ValueError("Backend properties not available")

    for gate in properties.gates:
        if gate.gate.lower() == 'cz':
            q1, q2 = sorted(gate.qubits)
            error = gate.parameters[0].value
            cz_error_dict[(q1, q2)] = error
            cz_error_dict[(q2, q1)] = error
    return cz_error_dict



