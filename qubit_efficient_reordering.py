import warnings

from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import CircuitInstruction


def reuse_qubits_qttn(
    base_circuit: QuantumCircuit,
    level: int | None = None,
):
    """Qubit-efficient reordering of QTTN circuits.

    :param base_circuit: Original QTTN circuit without qubit-reuse
    :param level: Depth level (number of tree layers that are reordered, starting from
        the first layer). If set to None (default), all layers will be reordered,
        corresponding to the minimum number of qubits needed to run the circuit.
    """
    if level == 0:
        # no reordering
        return base_circuit
    # divide circuit into embedding gates and QTTN gates
    embedding, model = _detach_embedding(base_circuit)
    # sort blocks into layers of the tree
    layers = _determine_layers(model)
    # determine number of layers
    num_layers = len(layers)
    if level is None:
        # if no level was specified, reorder all layers
        level: int = num_layers - 1
    elif level >= num_layers:
        warnings.warn(
            "Warning: requested level is not possible, because the tree does not have"
            f" enough layers. Level will be set to {num_layers - 1} (fully reordered)."
        )
        level: int = num_layers - 1
    # local feature encoding gates
    encoding_gates = []
    for instr in embedding:
        op = instr.operation.copy()
        op.name = "encoding"
        encoding_gates.append(op)
    # build the leaves of the tree
    # the leaves are the feature encoding gates + the blocks in the first layer
    subtrees = _build_leaf_blocks(model.qregs[0], layers, encoding_gates)
    # join the subtrees in a qubit efficient manner, up to the requested level
    remaining_gates = [gate for layer in layers[1:] for gate in layer]
    for i in range(1, level + 1):
        next_layer = layers[i]
        remaining_gates = remaining_gates[len(next_layer) :]
        subtrees = _build_subtrees_(subtrees, next_layer, remaining_gates)
    # assemble remaining subtrees without qubit reusing
    if len(subtrees) == 1:
        # if only one tree remains we are done
        circuit = subtrees[0]
    else:
        # if multiple subtrees remain, they need to be assembled without qubit reusing
        n_qubits = sum([subtree.num_qubits for subtree in subtrees])
        circuit = QuantumCircuit(n_qubits)
        offset = 0
        for subtree in subtrees:
            circuit.compose(
                subtree,
                qubits=range(offset, offset + subtree.num_qubits),
                copy=False,
                inplace=True
            )
            offset += subtree.num_qubits
        # add remaining gates
        remaining_qubits = _find_remaining_qubits(remaining_gates)
        remaining_qubits = sorted(
            remaining_qubits, key=lambda q: model.qregs[0].index(q)
        )
        new_remaining_qubits = _find_remaining_qubits(circuit)
        new_remaining_qubits = sorted(
            new_remaining_qubits, key=lambda q: circuit.qregs[0].index(q)
        )
        for gate in remaining_gates:
            updated_qubits = [
                new_remaining_qubits[remaining_qubits.index(q)] for q in gate.qubits
            ]
            circuit.append(gate.operation, updated_qubits)

    return _remove_unnecessary_resets(circuit)


def _detach_embedding(circuit: QuantumCircuit):
    model = QuantumCircuit(*circuit.qregs)
    embedding = QuantumCircuit(*circuit.qregs)
    for instr in circuit:
        if instr.name == "unitary":
            model.append(instr)
        elif instr.name == "reset":
            raise ValueError(
                "reuse_qubits_qttn: Input must be the base circuit (depth level 0)"
                " where no qubits are reused"
            )
        else:
            embedding.append(instr)
    return embedding, model


def _build_leaf_blocks(register: QuantumRegister, layers, embeddings):
    # keep track of embeddings that were not joined yet
    remaining_embeddings = set(range(len(register)))
    # need a list of all gates in the upper layers to determine traced out wires
    remaining_gates = [gate for layer in layers[1:] for gate in layer]
    # iterate over blocks in the first layer
    leaf_blocks = []
    for instr in layers[0]:
        qubits = instr.qubits
        gate = instr.operation
        # treat each block independently for now, such that the qubits start from zero
        new_qubits = QuantumRegister(len(qubits))
        # determine qubits that are traced out
        traced_out = _find_traced_out_qubits(qubits, remaining_gates)
        # construct leaf block
        leaf_block = QuantumCircuit(new_qubits)
        # add embedding gates
        for i, q in enumerate(qubits):
            leaf_block.append(embeddings[register.index(q)], qargs=[i])
        # add gate
        leaf_block.append(gate, new_qubits)
        # trace out qubits
        for i in range(len(traced_out)):
            leaf_block.reset(new_qubits[-(i + 1)])
        leaf_blocks.append(leaf_block)
        # remove embeddings that were already processed
        for q in qubits:
            remaining_embeddings.remove(register.index(q))
    # add embeddings that were not joined by the first layer
    for q in sorted(remaining_embeddings):
        leaf_blocks.append(embeddings[q].to_circuit())
    return leaf_blocks


def _build_subtrees_(
        subtrees: list[QuantumCircuit],
        parents: list[CircuitInstruction],
        remaining_blocks: list[QuantumCircuit]
):
    next_subtrees = []
    for i in range(len(parents)):
        upper = subtrees[2 * i]
        lower = subtrees[2 * i + 1]
        parent = parents[i]
        # determine number of remaining qubits in upper subtree
        # this will be the offset for the wires in the lower subtree
        offset = len(_find_remaining_qubits(upper))
        n_qubits = offset + lower.num_qubits
        new_subtree = QuantumCircuit(n_qubits)
        qreg = new_subtree.qregs[0]
        # join subtrees
        new_subtree.compose(upper, qreg[:upper.num_qubits], inplace=True, copy=False)
        new_subtree.compose(lower, qreg[offset:], inplace=True, copy=False)
        # add parent gate
        new_qubits = qreg[:len(parent.qubits)]
        new_subtree.append(parent.operation, new_qubits)
        # if block is not the last block, we need to reset the traced out qubits
        if len(remaining_blocks) > 0:
            traced_out = _find_traced_out_qubits(parent.qubits, remaining_blocks)
            for q in range(len(traced_out)):
                new_subtree.reset(len(new_qubits) - q - 1)
        # convert to instruction
        next_subtrees.append(new_subtree)
    # pass remaining subtrees that were not joined to the next layer
    if 2 * len(parents) < len(subtrees):
        next_subtrees.extend(subtrees[2 * len(parents) :])
    return next_subtrees


def _find_remaining_qubits(subtree: QuantumCircuit | list[CircuitInstruction]):
    if isinstance(subtree, QuantumCircuit):
        remaining_qubits = set(subtree.qubits)
    else:
        remaining_qubits = set()
        for instr in subtree:
            remaining_qubits |= set(instr.qubits)
    for instr in subtree:
        if instr.operation.name == "reset":
            remaining_qubits -= set(instr.qubits)
        elif instr.operation.name == "encoding":
            remaining_qubits |= set(instr.qubits)
    return remaining_qubits


def _find_traced_out_qubits(qubits, gates):
    if len(gates) == 0:
        return []
    traced_out_qubits = []
    for q in qubits:
        for gate in gates:
            if q in gate.qubits:
                break
        else:
            traced_out_qubits.append(q)
    return traced_out_qubits


def _determine_layers(circuit: QuantumCircuit):
    hits = dict.fromkeys(circuit.qubits, 0)
    layer_indices = {}
    for i, instr in enumerate(iter(circuit)):
        max_hit = 0
        for q in instr.qubits:
            if hits[q] > max_hit:
                max_hit = hits[q]
            hits[q] += 1
        layer_indices[i] = max_hit
    num_layers = max(list(layer_indices.values())) + 1
    layers = [[] for _ in range(num_layers)]
    for i, instr in enumerate(iter(circuit)):
        layers[layer_indices[i]].append(instr)
    return layers


def _remove_unnecessary_resets(circuit: QuantumCircuit):
    instructions = []
    encoding_found = dict.fromkeys(circuit.qubits, False)
    for instr in circuit[::-1]:
        qubits = instr.qubits
        if len(qubits) > 1:
            instructions.append(instr)
            continue
        qubit = qubits[0]
        if instr.operation.name == "reset" and not encoding_found[qubit]:
            continue
        elif instr.operation.name == "encoding":
            encoding_found[qubit] = True
        instructions.append(instr)
    return QuantumCircuit.from_instructions(instructions[::-1])