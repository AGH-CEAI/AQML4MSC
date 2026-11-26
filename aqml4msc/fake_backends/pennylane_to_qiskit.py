import pennylane as qml
from pennylane.devices.preprocess import decompose
from pennylane_qiskit.converter import QISKIT_OPERATION_MAP, circuit_to_qiskit
from qiskit.circuit.quantumcircuit import QuantumCircuit


def pennylane_to_qiskit(model) -> QuantumCircuit:
    weights = model.weights.detach().cpu().numpy()

    tape = qml.workflow.construct_tape(model.circuit_sample)(weights)
    (decomposed_tape,), _ = decompose(  # pyright: ignore[reportGeneralTypeIssues]
        tape, stopping_condition=lambda op: op.name in QISKIT_OPERATION_MAP
    )

    return circuit_to_qiskit(
        decomposed_tape,
        register_size=model.n_qubits,
        diagonalize=True,
        measure=True,
    )
