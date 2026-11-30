import numpy as np
import pennylane as qml
import torch
from iqm.qiskit_iqm import transpile_to_IQM
from pennylane.devices.preprocess import decompose
from pennylane_qiskit.converter import QISKIT_OPERATION_MAP, circuit_to_qiskit
from qiskit.circuit import ParameterVector
from qiskit.circuit.quantumcircuit import QuantumCircuit

from aqml4msc.models.base_mlp_model import BaseMLPModel
from aqml4msc.models.vqa import ConcatVQAFusion, QiskitNoisyTorchLayerProbs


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


def torchlayer_to_qiskit(
    torch_layer, params: ParameterVector
) -> QuantumCircuit:
    weights = {
        k: v.detach().cpu().numpy()
        for k, v in torch_layer.qnode_weights.items()
    }
    n_qubits = len(torch_layer.qnode.device.wires)

    tape = qml.workflow.construct_tape(torch_layer.qnode)(
        np.array(list(params), dtype=object), **weights
    )
    (decomposed_tape,), _ = qml.transforms.decompose(  # pyright: ignore[reportAttributeAccessIssue]
        tape, stopping_condition=lambda op: op.name in QISKIT_OPERATION_MAP
    )

    for op in decomposed_tape.operations:
        op.data = tuple(
            p.detach().cpu().item() if isinstance(p, torch.Tensor) else p
            for p in op.data
        )

    return circuit_to_qiskit(
        decomposed_tape,
        register_size=n_qubits,
        diagonalize=True,
        measure=True,
    )


def torch_pennylane_to_iqm_torch_qiskit(
    hybrid_model: BaseMLPModel, backend, config: dict
) -> BaseMLPModel:
    def _convert_layer(torch_layer: qml.qnn.torch.TorchLayer):
        input_params = ParameterVector(
            name="x", length=config["model_params"]["n_qubits"]
        )
        q_circuit = torchlayer_to_qiskit(
            torch_layer=torch_layer,
            params=input_params,
        )
        iqm_qc = transpile_to_IQM(q_circuit, backend)
        return QiskitNoisyTorchLayerProbs(
            iqm_qc, input_params, backend, config
        )

    if isinstance(hybrid_model.fusion, ConcatVQAFusion):
        if isinstance(hybrid_model.fusion.network, qml.qnn.torch.TorchLayer):
            hybrid_model.fusion.network = _convert_layer(
                hybrid_model.fusion.network
            )
        elif isinstance(hybrid_model.fusion.network, torch.nn.Sequential):
            for i, layer in enumerate(hybrid_model.fusion.network):
                if isinstance(layer, qml.qnn.torch.TorchLayer):
                    hybrid_model.fusion.network[i] = _convert_layer(layer)
        else:
            raise ValueError(
                f"Wrong type of fusion network: {type(hybrid_model.fusion.network)}"
            )

    return hybrid_model

    # elif isinstance(hybrid_model.fusion.network, torch.nn.Sequential):
    #     for i, layer in enumerate(hybrid_model.fusion.network):
    #         if isinstance(layer, qml.qnn.torch.TorchLayer):
    #             fusion_model.network[i] = FastNoisyIQMWrapper(
    #                 layer, fake_vlq, n_inputs
    #             )
