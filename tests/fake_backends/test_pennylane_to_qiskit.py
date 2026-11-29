import pennylane as qml
import pytest
from qiskit.circuit import ParameterVector

from aqml4msc.fake_backends.pennylane_to_qiskit import torchlayer_to_qiskit


@pytest.fixture
def sample_qnode():
    dev = qml.device("default.qubit", wires=4)

    @qml.qnode(device=dev)
    def circuit(inputs, weights):
        qml.AngleEmbedding(features=inputs, wires=range(4), rotation="X")
        qml.BasicEntanglerLayers(weights=weights, wires=range(4))
        return qml.probs()

    return circuit


def test_torchlayer_to_qiskit(sample_qnode):
    qnode = sample_qnode
    weight_shapes = {"weights": (1, 4)}
    torch_layer = qml.qnn.torch.TorchLayer(qnode, weight_shapes)

    params = ParameterVector("x", 4)

    qiskit_qc = torchlayer_to_qiskit(torch_layer=torch_layer, params=params)
    print(qml.draw(qnode)([1, 2, 3, 4], [[1, 2, 3, 4]]))
    print(
        qml.draw(torch_layer.qnode)([1, 2, 3, 4], **torch_layer.qnode_weights)
    )

    print(qiskit_qc)
