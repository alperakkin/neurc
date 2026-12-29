from neurc.network import Net, HyperParameters, DeviceType, Shape
from neurc.optimizers import Activations


def test_cpu():
    hp = HyperParameters(device_type=DeviceType.CPU, batch_size=4)
    net = Net(
        layers=[{"shape": Shape(inputs=4, outputs=2), "activation": Activations.RELU}],
        hyper_parameters=hp,
    )
    assert net._ptr is not None
    print("CPU test OK")


def test_gpu_panics():
    hp = HyperParameters(device_type=DeviceType.GPU, batch_size=4)
    try:
        Net(
            layers=[{"shape": Shape(inputs=4, outputs=2), "activation": Activations.RELU}],
            hyper_parameters=hp,
        )
    except SystemExit as e:
        print(f"GPU panic caught (SystemExit): {e.code}")
        return
    except BaseException as e:
        print(f"GPU panic caught ({type(e).__name__}): {e}")
        return

    raise AssertionError("Expected panic when creating GPU network on CPU-only build")


if __name__ == "__main__":
    test_cpu()
    test_gpu_panics()
