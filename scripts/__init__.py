from qiskit_ibm_runtime import QiskitRuntimeService

if __name__ == "__main__":
    QiskitRuntimeService.save_account(
        token="",
        overwrite=True,
        set_as_default=True,
    )