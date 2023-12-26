from quantum_cardest.utils.MyDeployer import MyDeployer

WARP01 = 1
WARP03 = 2
APU = 3

if __name__ == '__main__':
    server: int = WARP03
    with_new_installation: bool = False
    repository_name: str = "https://github.com/floriankittelmann/qiskit-q-gan.git"

    if server == APU:
        hostname: str = "160.85.252.140"
        username: str = "ubuntu"
        workspace_path: str = "/home/ubuntu/qgan_qiskit_prod"
        conda_env: str | None = None
    elif server == WARP03:
        hostname: str = "warp03.cloudlab.zhaw.ch"
        username: str = "kitteflo"
        workspace_path: str = "/home/kitteflo/qgan_qiskit_prod"
        conda_env: str | None = "qiskit_qgan"
    elif server == WARP01:
        hostname: str = "warp01.cloudlab.zhaw.ch"
        username: str = "kitteflo"
        workspace_path: str = "/home/kitteflo/qgan_qiskit_prod"
        conda_env: str | None = "qiskit_qgan"
    else:
        raise Exception("server is not valid")

    deployer = MyDeployer(
        hostname=hostname,
        username=username,
        workspace_path=workspace_path,
        repository_name=repository_name,
        conda_env=conda_env
    )

    if with_new_installation:
        deployer.update_library_and_deploy()
    else:
        deployer.deploy_experiments()

    deployer.close_connection()
