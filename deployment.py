from qnn_cardest_utils.MyDeployer import MyDeployer

WARP01 = 1
WARP03 = 2
APU = 3

if __name__ == '__main__':
    server: int = WARP03
    with_new_installation: bool = False
    repository_name: str = "https://github.com/floriankittelmann/qiskit-q-gan.git"

    hostname: str
    username: str
    workspace_path: str
    conda_env: str | None
    if server == APU:
        hostname = "160.85.252.140"
        username = "ubuntu"
        workspace_path = "/home/ubuntu/qgan_qiskit_prod"
        conda_env = None
    elif server == WARP03:
        hostname = "warp03.cloudlab.zhaw.ch"
        username = "kitteflo"
        workspace_path = "/home/kitteflo/qgan_qiskit_prod"
        conda_env = "qiskit_qgan"
    elif server == WARP01:
        hostname = "warp01.cloudlab.zhaw.ch"
        username = "kitteflo"
        workspace_path = "/home/kitteflo/qgan_qiskit_prod"
        conda_env = "qiskit_qgan"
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
