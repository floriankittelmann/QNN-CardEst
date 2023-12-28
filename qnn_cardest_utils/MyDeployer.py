import json
import os
from getpass import getpass
import shortuuid
from paramiko.channel import ChannelFile
from pkg_root_path import get_root_path
from .MySSHClient import MySSHClient


class MyDeployer:

    def __init__(
            self,
            hostname: str,
            username: str,
            workspace_path: str,
            conda_env: str | None,
            repository_name: str,
            verbose_mode: bool = False
    ):
        self.__workspace_path = workspace_path
        self.__python_cmd = "python"
        self.__hostname = hostname
        if conda_env is not None:
            self.__python_cmd = "conda activate {} && python".format(conda_env)
        self.__conda_env = conda_env
        self.__repository_name = repository_name
        self.__verbose_mode: bool = verbose_mode
        self.__branch_name: str = "main"
        self.__nof_keep_versions: int = 5
        self.__delete_old_versions: bool = True
        self.__shared_files: list[str] = ['env.json']
        self.__shared_folders: list[str] = ['results', 'datasets']
        self.__experiments_config: str = "deployment_experiments.json"

        pwd: str = getpass('Password: ')
        print("Connect to Server {} with user {}".format(hostname, username))

        self.__client: MySSHClient = MySSHClient()
        self.__client.load_system_host_keys()
        self.__client.connect(
            hostname=hostname,
            username=username,
            password=pwd
        )

    def update_library_and_deploy(self):
        """
        Updates libraries, creates a new deployment folder, pull source code and executes experiments
        :return:
        """
        next_version = self.__new_installation()
        self.__deploy_experiments(next_version)

    def deploy_experiments(self):
        """
           pull source code and runs experiments in current deployment folder
           :return:
       """
        current_version = self.__get_next_version() - 1
        self.__client.exec_command_and_wait(
            'cd {}/current && git pull'.format(self.__workspace_path),
            self.__verbose_mode
        )
        self.__deploy_experiments(current_version)

    def close_connection(self):
        self.__client.close()

    def __deploy_experiments(self, deployment_version):
        print("Starting experiments configured in '{}'".format(self.__experiments_config))
        list_experiments = open(os.path.join(get_root_path(), self.__experiments_config), 'rb')
        list_experiments = json.load(list_experiments)

        it_experiment = 0
        for config_dict in list_experiments:
            nof_experiments = int(config_dict['nof_experiments'])  # type: ignore
            python_script_name = str(config_dict['script'])  # type: ignore
            arguments = str(config_dict['args'])  # type: ignore
            if arguments != "" and arguments is not None:
                command_in_tmux = 'cd {}/current && {} -m poetry run python {} {}'.format(
                    self.__workspace_path,
                    self.__python_cmd,
                    python_script_name,
                    arguments
                )
            else:
                command_in_tmux = 'cd {}/current && {} -m poetry run python {}'.format(
                    self.__workspace_path,
                    self.__python_cmd,
                    python_script_name
                )
            for i in range(nof_experiments):
                it_experiment = it_experiment + 1
                tmux_name = "{}_v{}_{}_{}".format(
                    python_script_name.replace(".py", ""),
                    deployment_version,
                    i,
                    shortuuid.uuid()
                )
                self.__client.exec_command_and_wait(
                    'tmux new -d -s {} && tmux send-keys -t {} "{}" ENTER'.format(tmux_name, tmux_name,
                                                                                  command_in_tmux),
                    self.__verbose_mode
                )
                print("Started Experiment {}".format(it_experiment))

        print("!!! Sucessfully start {} experiments !!!".format(it_experiment))

    def __get_next_version(self) -> int:
        print("Read current version number")
        __stdout_version: ChannelFile = self.__client.exec_command_and_wait(
            "echo $(tail -n 1 {}/.next_version)".format(self.__workspace_path), False)
        __next_version: int = int(__stdout_version.readline())
        return __next_version

    def __new_installation(self) -> int:
        next_version = self.__get_next_version()
        print("Create new release version {} in workspace {}".format(
            next_version,
            self.__workspace_path
        ))

        self.__client.exec_command_and_wait(
            "mkdir {}/releases/{}".format(
                self.__workspace_path,
                next_version
            ),
            self.__verbose_mode
        )

        print("Clone Repository from {} branch {}".format(self.__repository_name, self.__branch_name))
        self.__client.exec_command_and_wait(
            "git clone --branch {} {} {}/releases/{}".format(
                self.__branch_name,
                self.__repository_name,
                self.__workspace_path,
                next_version
            ),
            self.__verbose_mode
        )

        if next_version >= self.__nof_keep_versions and self.__delete_old_versions:
            old_version_delete: int = next_version - self.__nof_keep_versions
            print("Delete old version {}".format(old_version_delete))

            __stdout_python_path: ChannelFile = self.__client.exec_command_and_wait(
                "cd {}/releases/{}/ && {} -m poetry env info --executable".format(
                    self.__workspace_path, old_version_delete, self.__python_cmd
                ),
                False
            )
            __python_path_virtualenv: str = str(__stdout_python_path.readline())
            self.__client.exec_command_and_wait(
                "cd {}/releases/{}/ && {} -m poetry remove {}".format(
                    self.__workspace_path,
                    old_version_delete,
                    self.__python_cmd,
                    __python_path_virtualenv
                ),
                self.__verbose_mode
            )
            self.__client.exec_command_and_wait(
                "rm -rf {}/releases/{}/".format(self.__workspace_path, old_version_delete),
                self.__verbose_mode
            )

        print("Link shared folders and files")
        self.__client.exec_command_and_wait(
            "mkdir {}/shared".format(self.__workspace_path),
            self.__verbose_mode
        )
        for foldername in self.__shared_folders:
            self.__client.exec_command_and_wait(
                "mkdir {}/shared/{}".format(self.__workspace_path, foldername),
                self.__verbose_mode
            )
            self.__client.exec_command_and_wait(
                "ln -s {}/shared/{} {}/releases/{}/{}".format(
                    self.__workspace_path,
                    foldername,
                    self.__workspace_path,
                    next_version,
                    foldername
                ),
                self.__verbose_mode
            )

        for shared_file in self.__shared_files:
            self.__client.exec_command_and_wait(
                "ln -s {}/shared/{} {}/releases/{}/{}".format(
                    self.__workspace_path,
                    shared_file,
                    self.__workspace_path,
                    next_version,
                    shared_file
                ),
                self.__verbose_mode
            )

        print("Create symlink")
        if next_version > 0:
            self.__client.exec_command_and_wait(
                "rm {}/current".format(self.__workspace_path),
                self.__verbose_mode
            )

        self.__client.exec_command_and_wait(
            "ln -s {}/releases/{} {}/current".format(
                self.__workspace_path,
                next_version,
                self.__workspace_path
            ),
            self.__verbose_mode
        )

        print("Install all dependencies. Please be patient, this can take a while!!")
        self.__client.exec_command_and_wait(
            'cd {}/current && {} -m poetry install --only main'.format(self.__workspace_path, self.__python_cmd),
            self.__verbose_mode
        )

        self.__client.exec_command_and_wait(
            "echo {} > {}/.next_version".format(next_version + 1, self.__workspace_path),
            self.__verbose_mode
        )

        print("!!! Successfully released version {} to {}/current on {} !!!".format(
            next_version,
            self.__workspace_path,
            self.__hostname
        ))

        """print("Creating symlinks for qiskit-aer-gpu bug (See: https://github.com/Qiskit/qiskit-aer/issues/1874)")
        __stdout_path_sites: ChannelFile = exec_command_and_wait(
            __client,
            "cd {}/current && python -m poetry run python -c 'import sys; print(sys.path[len(sys.path)-1])'".format(
                __workspace_path
            ),
            False
        )
        __path_side_packages: str = str(__stdout_path_sites.readline())
        __path_side_packages = __path_side_packages.strip()
        print(__path_side_packages)
        list_commands_ln: list[str] = [
            "ln -s -f {}/cuquantum/lib/libcustatevec.so.1 /usr/local/nvidia/lib64/libcustatevec.so.1"
            .format(__path_side_packages),
            "ln -s -f {}/cuquantum/lib/libcutensornet.so.2 /usr/local/nvidia/lib64/libcutensornet.so.2"
            .format(__path_side_packages),
            "ln -s -f {}/cutensor/lib/libcutensor.so.1 /usr/local/nvidia/lib64/libcutensor.so.1"
            .format(__path_side_packages),
        ]
        for command in list_commands_ln:
            exec_command_and_wait(
                __client,
                command,
                __verbose_mode
            )"""
        return next_version
