from paramiko.channel import ChannelFile
from paramiko.client import SSHClient


class MySSHClient(SSHClient):

    def exec_command_and_wait(
            self,
            command: str,
            verbose_mode: bool
    ) -> ChannelFile:
        stdout: ChannelFile
        stdin, stdout, stderr = self.exec_command(command)
        stdin.close()
        if verbose_mode:
            print(stdout.read())
            print(stderr.read())
        stdout.channel.recv_exit_status()
        return stdout
