"""Runtime-specific transports for persistent model workers."""

from abc import ABC, abstractmethod
import json


class WorkerTransport(ABC):
    """Minimal lifecycle and request interface used by the process manager."""

    def __init__(self, backend):
        self.backend = backend

    def prepare(self):
        self.backend.prepare()

    def validate_request_cwd(self, cwd):
        validator = getattr(self.backend, "validate_request_cwd", None)
        if validator is not None:
            validator(cwd)

    @abstractmethod
    def start(self, worker_name, socket_path, timeout):
        """Start one persistent worker."""

    @abstractmethod
    def request(self, worker_name, socket_path, message, timeout):
        """Send one request and return its decoded response object."""

    @abstractmethod
    def stop(self, worker_name, socket_path):
        """Stop and reap the worker, raising if cleanup is not confirmed."""


class ApptainerWorkerTransport(WorkerTransport):
    """Manage an Apptainer instance and its in-container request relay."""

    def __init__(self, backend, run_subprocess, extract_frame):
        super().__init__(backend)
        self.run_subprocess = run_subprocess
        self.extract_frame = extract_frame

    def _run(self, command, payload="", timeout=30.0):
        return self.run_subprocess(
            command,
            payload,
            self.backend.subprocess_env(),
            timeout,
        )

    def start(self, worker_name, socket_path, timeout):
        command = self.backend.build_instance_start_command(worker_name, socket_path)
        self._run(command, timeout=min(timeout, 60.0))

    def request(self, worker_name, socket_path, message, timeout):
        command = self.backend.build_instance_request_command(
            worker_name,
            socket_path,
            min(timeout, 30.0),
        )
        stdout, stderr = self._run(
            command,
            json.dumps(message, ensure_ascii=False),
            timeout,
        )
        return self.extract_frame(stdout, stderr)

    def stop(self, worker_name, socket_path):
        command = self.backend.build_instance_stop_command(worker_name)
        try:
            self._run(command, timeout=30.0)
            return
        except BaseException as stop_error:
            try:
                list_command = self.backend.build_instance_list_command(worker_name)
                stdout, _ = self._run(list_command, timeout=30.0)
                still_exists = any(
                    columns and columns[0] == worker_name
                    for columns in (line.split() for line in stdout.splitlines())
                )
            except BaseException:
                still_exists = True
            if still_exists:
                raise stop_error

