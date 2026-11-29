"""Launcher checks use fake control commands and never touch the GPU daemon."""

import json
import os
from pathlib import Path
import socket
import subprocess
import sys

import pytest


LAUNCHER = Path(__file__).resolve().parents[1] / 'scripts' / 'run_mps.sh'


@pytest.fixture
def fake_mps(tmp_path):
    pipe = tmp_path / 'pipe'
    pipe.mkdir()
    control = socket.socket(socket.AF_UNIX)
    control.bind(str(pipe / 'control'))
    binaries = tmp_path / 'bin'
    binaries.mkdir()
    env = dict(os.environ, PATH=f'{binaries}:{os.environ["PATH"]}',
               CUDA_MPS_PIPE_DIRECTORY=str(pipe), CUDA_VISIBLE_DEVICES='GPU-user-choice',
               MPS_STARTUP_TIMEOUT='1')
    try:
        yield binaries, env
    finally:
        control.close()


def install_control(binaries, body):
    command = binaries / 'nvidia-cuda-mps-control'
    command.write_text('#!/bin/bash\n' + body + '\n')
    command.chmod(0o755)


def launch(env):
    return subprocess.run(['bash', str(LAUNCHER), sys.executable, '-c',
                           'import os,json; print(json.dumps({k:os.environ[k] for k in '
                           '["CUDA_VISIBLE_DEVICES","CUDA_MPS_PIPE_DIRECTORY"]}))'],
                          env=env, text=True, capture_output=True, timeout=5)


def test_healthy_controller_preserves_environment_and_runs_command(fake_mps):
    binaries, env = fake_mps
    # No active server is valid: the controller starts one on first CUDA use.
    install_control(binaries, 'read -r query\n[[ "$query" == get_server_list ]]')
    result = launch(env)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {k: env[k] for k in
                                         ['CUDA_VISIBLE_DEVICES', 'CUDA_MPS_PIPE_DIRECTORY']}
    assert 'controller responded' in result.stderr


def test_unresponsive_controller_times_out_before_python(fake_mps):
    binaries, env = fake_mps
    install_control(binaries, 'exec sleep 30')
    result = launch(env)
    assert result.returncode == 124
    assert not result.stdout
    assert 'Training has not started' in result.stderr


def test_controller_error_stops_before_python(fake_mps):
    binaries, env = fake_mps
    install_control(binaries, 'exit 7')
    result = launch(env)
    assert result.returncode == 7 and not result.stdout


def test_missing_socket_stops_before_controller(fake_mps):
    _binaries, env = fake_mps
    env['CUDA_MPS_PIPE_DIRECTORY'] += '/missing'
    result = launch(env)
    assert result.returncode == 1 and 'socket not found' in result.stderr


@pytest.mark.parametrize('value', ['0', '-1', 'abc'])
def test_invalid_timeout_is_rejected(fake_mps, value):
    _binaries, env = fake_mps
    env['MPS_STARTUP_TIMEOUT'] = value
    result = launch(env)
    assert result.returncode == 2 and 'positive integer' in result.stderr
