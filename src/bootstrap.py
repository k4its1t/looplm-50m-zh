import fcntl
import hashlib
import os
import subprocess
import sys
import venv
from pathlib import Path


HERE = Path(__file__).resolve().parent
WORK = Path(os.environ.get('LOOPLM_RUNTIME_DIR', str(HERE.parents[1] / 'work' / 'looplm_offline' / 'runtime')))
LOCK = HERE / 'requirements.lock'


def runtime():
    if sys.version_info[:2] != (3, 12) or os.uname().machine != 'arm64':
        raise SystemExit('请为 LOOPLM_PYTHON 指定本机 arm64 CPython 3.12 的完整路径。')
    WORK.mkdir(parents=True, exist_ok=True)
    destination = WORK / 'venv'
    python = destination / 'bin' / 'python'
    marker = WORK / 'wheel-lock.sha256'
    fingerprint = hashlib.sha256(LOCK.read_bytes()).hexdigest()
    with (WORK / 'install.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        if not (python.is_file() and marker.is_file() and marker.read_text().strip() == fingerprint):
            print('从工作区安装锁定的本地 wheels', flush=True)
            venv.EnvBuilder(with_pip=True).create(destination)
            subprocess.run([str(python), '-m', 'pip', '--isolated', '--disable-pip-version-check',
                            'install', '--no-index', '--no-cache-dir', '--no-input', '--require-hashes',
                            '--find-links', str(HERE / 'wheels'), '-r', str(LOCK)], check=True)
            marker.write_text(fingerprint + '\n', encoding='utf-8')
    return python


if __name__ == '__main__':
    interpreter = str(runtime())
    os.execv(interpreter, [interpreter, '-B', '-u', str(HERE / 'looplm.py'), *sys.argv[1:]])
