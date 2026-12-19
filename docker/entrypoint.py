"""Container entrypoint (root): hand the env file to the server on a pipe, then drop to printer.

Agents run as printer, the server's uid, so a secret in any process environment
or agent-readable file is theirs. Compose's ``env_file`` would put every secret
in the container config, so in docker-init's environment and in every ``docker
exec`` process: agents can read a ``-u printer`` operator shell's environment
while it runs. Instead the host .env is bind-mounted read-only under root-only
/etc/printer, and only this script reads it. The server takes the values from
the pipe (PRINTER_ENV_FD, see printer.support.hardening) into its heap, never an
exec-time environment block, seals them out of ``os.environ`` once its loaders
have read them, and turns non-dumpable so no process of its uid can read its
memory. The file is read at each container start, and its values override
compose ``environment:`` entries.

The image sets no HOME: a root ``docker exec`` would otherwise run printer's
agent-writable dotfiles (~/.bashrc, the user site-packages). It is set here, for
the server alone. Runs under the venv's Python with -I and imports nothing from
printer.
"""

import fcntl
import json
import os
import sys

from dotenv import dotenv_values

ENV_FILE = "/etc/printer/env"

if os.geteuid() != 0:
    sys.exit("entrypoint must start as root; it drops the server to printer")
if not os.path.isfile(ENV_FILE):
    sys.exit(f"{ENV_FILE} missing: compose must mount the host .env there")
payload = json.dumps({k: v for k, v in dotenv_values(ENV_FILE).items() if v is not None}).encode()
r, w = os.pipe()
# Nothing reads the pipe until the server starts: a payload past its buffer would hang boot.
if len(payload) > fcntl.fcntl(w, fcntl.F_GETPIPE_SZ):
    sys.exit("env file too large for the startup pipe")
os.write(w, payload)
os.close(w)
os.set_inheritable(r, True)
env = {
    **os.environ,
    "HOME": "/home/printer",
    "USER": "printer",
    "LOGNAME": "printer",
    "PRINTER_ENV_FD": str(r),
}
setpriv = [
    "setpriv",
    "--reuid=printer",
    "--regid=printer",
    "--init-groups",
    "--inh-caps=-all",
    "--no-new-privs",
    "--",
]
os.execve("/usr/bin/setpriv", [*setpriv, "printer", *sys.argv[1:]], env)
