#!/bin/sh
set -eu
repo_dir=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
exec "$repo_dir/venv/bin/python" -u -m natnet_receiver.show_marker "$@"
