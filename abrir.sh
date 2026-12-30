#!/bin/bash
# Instala lo necesario la primera vez y abre la pieza. Uso: bash abrir.sh
set -e
cd "$(dirname "$0")"
[ "$(uname)" = Darwin ] || { echo "Esta pieza usa partes de macOS: sólo funciona en Mac."; exit 1; }
if [ ! -f .venv/listo ]; then
  P="$(command -v python3.11 || true)"
  [ -n "$P" ] || { echo "Falta Python 3.11. Instálalo desde https://www.python.org/downloads/release/python-3119/ y vuelve a correr: bash abrir.sh"; exit 1; }
  echo "Primera vez: instalo lo necesario en esta carpeta. Tarda unos minutos."
  "$P" -m venv .venv
  .venv/bin/python -m pip install -q --disable-pip-version-check -r requirements.txt
  touch .venv/listo
fi
exec .venv/bin/python guernica.py "$@"
