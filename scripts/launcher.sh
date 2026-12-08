#!/bin/bash
# Finds a suitable Python (3.12, or 3.13) on macOS / Linux and runs scripts/launcher.py with it.
# Usage: bash scripts/launcher.sh start|test [options]. PYTHON=/path/to/python3.12 overrides the search.

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$DIR" || exit 1

python_ok() {
    "$1" -c 'import sys; sys.exit(0 if sys.version_info[:2] in ((3, 12), (3, 13)) else 1)' >/dev/null 2>&1
}

find_python() {
    local candidates=()
    if [ -n "$PYTHON" ]; then
        candidates+=("$PYTHON")
    fi
    candidates+=(
        python3.12
        /Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12
        /usr/local/bin/python3.12
        /opt/homebrew/bin/python3.12
        python3.13
        /Library/Frameworks/Python.framework/Versions/3.13/bin/python3.13
        /usr/local/bin/python3.13
        /opt/homebrew/bin/python3.13
    )
    # On macOS /usr/bin/python3 is Apple's 3.9 (or a stub that asks to install developer tools): skip it.
    if [ "$(uname)" != "Darwin" ]; then
        candidates+=(python3 python)
    fi
    local c path
    for c in "${candidates[@]}"; do
        path="$(command -v "$c" 2>/dev/null)" || continue
        if python_ok "$path"; then
            echo "$path"
            return 0
        fi
    done
    return 1
}

PY="$(find_python)"
if [ -z "$PY" ]; then
    echo
    echo "ПОМИЛКА. Не знайдено Python 3.12 (або 3.13)."
    if [ "$(uname)" = "Darwin" ]; then
        echo "Встановіть Python 3.12 для macOS з сайту https://www.python.org/downloads/release/python-31210/"
        echo "(файл «macOS 64-bit universal2 installer»), потім запустіть програму ще раз."
    else
        echo "Встановіть Python 3.12 або 3.13 разом із модулем venv:"
        echo "  Ubuntu 24.04 і новіші, Debian 13:"
        echo "      sudo apt install python3 python3-venv"
        echo "  Ubuntu 22.04 (там немає 3.12 у стандартних репозиторіях):"
        echo "      sudo add-apt-repository ppa:deadsnakes/ppa"
        echo "      sudo apt install python3.12 python3.12-venv"
        echo "  Fedora:"
        echo "      sudo dnf install python3.12"
        echo "  Інші системи (наприклад, Debian 12 з Python 3.11): встановіть Python 3.12 будь-яким способом"
        echo "  і вкажіть шлях до нього:  PYTHON=/шлях/до/python3.12 bash start_linux.sh"
        echo "Потім запустіть програму ще раз: bash start_linux.sh"
    fi
    echo "Докладніше — у файлі 00_START_HERE.txt."
    exit 2
fi

exec "$PY" "$DIR/scripts/launcher.py" "$@"
