"""One-click launcher of the release copy: installs the libraries once, then starts the web app or the tests.

Called by START_WINDOWS.bat / START_MACOS.command / start_linux.sh (mode ``start``) and by
RUN_TESTS_WINDOWS.bat / run_tests.sh (mode ``test``) with a system Python 3.12 (or 3.13). Uses only the
standard library, so it runs before anything is installed.

First run: creates ``.venv`` inside the program folder, upgrades pip and installs ``requirements-lock.txt``
(exact versions; on Linux PyTorch comes from the CPU-only index), then writes a marker so later runs skip
the installation. The web app runs fully offline: the pretrained models are in ``models_cache/`` and the
trained ones in ``outputs/checkpoints/``.

    python scripts/launcher.py start [--port 8050] [--no-browser] [--reinstall]
    python scripts/launcher.py test [--all] [extra pytest arguments]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import sysconfig
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENV = ROOT / ".venv"
LOCK = ROOT / "requirements-lock.txt"
MANIFEST = ROOT / "scripts" / "release_manifest.json"
MARKER = VENV / "semconsist-install-ok.json"
MODELS = ROOT / "models_cache"
SUPPORTED = ((3, 12), (3, 13))
DEFAULT_PORT = 8050  # not 5000: macOS AirPlay Receiver listens there
TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"
PYPI_INDEX = "https://pypi.org/simple"
IMPORT_CHECK = "import torch, torchvision, transformers, flask, markdown, sklearn, pandas, pymorphy3; " \
               "print('torch', torch.__version__)"
# Optional: the YOLO detector only enriches explanations (semconsist.detect degrades gracefully). On a minimal
# Linux, opencv (imported by ultralytics) misses the system libraries libGL.so.1 / libglib-2.0.so.0.
OPTIONAL_CHECK = "import ultralytics"
LINE = "-" * 70


def say(text: str = "") -> None:
    print(text, flush=True)


def header(text: str) -> None:
    say()
    say(LINE)
    say(text)
    say(LINE)


def fail(text: str, code: int = 1) -> int:
    say()
    say("ПОМИЛКА. " + text)
    say("Докладніше — у файлі 00_START_HERE.txt, розділ «Якщо щось не працює».")
    return code


def venv_python() -> Path:
    return VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def lock_hash() -> str:
    return hashlib.sha256(LOCK.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------- checks

def check_python() -> str | None:
    if sys.version_info[:2] not in SUPPORTED:
        return (f"Цей Python має версію {platform.python_version()}, а програмі потрібен Python 3.12 "
                f"(підійде й 3.13). Встановіть Python 3.12 з https://www.python.org/downloads/ і запустіть ще раз.")
    # PyTorch for Windows exists only for 64-bit x64 Python ("win-amd64"): not for 32-bit or ARM64 builds.
    # sysconfig describes the Python build itself (platform.machine() reports the CPU, e.g. ARM64 under emulation).
    build = sysconfig.get_platform()
    if os.name == "nt" and build != "win-amd64":
        kind = "32-бітний" if sys.maxsize <= 2 ** 32 else f"збірка для {build}"
        return (f"Цей Python {platform.python_version()} — {kind}, а бібліотека PyTorch для Windows випускається "
                "лише для 64-бітного Python (x64).\nВстановіть з python.org файл «Windows installer (64-bit)»: "
                "https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe (з галочкою «Add python.exe "
                "to PATH»), а невідповідний Python видаліть у «Параметри → Програми», і запустіть ще раз.")
    return None


def _macos_major() -> int:
    try:
        return int(platform.mac_ver()[0].split(".")[0])
    except ValueError:
        return 0


def _mismatched(expected: dict) -> list[str]:
    bad = []
    for rel, size in expected.items():
        try:
            ok = (ROOT / rel).stat().st_size == size
        except OSError:
            ok = False
        if not ok:
            bad.append(rel)
    return bad


def check_files() -> str | None:
    """The model files of the release are in place with their original sizes (catches an incomplete unzip)."""
    if not MANIFEST.exists():
        return None  # running from the development folder, not from the release
    try:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    changed = _mismatched(manifest.get("checkpoints") or {})
    if changed:  # the site still works (zero-shot fallback), so only a warning
        say("УВАГА: донавчені моделі в outputs/checkpoints відсутні або змінені: " + ", ".join(changed[:4]))
    bad = _mismatched(manifest.get("models") or {})
    if not bad:
        return None
    shown = "\n  ".join(bad[:8]) + ("\n  …" if len(bad) > 8 else "")
    return (f"Архів розпаковано не повністю: бракує або пошкоджено {len(bad)} файл(ів) моделей, наприклад:\n"
            f"  {shown}\n"
            "Розпакуйте архів ще раз повністю, бажано в коротку теку (наприклад C:\\magisterska-program), "
            "і перевірте, що на диску достатньо місця.")


# ---------------------------------------------------------------------------- installation

def run(cmd: list[str], **kwargs) -> int:
    try:
        return subprocess.call(cmd, **kwargs)
    except OSError as exc:
        say(f"Не вдалося запустити {cmd[0]}: {exc}")
        return 1


def venv_works(with_pip: bool = False) -> bool:
    """The Python of .venv starts (and, with ``with_pip``, has a working pip: a venv made without ensurepip,
    e.g. on Debian / Ubuntu without the python3.X-venv package, or interrupted while pip upgraded itself)."""
    py = venv_python()
    if not py.exists():
        return False
    args = ["-m", "pip", "--version", "--disable-pip-version-check"] if with_pip else ["-c", "import sys"]
    try:
        return subprocess.call([str(py), *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0
    except OSError:
        return False


def prepare_venv(fresh: bool) -> int:
    """Make sure .venv exists and has pip: repair pip in place if possible, otherwise recreate .venv."""
    if not fresh and venv_works(with_pip=True):
        return 0
    say("\n[1/3] Створення віртуального середовища Python (.venv)…")
    if not fresh and venv_works():
        say("У наявній теці .venv немає робочого pip — відновлюю його…")
        run([str(venv_python()), "-m", "ensurepip", "--upgrade", "--default-pip"], stdout=subprocess.DEVNULL)
    if fresh or not venv_works(with_pip=True):
        if VENV.exists():
            say("Створюю .venv заново…")
        run([sys.executable, "-m", "venv"] + (["--clear"] if VENV.exists() else []) + [str(VENV)])
    if venv_works(with_pip=True):
        return 0
    hint = ""
    if sys.platform.startswith("linux"):
        ver = f"{sys.version_info[0]}.{sys.version_info[1]}"
        hint = (f"\nСхоже, у системі бракує модуля venv / ensurepip. У Ubuntu / Debian встановіть його:\n"
                f"    sudo apt install python{ver}-venv\n"
                f"(у Fedora — sudo dnf install python{ver}), потім запустіть програму ще раз.")
    return fail("Не вдалося створити віртуальне середовище .venv з pip. Перевірте, що тека програми не лише "
                "для читання (архів має бути розпакований) і що це повноцінний Python з python.org." + hint)


def installed() -> bool:
    if not (MARKER.exists() and venv_works()):
        return False
    try:
        marker = json.loads(MARKER.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return marker.get("lock_sha256") == lock_hash()


def install(force: bool = False) -> int:
    if not force and installed():
        return 0
    header("Перший запуск: встановлення бібліотек (лише один раз)")
    say("Програма створить у своїй теці підтеку .venv і завантажить потрібні бібліотеки")
    say("(PyTorch, Transformers, Flask та інші, близько 2 ГБ на диску).")
    say("Це займає приблизно 5–15 хвилин залежно від швидкості інтернету.")
    say("Не закривайте це вікно. Наступні запуски будуть швидкими й без інтернету.")
    free_gb = shutil.disk_usage(ROOT).free / 1e9
    if free_gb < 4:
        say(f"\nУВАГА: на диску вільно лише {free_gb:.1f} ГБ, а для бібліотек потрібно близько 3 ГБ.")
    if os.name == "nt" and len(str(VENV)) > 110:
        say("\nУВАГА: шлях до теки програми дуже довгий. Якщо встановлення завершиться помилкою про довгі "
            "шляхи (path too long / No such file or directory), перенесіть теку ближче до кореня диска, "
            "наприклад у C:\\magisterska-program, і запустіть ще раз.")

    code = prepare_venv(fresh=force)  # --reinstall: a clean .venv
    if code:
        return code
    py = str(venv_python())
    say("\n[2/3] Оновлення pip…")
    if run([py, "-m", "pip", "install", "--upgrade", "--disable-pip-version-check", "pip"]) != 0:
        say("Не вдалося оновити pip — продовжую з наявною версією.")

    say("\n[3/3] Встановлення бібліотек з requirements-lock.txt (точні перевірені версії)…")
    cmd = [py, "-m", "pip", "install", "--disable-pip-version-check", "--only-binary=:all:",
           "--retries", "10", "--timeout", "60", "-r", LOCK.name]  # cwd=ROOT: short paths in the log
    if sys.platform.startswith("linux"):  # CPU-only PyTorch: no multi-gigabyte CUDA packages
        cmd += ["--index-url", TORCH_CPU_INDEX, "--extra-index-url", PYPI_INDEX]
    if run(cmd, cwd=ROOT) != 0:
        machine = platform.machine().lower()
        extra = ""
        if sys.platform == "darwin" and machine not in ("arm64", "aarch64"):
            extra = ("\nСхоже, це Mac з процесором Intel: PyTorch 2.14 для нього не випускається. "
                     "Потрібен Mac з Apple Silicon (M1–M4) і macOS 14+, або Windows / Linux.")
        elif sys.platform == "darwin" and 0 < _macos_major() < 14:
            extra = (f"\nPyTorch 2.14 потребує macOS 14 (Sonoma) або новішої, а цей Python бачить macOS "
                     f"{platform.mac_ver()[0]}.")
        return fail("Не вдалося встановити бібліотеки. Перевірте підключення до інтернету й запустіть ще раз "
                    "(уже завантажене не завантажуватиметься знову)." + extra)

    say("\nПеревірка встановлених бібліотек…")
    check = subprocess.run([py, "-c", IMPORT_CHECK], capture_output=True, text=True, encoding="utf-8",
                           errors="replace", env=app_env())
    if check.returncode != 0:
        say(check.stdout + check.stderr)
        hint = ""
        if os.name == "nt" and ("DLL" in check.stderr or "WinError" in check.stderr):
            hint = ("\nНа Windows це зазвичай означає, що бракує Microsoft Visual C++ Redistributable. "
                    "Встановіть його: https://aka.ms/vs/17/release/vc_redist.x64.exe і запустіть ще раз.")
        return fail("Бібліотеки встановилися, але не запускаються." + hint)
    say(check.stdout.strip())
    yolo = subprocess.run([py, "-c", OPTIONAL_CHECK], capture_output=True, text=True, encoding="utf-8",
                          errors="replace", env=app_env())
    if yolo.returncode != 0:
        reason = (yolo.stderr.strip().splitlines() or ["невідома помилка"])[-1]
        say(f"\nУВАГА: детектор об'єктів YOLO не запускається ({reason}).")
        say("Сайт працюватиме й без нього (висновок «відповідає / не відповідає» від детектора не залежить),")
        say("лише пояснення «що саме не так» можуть бути менш повними.")
        if sys.platform.startswith("linux"):
            say("Щоб увімкнути детектор, встановіть системні бібліотеки й перезапустіть програму:")
            say("    Ubuntu / Debian:  sudo apt install libgl1 libglib2.0-0")
            say("    Fedora:           sudo dnf install mesa-libGL glib2")
    MARKER.write_text(json.dumps({
        "lock_sha256": lock_hash(), "python": platform.python_version(), "platform": sys.platform,
        "machine": platform.machine(), "installed": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    say("Бібліотеки встановлено.")
    return 0


# ---------------------------------------------------------------------------- running

def app_env() -> dict:
    """Environment of the program: models only from the program folder, no network, UTF-8 everywhere."""
    env = dict(os.environ)
    for key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE", "PYTHONHOME", "PYTHONPATH",
                "SEMCONSIST_PATH_B_BACKBONE"):
        env.pop(key, None)
    env.update({
        "HF_HOME": str(MODELS),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "YOLO_OFFLINE": "1",
        "YOLO_CONFIG_DIR": str(MODELS / "ultralytics"),
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
    })
    return env


_NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def app_status(port: int, timeout: float = 2.0) -> dict | None:
    try:
        with _NO_PROXY.open(f"http://127.0.0.1:{port}/status", timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data if isinstance(data, dict) and "state" in data else None
    except (OSError, ValueError):
        return None


def port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def disable_quick_edit() -> None:
    """Windows console (conhost): a mouse click in the window starts a QuickEdit selection, and every program
    writing to the console then pauses until Esc, so the installation or the site seems to hang. Switch
    QuickEdit off for this window only (the console's own setting is not changed); best effort."""
    if os.name != "nt":
        return
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetStdHandle.restype = wintypes.HANDLE
        kernel32.GetStdHandle.argtypes = [wintypes.DWORD]
        kernel32.GetConsoleMode.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel32.SetConsoleMode.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        handle = kernel32.GetStdHandle(wintypes.DWORD(-10 & 0xFFFFFFFF))  # STD_INPUT_HANDLE
        mode = wintypes.DWORD()
        if handle and kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            enable_quick_edit, enable_extended_flags = 0x0040, 0x0080
            kernel32.SetConsoleMode(handle, (mode.value | enable_extended_flags) & ~enable_quick_edit)
    except Exception:
        pass


def open_browser(url: str, enabled: bool) -> None:
    if enabled:
        try:
            if webbrowser.open(url):
                say(f"Сайт відкрито в браузері: {url}")
                return
        except Exception:
            pass
    say(f"Відкрийте в браузері адресу: {url}")


def start(port: int, browser: bool) -> int:
    chosen = None
    for candidate in range(port, port + 20):
        if port_free(candidate):
            chosen = candidate
            break
        if app_status(candidate) is not None:  # the program is already running in another window
            say(f"\nПрограма вже працює (в іншому вікні) на порту {candidate}.")
            open_browser(f"http://127.0.0.1:{candidate}", browser)
            return 0
        say(f"Порт {candidate} зайнятий іншою програмою, пробую наступний…")
    if chosen is None:
        return fail(f"Не знайшлося вільного порту в діапазоні {port}–{port + 19}.")
    url = f"http://127.0.0.1:{chosen}"

    header("Запуск програми")
    say("Не закривайте це вікно, поки працюєте з сайтом. Щоб зупинити програму — закрийте вікно")
    say("або натисніть Ctrl+C.")
    say()
    # --quiet: no console line per HTTP request (warnings and errors are still shown)
    proc = subprocess.Popen([str(venv_python()), "-m", "webapp.app", "--port", str(chosen), "--quiet"], cwd=ROOT,
                            env=app_env())
    t0 = time.time()
    opened = announced = False
    try:
        while proc.poll() is None and not announced:  # afterwards: no more polling (keeps the log quiet)
            status = app_status(chosen, timeout=1.0)
            if status is not None and not opened:
                say()
                open_browser(url, browser)
                say("Моделі завантажуються в пам'ять (зазвичай 1–3 хвилини, стан видно на сторінці).")
                opened = True
            if status is not None and not announced:
                if status.get("ready"):
                    say(f"\nГОТОВО: моделі завантажено за {time.time() - t0:.0f} с, можна перевіряти описи "
                        f"({url}).")
                    say("Сайт працює без інтернету. Вікно не закривайте.")
                    announced = True
                elif status.get("state") == "error":
                    say(f"\nПОМИЛКА завантаження моделей: {status.get('error')}")
                    announced = True
            if not opened and time.time() - t0 > 180:
                say(f"Сервер довго не відповідає. Спробуйте відкрити {url} вручну.")
                opened = True
            time.sleep(1.0 if not opened else 3.0)
        proc.wait()
    except KeyboardInterrupt:
        say("\nЗупинка програми…")
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        return 0
    code = proc.returncode
    if code not in (0, None) and not opened:
        return fail(f"Сервер завершився з кодом {code}. Повідомлення вище підкажуть причину.")
    return 0 if code in (0, None) else code


def run_tests(extra: list[str], everything: bool) -> int:
    header("Автоматичні тести (pytest)")
    args = list(extra)
    if not everything and not any(a == "-m" or a.startswith("-m") for a in args):
        args = ["-m", "not slow"] + args
        say("Швидкі тести (без завантаження нейромереж), зазвичай до 1 хвилини.")
        say("Повний набір із справжніми моделями: додайте параметр --all.")
    else:
        say("Повний набір, разом із тестами на справжніх моделях (кілька хвилин).")
    say()
    code = run([str(venv_python()), "-m", "pytest", "-q", "-p", "no:cacheprovider", *args], cwd=ROOT,
               env=app_env())
    say()
    say("Усі тести пройдено." if code == 0 else f"Частина тестів не пройшла (код {code}); подробиці вище.")
    return code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Запуск програми (сайту) або тестів з автоматичним встановленням.")
    parser.add_argument("mode", choices=("start", "test"), nargs="?", default="start")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--no-browser", action="store_true", help="не відкривати браузер")
    parser.add_argument("--reinstall", action="store_true",
                        help="створити .venv заново й ще раз встановити бібліотеки")
    parser.add_argument("--all", action="store_true", help="тести: разом із повільними (справжні моделі)")
    args, extra = parser.parse_known_args(argv)
    if extra and args.mode != "test":
        parser.error(f"невідомі параметри: {' '.join(extra)}")

    disable_quick_edit()
    say(f"Тека програми: {ROOT}")
    say(f"Python: {platform.python_version()} ({sys.executable})")
    problem = check_python() or check_files()
    if problem:
        return fail(problem, 2)
    if not LOCK.exists():
        return fail(f"Не знайдено {LOCK.name}. Розпакуйте архів повністю.", 2)
    code = install(force=args.reinstall)
    if code:
        return code
    if args.mode == "test":
        return run_tests(extra, args.all)
    return start(args.port, not args.no_browser)


if __name__ == "__main__":
    sys.exit(main())
