# Разработка и выпуск PhotoRect

[Главная](../README.md) · [Руководство пользователя](guide.md) · [Workflow Windows](../.github/workflows/windows.yml)

## Окружение

Для воспроизведения сборки нужен 64-битный Python 3.15 с Tcl/Tk на Windows x64. Откройте PowerShell в корне проекта. Активация виртуального окружения не требуется.

```powershell
py -3.15 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements-build.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe photo_cleaner.py
```

Для запуска без терминала замените `python.exe` на `pythonw.exe`. Консольный запуск полезен при разработке, так как показывает ошибки Tk.

- `requirements.txt` содержит базовые зависимости для запуска из исходников. `start_windows.bat` использует системный Python и открывает терминал.
- `requirements-build.txt` фиксирует версии для тестирования и сборки EXE, включая PyInstaller и scikit-image. В этом наборе для Python 3.15 используется предварительная версия scikit-image 0.27.0rc1. При обновлении проверьте загрузку модулей ретуши внутри EXE.
- `install_retouch_windows.bat` нужен только для установки дополнительной ретуши при базовом запуске из исходников. Данные локальной установки лежат в `.retouch` и не попадают в Git.

## Устройство проекта

| Файлы | Назначение |
| --- | --- |
| `photo_cleaner.py`, `studio_ui.py` | Состояние приложения, управление заданиями, окна, темы и обработка событий |
| `photo_jobs.py` | Загрузка файлов и вычисления вне потока Tk. План рендеринга фиксирует параметры на момент запуска |
| `border_detector.py`, `paper_boundary.py`, `camera_edges.py` | Кандидаты границ, обрезанная бумага и фотографии с перспективой |
| `scan_boundary.py`, `scan_layout.py`, `scan_edges.py` | Поиск нескольких отпечатков, их нумерация и уточнение отдельной рамки |
| `edge_review.py`, `two_sides.py`, `angle_hint.py` | Перемещение закреплённых и свободных сторон, геометрические ограничения и подсказки |
| `photo_core.py`, `retouch.py` | Декодирование, преобразование, исправление повреждений, экспорт и проекты |
| `windows_app.py`, `scripts/build_windows.py`, `version.py` | Оконная точка входа, самопроверка EXE, упаковка и версия |

Границы на холсте хранятся в координатах рабочей копии. Для экспорта и измерения углов точки пересчитываются в исходные координаты по каждой оси отдельно. При изменении геометрии нужно сбрасывать зависящие от неё кеши, маску и выравнивание второго кадра. Не обращайтесь к Tk из фонового потока. Результаты передаются через очередь в главный цикл.

## Проверки

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests
.\.venv\Scripts\python.exe tests\smoke_gui.py
```

Для второй команды нужен графический сеанс Windows. Тест открывает окно с синтетическими изображениями, проверяет углы, нумерацию, переключение вариантов, перемещение сторон, отмену, проекты и экспорт. Без scikit-image часть проверок ретуши пропускается.

Для разбора конкретного снимка можно запустить `.\.venv\Scripts\python.exe inspect_contours.py "путь к фото.jpg"`. Результат появится в `photorect_diagnostics`. Включайте в тесты только синтетические данные или материалы, разрешённые для публикации. Проверьте содержимое изменений командой `git status --short` перед отправкой.

## Сборка переносимого приложения

```powershell
.\.venv\Scripts\python.exe scripts\build_windows.py
Get-FileHash -Algorithm SHA256 -LiteralPath .\dist\PhotoRect.exe
```

Скрипт собирает один оконный EXE через [PyInstaller](https://pyinstaller.org/en/stable/usage.html) с параметрами `--onefile --windowed`. Значок, версия Windows, сторонние лицензии и нативные библиотеки входят в сборку. Каталог `build` содержит промежуточные файлы. В `dist` появляются `PhotoRect.exe` и `PhotoRect.exe.sha256`. Подпись Authenticode в сборке не предусмотрена.

После сборки скрипт проверяет тип исполняемого файла AMD64 и подсистему Windows GUI, затем запускает автономную проверку. Чтобы повторить только её, выполните в PowerShell команду из каталога с правом записи.

```powershell
.\.venv\Scripts\python.exe -c "from pathlib import Path; from scripts.build_windows import verify; verify(Path('dist/PhotoRect.exe').resolve())"
```

При ошибке появится трассировка в терминале сборки. При прямом запуске `PhotoRect.exe --self-test` код завершения 0 означает успех, а при исключении приложение пытается записать файл `photorect-self-test.log` в текущий каталог. Самопроверка использует временные файлы и не обращается к пользовательским снимкам.

## GitHub Actions

[Windows](../.github/workflows/windows.yml) запускается для запросов на слияние в `main`, при отправке изменений в `main`, при отправке тегов `v*` и вручную через **Run workflow**. На Windows выполняются установка зависимостей, тесты и сборка. Артефакт `PhotoRect-Windows-x64` хранится 14 дней.

Для выпуска проверьте `VERSION` в `version.py`, обновите [историю изменений](../CHANGELOG.md), отправьте проверенный коммит и создайте тег с префиксом `v`. Имя тега должно точно совпасть с версией программы с этим префиксом.

```powershell
$version = .\.venv\Scripts\python.exe -c "from version import VERSION; print(VERSION)"
git tag -a "v$version" -m "PhotoRect $version"
git push origin "v$version"
```

Только отправка подходящего тега запускает отдельное задание с правом записи. Оно проверяет SHA-256 артефакта и создаёт [черновик GitHub Release](https://cli.github.com/manual/gh_release_create). Перед публикацией проверьте оба вложения и текст релиза. Ручной запуск workflow создаёт только артефакт.
