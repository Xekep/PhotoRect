# Разработка и выпуск PhotoRect

[Главная](../README.md) · [Руководство пользователя](guide.md) · [Workflow для трёх систем](../.github/workflows/windows.yml)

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

## Сборка Linux и macOS

Запустите [установку из исходников](../README.md#linux-и-macos) на целевой системе. Системный Tk должен открывать окна. Для Linux без дисплея используйте `xvfb-run -a` перед командами GUI и сборки.

```sh
.venv/bin/python -m pytest -q tests
.venv/bin/python tests/smoke_gui.py
.venv/bin/python scripts/build_posix.py
```

Скрипт упакует каталог Linux или приложение macOS в tar.gz, сохранив права запуска и символьные ссылки. Проверка приложения выполняется перед архивированием. Для проверки загрузки CPU-окружения без весов выполните `.venv/bin/python tests/smoke_runtime.py`. На Mac привязаны также Cmd+O, Cmd+S и Cmd+Z.

## Устройство проекта

| Файлы | Назначение |
| --- | --- |
| `photo_cleaner.py`, `studio_ui.py` | Состояние приложения, управление заданиями, окна, темы и обработка событий |
| `folder_review.py`, `review_ui.py`, `review_strip.py` | Хранилище очереди, фоновое распознавание, экспорт подтверждённых рамок и лента под областью просмотра |
| `photo_jobs.py` | Загрузка файлов и вычисления вне потока Tk. План рендеринга фиксирует параметры на момент запуска |
| `border_detector.py`, `paper_boundary.py`, `camera_edges.py` | Кандидаты границ, обрезанная бумага и фотографии с перспективой |
| `scan_boundary.py`, `scan_layout.py`, `scan_edges.py` | Поиск нескольких отпечатков, их нумерация и уточнение отдельной рамки |
| `edge_review.py`, `two_sides.py`, `angle_hint.py` | Перемещение закреплённых и свободных сторон, геометрические ограничения и подсказки |
| `scan_auto.py`, `frame_geometry.py` | Поворот по лицам, прямые углы обрезанных снимков и перенос правок при уточнении рамки |
| `color_tools.py`, `color_ui.py` | Расчёт и редактирование автокоррекции, насыщенность, красочность и восьмиканальный HSL |
| `preview.py` | Быстрый просмотр, отрисовка видимой области и фоновая обработка с проверкой актуальности |
| `grading.py`, `grade_ui.py` | Обработка цвета, кривые каналов, варианты и пользовательские пресеты |
| `recovery.py`, `edit_history.py` | Автосохранение одиночного скана и переходы по истории |
| `scan_metadata.py` | Перенос DPI, ICC и совместимых полей EXIF без повторного сжатия изображения |
| `monochrome.py` | Профили ЧБ, тоновые кривые и микшер восьми оттенков для 8- и 16-битных сканов |
| `photo_core.py`, `retouch.py` | Декодирование, преобразование, исправление повреждений, экспорт и проекты |
| `ai_pack.py`, `ai_wheels.json` | Загрузка и проверка пакета ИИ, запуск отдельного процесса |
| `ai_worker.py` | Вычисления PyTorch на GPU или CPU и обработка фрагментами |
| `restoration.py` | Поиск пыли, защита лиц, перенос текстуры и обработка маски |
| `windows_app.py`, `scripts/build_windows.py`, `version.py` | Оконная точка входа, самопроверка EXE, упаковка и версия |

В `photo_jobs.RenderPlan` поля `rect`, `filtered` и `restored` содержат выровненный кадр, прогноз SCUNet при силе 100% и результат смешивания и ретуши до цветокоррекции. Метод `reuse` проверяет зависимости каждого этапа. Массивы исходника, масок и замены бликов считаются неизменяемыми. Заменяйте их целиком при редактировании. В историю и проект промежуточные изображения не записываются. При экспорте используйте план с `export=True`, чтобы исключить неподтверждённую маску. Тесты зависимостей находятся в `tests/test_pipeline.py`.

В `photo_core.ToneCache` ключ освещения зависит от входного массива, экспозиции, баланса белого и пространственных поправок. Кривые и HSL применяются после освещения. Один кеш хранит до 96 МиБ дополнительных промежуточных пикселей. Для больших изображений цвет применяется к видимой области или вычисляется при экспорте. Фоновая задача получает снимок настроек. При изменении исходника или параметров номер задачи устаревает, и результат отбрасывается. В режиме «Вписать» предварительная фоновая обработка ограничена 32 Мп. Автоматически запускать ИИ из этой задачи нельзя, пользователь должен явно инициировать обработку.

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

## Локальный модуль ИИ

В EXE входят код обработки и список зависимостей. Пакет устанавливается отдельно в выбранную пользователем папку. В Windows используется Embedded Python 3.12.10 x64 и PyTorch 2.7.1 с CPU или CUDA 11.8. Linux и macOS получают CPython 3.12.11 из [python-build-standalone](https://github.com/astral-sh/python-build-standalone) и пакет PyTorch CPU. При изменении версии среды обновите `RUNTIME`, адреса и SHA-256 в `ai_pack.py` и `ai_wheels.json`. Веса загружаются из внешних источников. Перед распространением сверяйте условия каждого проекта и конкретных весов.

| Компонент | Источник |
| --- | --- |
| Заполнение выбранной области | [LaMa](https://github.com/advimman/lama), [TorchScript от Sanster](https://github.com/Sanster/models/releases/tag/add_big_lama) |
| Шумоподавление | [SCUNet](https://github.com/cszn/SCUNet), [scunet_color_real_psnr](https://github.com/cszn/KAIR/releases/tag/v1.0) |
| Поиск царапин | [Microsoft Bringing Old Photos Back to Life](https://github.com/microsoft/Bringing-Old-Photos-Back-to-Life), `checkpoints/detection/FT_Epoch_latest.pt` из архива global_checkpoints |
| Поиск лиц | [OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) |

Для дополнительных эффектов `ai_pack.install_extra` загружает общие зависимости в `extras-1` и только необходимые веса. В `ai_worker.py` загружаются [Spandrel](https://github.com/chaiNNer-org/spandrel), [GFPGAN v1.4](https://github.com/TencentARC/GFPGAN), [DDColor](https://github.com/piddnad/DDColor) и [Real-ESRGAN x2plus](https://github.com/xinntao/Real-ESRGAN). Перед распаковкой архивов и запуском моделей сверяется SHA-256. При наличии всех трёх дополнений `--self-test-ai` проверяет и их.

При подборе моделей и защите лиц использован опыт [filmscan-restore](https://github.com/ndm234234/filmscan-restore). PhotoRect реализует вычисления по весам SCUNet и детектора Microsoft. Обработка идёт фрагментами с перекрытием. PyInstaller включает `ai_worker.py` как файл данных. Его запускает отдельная среда. Обмен идёт через временные массивы NumPy без pickle и сообщения о ходе работы. `ai_pack.Worker` сериализует запросы, передаёт в stdin строку JSON с операцией и временной папкой и ждёт маркер `@done`. Один процесс хранит одну модель. Отмена, ошибка и две минуты простоя завершают процесс. Установщик запускает отдельную одноразовую проверку.

Обычная сборка и GitHub Actions проверяют базовые функции без загрузки моделей. После установки пакета запустите `.\.venv\Scripts\python.exe tests\smoke_ai.py` и `.\dist\PhotoRect.exe --self-test-ai`. Тесты используют синтетические изображения. Проверка приложения охватывает LaMa, поиск дефектов и SCUNet. Тест интерфейса дополнительно проверяет шторку, маску, прерывание и экспорт.

## GitHub Actions

[PhotoRect Desktop](../.github/workflows/windows.yml) запускается для запросов на слияние в `main`, при отправке изменений в `main`, при отправке тегов `v*` и вручную через **Run workflow**. Установка зависимостей, тесты и сборка выполняются в Windows, Ubuntu и macOS. Артефакт `PhotoRect-Windows-x64` хранится 14 дней.

Для выпуска проверьте `VERSION` в `version.py`, обновите [историю изменений](../CHANGELOG.md), отправьте проверенный коммит и создайте тег с префиксом `v`. Имя тега должно точно совпасть с версией программы с этим префиксом.

```powershell
$version = .\.venv\Scripts\python.exe -c "from version import VERSION; print(VERSION)"
git tag -a "v$version" -m "PhotoRect $version"
git push origin "v$version"
```

Только отправка подходящего тега запускает отдельное задание с правом записи. Оно проверяет SHA-256 артефакта и создаёт [черновик GitHub Release](https://cli.github.com/manual/gh_release_create). Перед публикацией проверьте вложения и текст релиза. Ручной запуск workflow дополнительно проверяет установку CPU-окружения в Linux и macOS и сохраняет артефакты без выпуска релиза.
