# Tagid

Локальный голосовой ввод для Windows на русском, иврите и английском.
Держите клавишу, говорите, и текст появляется там, где стоит курсор: в любой программе.

Local push-to-talk dictation for Windows: Russian, Hebrew and English. Runs fully offline on your NVIDIA or Intel GPU.

**Страница программы:** https://shatunovsky.ai/tagid

## Скачать

Установщик лежит в [Releases](https://github.com/Ari-Shatunovsky/tagid/releases/latest).
При первом запуске программа скачивает модели распознавания речи (около 1,6 ГБ) с Hugging Face.

## Что нужно

- Windows 10 или 11, 64 бита.
- Видеокарта NVIDIA от 4 ГБ видеопамяти: RTX 20xx–50xx или GTX 16xx. На GTX 10xx работает, но медленнее.
- Или видеокарта Intel со свежим драйвером: Arc (отдельная или в Core Ultra 2xxV/2xxH/3xx) работает быстро;
  Core Ultra 1xx/2xxU и Iris Xe — в лёгком режиме, текст появляется через 2–4 секунды.

Программа сама выбирает движок: на NVIDIA — [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (CTranslate2, CUDA),
на Intel — [OpenVINO GenAI](https://github.com/openvinotoolkit/openvino.genai). Установщик один.
Если на Intel что-то не так, `Tagid.exe --engine-check` пишет рядом `engine_check.txt`: какой движок выбран и сколько занимает распознавание.

## Приватность

Распознавание идёт целиком на вашем компьютере, звук и текст никуда не отправляются.
В интернет программа ходит только чтобы скачать модели при первом запуске и раз в день проверить, нет ли новой версии.

## Сборка из исходников

Нужны Python 3.12, CUDA Toolkit 12 (для cuBLAS) и, для установщика, Inno Setup 6. OpenVINO ставится из `requirements.txt`.

```powershell
python -m venv venv
venv\Scripts\pip install -r requirements.txt pyinstaller
venv\Scripts\python main.py                         # запуск из исходников
venv\Scripts\python packaging\build.py --installer   # build\installer\TagidSetup-<версия>.exe
```

Настройки — `config.json`, словарь терминов — `glossary.txt`.

## Лицензия

Код — MIT. Сторонние библиотеки и модели — под своими лицензиями, список в `packaging/LICENSES.txt`.
