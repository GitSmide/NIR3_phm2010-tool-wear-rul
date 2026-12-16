# Сборка лёгкой версии ToolWear Monitor

Распакуйте архив в корень NIR3 рядом с src, results и .venv (с заменой).
Запустите ToolWearMonitor/build.bat. Или из корня NIR3:
```powershell
.\.venv\Scripts\python.exe .\ToolWearMonitor\build_release.py --project .
```
Будет создана папка ToolWearMonitor_portable без runtime и .venv. Она содержит setup.bat для установки, EXE (если доступен компилятор), start.bat, README и модели.
На компьютере пользователя до первого запуска нужен подходящий Python, интернет и свободное место. Запустите setup.bat; затем ToolWearMonitor.exe или start.bat.
Не включайте .venv и ENVIRONMENT_OK в релиз. Для выпуска копируйте папку до запуска setup.bat или исключите эти файлы и __pycache__.
