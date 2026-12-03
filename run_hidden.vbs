' Manual start without a console window (autostart uses install_autostart.ps1 instead).
' Must stay in the project folder: it resolves paths relative to its own location.
Set fso = CreateObject("Scripting.FileSystemObject")
root = fso.GetParentFolderName(WScript.ScriptFullName)
CreateObject("WScript.Shell").Run """" & root & "\venv\Scripts\pythonw.exe"" """ & root & "\launcher.py""", 0, False
