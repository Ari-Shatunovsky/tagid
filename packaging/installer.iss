; Inno Setup script - per-user installer (no admin rights) for the portable build.
;   venv\Scripts\python.exe packaging\build.py --installer
; Models are downloaded by the app on first run; "build.py --with-models --installer" puts them
; into the installer instead (offline installer, ~2 GB).
; Output: build\installer\TagidSetup-<version>.exe

#define AppName "Tagid"
#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#define Dist "..\build\dist\Tagid"

[Setup]
AppId={{6B0E8C2E-5A3B-4F1D-9C7A-2D4E8F1A9B30}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher={#AppName}
DefaultDirName={localappdata}\Programs\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
OutputDir=..\build\installer
OutputBaseFilename=TagidSetup-{#AppVersion}
Compression=lzma2/normal
SolidCompression=no
DiskSpanning=no
UninstallDisplayIcon={app}\Tagid.exe
InfoAfterFile=after_install.txt
CloseApplications=yes
WizardStyle=modern

[Languages]
Name: "ru"; MessagesFile: "compiler:Languages\Russian.isl"
Name: "en"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "autostart"; Description: "Запускать вместе с Windows"; GroupDescription: "Дополнительно:"

[Files]
Source: "{#Dist}\*"; DestDir: "{app}"; Excludes: "config.json,usage.json,logs\*,models\*"; Flags: recursesubdirs ignoreversion
Source: "{#Dist}\models\*"; DestDir: "{app}\models"; Flags: recursesubdirs ignoreversion nocompression skipifsourcedoesntexist
Source: "{#Dist}\config.json"; DestDir: "{app}"; Flags: onlyifdoesntexist

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\Tagid.exe"
Name: "{group}\Удалить {#AppName}"; Filename: "{uninstallexe}"

[Registry]
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: string; ValueName: "{#AppName}"; \
  ValueData: """{app}\Tagid.exe"" --delay 15"; Flags: uninsdeletevalue; Tasks: autostart

[Run]
Filename: "{app}\Tagid.exe"; Description: "Запустить {#AppName}"; Flags: nowait postinstall skipifsilent

[UninstallRun]
Filename: "{sys}\taskkill.exe"; Parameters: "/F /IM Tagid.exe /IM TagidHotkey.exe"; Flags: runhidden; RunOnceId: "KillApp"

[UninstallDelete]
Type: filesandordirs; Name: "{app}\logs"
Type: filesandordirs; Name: "{app}\recordings"
Type: filesandordirs; Name: "{app}\models"
Type: files; Name: "{app}\usage.json"

[Code]
function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Code: Integer;
begin
  Exec(ExpandConstant('{sys}\taskkill.exe'), '/F /IM Tagid.exe /IM TagidHotkey.exe', '',
       SW_HIDE, ewWaitUntilTerminated, Code);
  Result := '';
end;
