; Official Windows Installer for Jimmy (Inno Setup 6)
;
; Builds a per-user installer (`Jimmy-Setup-x86_64.exe`) that requires NO admin
; elevation, installs to %LOCALAPPDATA%\Programs\Jimmy, creates Start Menu &
; optional Desktop / Login Autostart entries, registers PATH, and upgrades cleanly.
;
; Compile with:
;   iscc /DMyAppVersion=0.2.0 /DMyBinaryPath=dist\jimmy-x86_64-pc-windows-msvc.exe packaging\windows\jimmy.iss

#ifndef MyAppVersion
  #define MyAppVersion "0.1.1"
#endif
#ifndef MyBinaryPath
  #define MyBinaryPath "..\..\dist\jimmy.exe"
#endif
#ifndef MyOutputDir
  #define MyOutputDir "..\..\dist"
#endif

[Setup]
AppId={{9F4C6E2B-7B41-4A9F-B2A1-4B08D5E71F21}}
AppName=Jimmy
AppVersion={#MyAppVersion}
AppVerName=Jimmy {#MyAppVersion}
AppPublisher=dashw00d
AppPublisherURL=https://github.com/dashw00d/jimmy
AppSupportURL=https://github.com/dashw00d/jimmy/issues
AppUpdatesURL=https://github.com/dashw00d/jimmy/releases
DefaultDirName={localappdata}\Programs\Jimmy
DefaultGroupName=Jimmy
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir={#MyOutputDir}
OutputBaseFilename=Jimmy-Setup-x86_64
SetupIconFile=..\..\crates\jimmy\assets\jimmy.ico
UninstallDisplayIcon={app}\jimmy.exe
UninstallDisplayName=Jimmy
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
CloseApplications=yes
CloseApplicationsFilter=jimmy.exe
ChangesEnvironment=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a &Desktop shortcut"; GroupDescription: "Additional shortcuts:"
Name: "autostart"; Description: "Start Jimmy automatically when I sign in to Windows"; GroupDescription: "Startup:"
Name: "addpath"; Description: "Add Jimmy CLI to your user PATH"; GroupDescription: "Command line:"; Flags: checkedonce

[Files]
Source: "{#MyBinaryPath}"; DestDir: "{app}"; DestName: "jimmy.exe"; Flags: ignoreversion
Source: "..\..\crates\jimmy\assets\jimmy.ico"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\THIRD_PARTY.md"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\Jimmy"; Filename: "{app}\jimmy.exe"; Parameters: "plaud"; IconFilename: "{app}\jimmy.ico"; Comment: "Always-on local voice assistant & Plexa operator"
Name: "{autoprograms}\Check for Jimmy Updates"; Filename: "{app}\jimmy.exe"; Parameters: "update"; IconFilename: "{app}\jimmy.ico"
Name: "{autoprograms}\Uninstall Jimmy"; Filename: "{uninstallexe}"
Name: "{autodesktop}\Jimmy"; Filename: "{app}\jimmy.exe"; Parameters: "plaud"; IconFilename: "{app}\jimmy.ico"; Tasks: desktopicon

[Registry]
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: string; ValueName: "Jimmy"; ValueData: """{app}\jimmy.exe"" plaud"; Flags: uninsdeletevalue; Tasks: autostart

[Run]
Filename: "{app}\jimmy.exe"; Parameters: "plaud"; Description: "Launch Jimmy now (downloads voice models automatically on first run)"; Flags: nowait postinstall skipifsilent

[Code]
const
  EnvKey = 'Environment';

procedure AddToUserPath(Dir: string);
var
  Paths: string;
begin
  if not RegQueryStringValue(HKEY_CURRENT_USER, EnvKey, 'Path', Paths) then
    Paths := '';
  if Pos(';' + Uppercase(Dir) + ';', ';' + Uppercase(Paths) + ';') > 0 then
    Exit;
  if (Length(Paths) > 0) and (Paths[Length(Paths)] <> ';') then
    Paths := Paths + ';';
  Paths := Paths + Dir;
  RegWriteExpandStringValue(HKEY_CURRENT_USER, EnvKey, 'Path', Paths);
end;

procedure RemoveFromUserPath(Dir: string);
var
  Paths, UpperPaths, UpperDir: string;
  P: Integer;
begin
  if not RegQueryStringValue(HKEY_CURRENT_USER, EnvKey, 'Path', Paths) then
    Exit;
  UpperPaths := ';' + Uppercase(Paths) + ';';
  UpperDir := ';' + Uppercase(Dir) + ';';
  P := Pos(UpperDir, UpperPaths);
  if P = 0 then
    Exit;
  Delete(Paths, P, Length(Dir) + 1);
  if (Length(Paths) > 0) and (Paths[1] = ';') then
    Delete(Paths, 1, 1);
  if (Length(Paths) > 0) and (Paths[Length(Paths)] = ';') then
    Delete(Paths, Length(Paths), 1);
  RegWriteExpandStringValue(HKEY_CURRENT_USER, EnvKey, 'Path', Paths);
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if (CurStep = ssPostInstall) and WizardIsTaskSelected('addpath') then
    AddToUserPath(ExpandConstant('{app}'));
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usPostUninstall then
    RemoveFromUserPath(ExpandConstant('{app}'));
end;
