; Inno Setup script for Optical Compass
#define AppName "Optical Compass"
#ifndef AppVersion
  #define AppVersion "1.0.0"
#endif
#ifndef DistDir
  #define DistDir "dist\OpticalCompass"
#endif
#ifndef OutDir
  #define OutDir "release"
#endif

[Setup]
AppId={{6B1E7A52-3C1D-4E8B-9A57-0F2D61C4B9A1}
AppName={#AppName}
AppVersion={#AppVersion}
DefaultDirName={autopf}\OpticalCompass
DefaultGroupName={#AppName}
UninstallDisplayIcon={app}\OpticalCompass.exe
OutputDir={#OutDir}
OutputBaseFilename=OpticalCompass-Setup-{#AppVersion}
Compression=lzma2
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequiredOverridesAllowed=dialog
WizardStyle=modern
SetupIconFile=app\icon.ico

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Shortcuts:"

[Files]
Source: "{#DistDir}\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\OpticalCompass.exe"
Name: "{group}\Uninstall {#AppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\OpticalCompass.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\OpticalCompass.exe"; Description: "Start {#AppName}"; Flags: nowait postinstall skipifsilent
