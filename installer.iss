
#define MyAppName "OrangeGlasses"
#define MyAppVersion "1.0.0"
#define MyAppPublisher "ILIKEORANGES"
#define MyAppURL "https://orangeglassesstudio.freedev.app/"

[Setup]
AppId={{23C4F3D5-D2C5-434B-AD22-C36C7D0DB65D}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
AppUpdatesURL={#MyAppURL}
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
OutputDir=Output
OutputBaseFilename=OrangeGlasses-Setup
UninstallDisplayIcon={app}\runtime\Scripts\python.exe
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
WizardStyle=modern
Compression=lzma2
SolidCompression=yes

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; Flags: unchecked

[Files]
Source: "launch_orangeglasses.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "client.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "sample.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "model.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "tokenizer.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "runtime-cpu-test\*"; DestDir: "{app}\runtime"; Flags: ignoreversion recursesubdirs createallsubdirs


[Icons]
Name: "{autoprograms}\{#MyAppName}"; Filen  ame: "{app}\runtime\Scripts\python.exe"; Parameters: """{app}\launch_orangeglasses.py"""; WorkingDir: "{app}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\runtime\Scripts\python.exe"; Parameters: """{app}\launch_orangeglasses.py"""; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\runtime\Scripts\python.exe"; Parameters: """{app}\launch_orangeglasses.py"""; WorkingDir: "{app}"; Description: "Launch OrangeGlasses"; Flags: postinstall nowait skipifsilent
