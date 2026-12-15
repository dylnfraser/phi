//! Windows backend, built on PowerShell and inline C# so no extra installs are needed:
//!
//! - volume: Core Audio `IAudioEndpointVolume`
//! - media: virtual media keys; current track via the system media session (GSMTC)
//! - lock: `LockWorkStation`; display sleep: `SC_MONITORPOWER`
//! - apps: `Start-Process` / `Stop-Process`; confirmed with `Get-Process` (name,
//!   window title, or file description)
//! - dark mode: `HKCU\...\Themes\Personalize` registry values
//! - file search: Windows Search index, else a bounded home-directory walk
//! - screenshot: .NET `Graphics.CopyFromScreen`
//! - OCR: built-in `Windows.Media.Ocr` (see [`windows_ocr`])

use std::path::PathBuf;

use super::{MediaAction, PowerAction, SysResult, SystemBackend, apps, search};
use crate::{
    BoxFuture,
    platform::{escape_powershell, powershell, run},
};

pub struct WindowsSystem;

/// Core Audio interop: `[FernAudio]::Volume` (0.0-1.0) and `[FernAudio]::Mute`.
const AUDIO_TYPE: &str = r#"
Add-Type -TypeDefinition @'
using System.Runtime.InteropServices;
[Guid("5CDF2C82-841E-4546-9722-0CF74078229A"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IAudioEndpointVolume {
  int f(); int g(); int h(); int i();
  int SetMasterVolumeLevelScalar(float fLevel, System.Guid pguidEventContext);
  int j();
  int GetMasterVolumeLevelScalar(out float pfLevel);
  int k(); int l(); int m(); int n();
  int SetMute([MarshalAs(UnmanagedType.Bool)] bool bMute, System.Guid pguidEventContext);
  int GetMute(out bool pbMute);
}
[Guid("D666063F-1587-4E43-81F1-B948E807363F"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IMMDevice { int Activate(ref System.Guid id, int clsCtx, int activationParams, out IAudioEndpointVolume aev); }
[Guid("A95664D2-9614-4F35-A746-DE8DB63617E6"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IMMDeviceEnumerator { int f(); int GetDefaultAudioEndpoint(int dataFlow, int role, out IMMDevice endpoint); }
[ComImport, Guid("BCDE0395-E52F-467C-8E3D-C4579291692E")] class MMDeviceEnumeratorComObject { }
public class FernAudio {
  static IAudioEndpointVolume Vol() {
    var enumerator = new MMDeviceEnumeratorComObject() as IMMDeviceEnumerator;
    IMMDevice dev = null;
    Marshal.ThrowExceptionForHR(enumerator.GetDefaultAudioEndpoint(0, 1, out dev));
    IAudioEndpointVolume epv = null;
    var epvid = typeof(IAudioEndpointVolume).GUID;
    Marshal.ThrowExceptionForHR(dev.Activate(ref epvid, 23, 0, out epv));
    return epv;
  }
  public static float Volume {
    get { float v = -1; Marshal.ThrowExceptionForHR(Vol().GetMasterVolumeLevelScalar(out v)); return v; }
    set { Marshal.ThrowExceptionForHR(Vol().SetMasterVolumeLevelScalar(value, System.Guid.Empty)); }
  }
  public static bool Mute {
    get { bool m; Marshal.ThrowExceptionForHR(Vol().GetMute(out m)); return m; }
    set { Marshal.ThrowExceptionForHR(Vol().SetMute(value, System.Guid.Empty)); }
  }
}
'@
"#;

/// user32 interop: `[FernUser32]::Key(vk)` taps a virtual key; `Monitor(state)` powers displays.
const USER32_TYPE: &str = r#"
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public class FernUser32 {
  [DllImport("user32.dll")] static extern void keybd_event(byte vk, byte scan, uint flags, UIntPtr extra);
  [DllImport("user32.dll")] static extern IntPtr SendMessage(IntPtr hWnd, uint msg, IntPtr wParam, IntPtr lParam);
  public static void Key(byte vk) { keybd_event(vk, 0, 1, UIntPtr.Zero); keybd_event(vk, 0, 3, UIntPtr.Zero); }
  public static void Monitor(int state) { SendMessage((IntPtr)0xFFFF, 0x0112, (IntPtr)0xF170, (IntPtr)state); }
}
'@
"#;

/// WinRT bridge for Windows PowerShell 5.1: `Await $op ([ResultType])` blocks on
/// an `IAsyncOperation<T>`. (PowerShell 7 dropped WinRT projection, so Fern always
/// launches `powershell.exe`.)
const WINRT_AWAIT: &str = r#"
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$fernAsTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
  $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and
  $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
function Await($op, [Type]$type) {
  $task = $fernAsTask.MakeGenericMethod($type).Invoke($null, @($op))
  $task.Wait(-1) | Out-Null
  $task.Result
}
"#;

/// Recognizes text in an image with the built-in `Windows.Media.Ocr` engine
/// (uses the user's profile languages; no install needed).
pub async fn windows_ocr(path: &std::path::Path) -> SysResult<String> {
    let target = escape_powershell(&path.to_string_lossy());
    ps(&format!(
        "{WINRT_AWAIT}
[Windows.Storage.StorageFile, Windows.Storage, ContentType = WindowsRuntime] | Out-Null
[Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType = WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics, ContentType = WindowsRuntime] | Out-Null
$file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync('{target}')) ([Windows.Storage.StorageFile])
$stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
$decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
$bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
if (-not $engine) {{ throw 'no OCR language pack installed (Settings > Time & language > Language)' }}
$result = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
$stream.Dispose()
$result.Lines | ForEach-Object {{ $_.Text }}"
    ))
    .await
}

/// Lists what [`apps::parse_windows_snapshot`] reads: the executable
/// `Start-Process '<app>'` would run, if it is on `PATH` or in the App Paths
/// registry (`X` line), and every process with its window title and file
/// description (`P` lines). Tabs and line breaks in titles become spaces.
fn running_apps_script(app: &str) -> String {
    let name = escape_powershell(app);
    format!(
        r#"$ErrorActionPreference = 'SilentlyContinue'
function Clean($s) {{ "$s" -replace '[\t\r\n]', ' ' }}
$exe = (Get-Command -Name '{name}' -CommandType Application | Select-Object -First 1).Source
if (-not $exe) {{
  foreach ($root in 'HKCU:', 'HKLM:') {{
    $key = $root + '\SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{name}.exe'
    $path = (Get-ItemProperty -LiteralPath $key).'(default)'
    if ($path) {{ $exe = $path.Trim('"'); break }}
  }}
}}
if ($exe) {{
  $desc = (Get-Item -LiteralPath $exe).VersionInfo.FileDescription
  "X`t$(Clean $exe)`t$(Clean $desc)"
}}
Get-Process | ForEach-Object {{
  "P`t$($_.ProcessName)`t$(Clean $_.MainWindowTitle)`t$(Clean $_.Description)"
}}"#
    )
}

async fn ps(script: &str) -> SysResult<String> {
    run(powershell(script)).await
}

impl SystemBackend for WindowsSystem {
    fn name(&self) -> &'static str {
        "windows"
    }

    fn get_volume(&self) -> BoxFuture<'_, SysResult<u8>> {
        Box::pin(async {
            let out = ps(&format!(
                "{AUDIO_TYPE}[math]::Round([FernAudio]::Volume * 100)"
            ))
            .await?;
            out.trim()
                .parse::<u8>()
                .map_err(|_| format!("unexpected volume output: {out}"))
        })
    }

    fn set_volume(&self, level: u8) -> BoxFuture<'_, SysResult<()>> {
        Box::pin(async move {
            let scalar = f32::from(level.min(100)) / 100.0;
            ps(&format!("{AUDIO_TYPE}[FernAudio]::Volume = {scalar}")).await?;
            Ok(())
        })
    }

    fn get_muted(&self) -> BoxFuture<'_, SysResult<bool>> {
        Box::pin(async {
            let out = ps(&format!("{AUDIO_TYPE}[FernAudio]::Mute")).await?;
            Ok(out.trim().eq_ignore_ascii_case("true"))
        })
    }

    fn set_muted(&self, muted: bool) -> BoxFuture<'_, SysResult<()>> {
        Box::pin(async move {
            let value = if muted { "$true" } else { "$false" };
            ps(&format!("{AUDIO_TYPE}[FernAudio]::Mute = {value}")).await?;
            Ok(())
        })
    }

    fn media(
        &self,
        action: MediaAction,
        _player: Option<String>,
    ) -> BoxFuture<'_, SysResult<String>> {
        Box::pin(async move {
            let (vk, msg) = match action {
                // Windows only has the toggle key.
                MediaAction::PlayPause | MediaAction::Play | MediaAction::Pause => {
                    (0xB3, "toggled playback")
                }
                MediaAction::Next => (0xB0, "skipped to next track"),
                MediaAction::Previous => (0xB1, "went to previous track"),
                MediaAction::Current => {
                    // Global System Media Transport Controls: whatever app owns
                    // the current media session (Spotify, browsers, Media Player).
                    let track = ps(&format!(
                        "{WINRT_AWAIT}
[Windows.Media.Control.GlobalSystemMediaTransportControlsSessionManager, Windows.Media.Control, ContentType = WindowsRuntime] | Out-Null
$mgr = Await ([Windows.Media.Control.GlobalSystemMediaTransportControlsSessionManager]::RequestAsync()) ([Windows.Media.Control.GlobalSystemMediaTransportControlsSessionManager])
$s = $mgr.GetCurrentSession()
if ($s) {{
  $p = Await ($s.TryGetMediaPropertiesAsync()) ([Windows.Media.Control.GlobalSystemMediaTransportControlsSessionMediaProperties])
  if ($p.Artist) {{ \"$($p.Title) by $($p.Artist)\" }} else {{ $p.Title }}
}}"
                    ))
                    .await?;
                    return Ok(if track.trim().is_empty() {
                        "nothing playing".to_owned()
                    } else {
                        track.trim().to_owned()
                    });
                }
            };
            ps(&format!("{USER32_TYPE}[FernUser32]::Key({vk})")).await?;
            Ok(msg.to_owned())
        })
    }

    fn power(&self, action: PowerAction) -> BoxFuture<'_, SysResult<()>> {
        Box::pin(async move {
            match action {
                PowerAction::LockScreen => {
                    crate::platform::run_cmd("rundll32.exe", &["user32.dll,LockWorkStation"])
                        .await?;
                }
                PowerAction::SleepDisplay => {
                    ps(&format!("{USER32_TYPE}[FernUser32]::Monitor(2)")).await?;
                }
            }
            Ok(())
        })
    }

    fn is_app_running(&self, app: String) -> BoxFuture<'_, SysResult<bool>> {
        Box::pin(async move {
            let out = ps(&running_apps_script(&app)).await?;
            apps::windows_app_running(&app, &apps::parse_windows_snapshot(&out))
        })
    }

    fn open_app(&self, app: String) -> BoxFuture<'_, SysResult<()>> {
        Box::pin(async move {
            ps(&format!("Start-Process '{}'", escape_powershell(&app)))
                .await
                .map_err(|_| format!("couldn't find an app named '{app}'"))?;
            Ok(())
        })
    }

    fn quit_app(&self, app: String) -> BoxFuture<'_, SysResult<()>> {
        Box::pin(async move {
            let name = escape_powershell(&app.replace(' ', ""));
            let out = ps(&format!(
                "$p = Get-Process -Name '{name}' -ErrorAction SilentlyContinue; \
                 if ($p) {{ $p | Stop-Process; 'ok' }} else {{ 'none' }}"
            ))
            .await?;
            if out.trim() == "ok" {
                Ok(())
            } else {
                Err(format!("no running app named '{app}'"))
            }
        })
    }

    fn set_dark_mode(&self, dark: Option<bool>) -> BoxFuture<'_, SysResult<()>> {
        Box::pin(async move {
            let key = r"HKCU:\Software\Microsoft\Windows\CurrentVersion\Themes\Personalize";
            let light = match dark {
                Some(d) => format!("{}", u8::from(!d)),
                None => format!(
                    "[int](-not [bool](Get-ItemProperty -Path '{key}' -Name AppsUseLightTheme).AppsUseLightTheme)"
                ),
            };
            ps(&format!(
                "$v = {light}; \
                 Set-ItemProperty -Path '{key}' -Name AppsUseLightTheme -Value $v; \
                 Set-ItemProperty -Path '{key}' -Name SystemUsesLightTheme -Value $v"
            ))
            .await?;
            Ok(())
        })
    }

    fn search_files(&self, query: String, limit: usize) -> BoxFuture<'_, SysResult<Vec<PathBuf>>> {
        Box::pin(async move {
            // Embedded in a double-quoted PowerShell string and a SQL literal.
            let sql_query = query
                .replace(['%', '_', '"', '$', '`'], "")
                .replace('\'', "''");
            let script = format!(
                "$c = New-Object -ComObject ADODB.Connection; \
                 $c.Open(\"Provider=Search.CollatorDSO;Extended Properties='Application=Windows';\"); \
                 $rs = $c.Execute(\"SELECT TOP {limit} System.ItemPathDisplay FROM SYSTEMINDEX WHERE System.FileName LIKE '%{sql_query}%'\"); \
                 while (-not $rs.EOF) {{ $rs.Fields.Item('System.ItemPathDisplay').Value; $rs.MoveNext() }}"
            );
            match ps(&script).await {
                Ok(out) if !out.trim().is_empty() => Ok(out
                    .lines()
                    .map(str::trim)
                    .filter(|l| !l.is_empty())
                    .map(PathBuf::from)
                    .collect()),
                _ => search::walk_home(query, limit).await,
            }
        })
    }

    fn capture_screen(&self, path: PathBuf) -> BoxFuture<'_, SysResult<()>> {
        Box::pin(async move {
            let target = escape_powershell(&path.to_string_lossy());
            ps(&format!(
                "Add-Type -AssemblyName System.Windows.Forms, System.Drawing; \
                 $b = [System.Windows.Forms.SystemInformation]::VirtualScreen; \
                 $bmp = New-Object System.Drawing.Bitmap $b.Width, $b.Height; \
                 $g = [System.Drawing.Graphics]::FromImage($bmp); \
                 $g.CopyFromScreen($b.Left, $b.Top, 0, 0, $bmp.Size); \
                 $bmp.Save('{target}', [System.Drawing.Imaging.ImageFormat]::Png); \
                 $g.Dispose(); $bmp.Dispose()"
            ))
            .await?;
            Ok(())
        })
    }
}
