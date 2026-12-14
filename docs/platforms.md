# Platform Guide

Fern's core (REPL, HTTP server, Needle routing, memory, calculator, timers, web and dev tools) works the same everywhere. OS integrations come from the `system` toolset, which picks a backend for the current OS, and from the macOS-only `apple` toolset.

Fern never needs a helper you have to compile. Each OS feature uses whichever command-line tool it finds on `PATH`, tried in the order listed below. Run `fern --doctor` to see which ones it found.

---

## macOS

Everything works with a stock install.

| Feature | Uses | Notes |
|---|---|---|
| Volume, media, dark mode, quit app | AppleScript (`osascript`) | Media control targets Music by default; set `media_player = "Spotify"` to change it. |
| Open app | `open -a` | |
| Lock screen / sleep display | System Events, `pmset` | |
| File search | Spotlight (`mdfind`) | Falls back to a home-directory walk if Spotlight returns nothing. |
| Screenshot | `screencapture` | Needs **Screen Recording** permission for your terminal. |
| Screen OCR | Apple Vision (in-process) | Or `ocr_backend = "tesseract"` with `brew install tesseract`. |
| Calendar & Reminders | EventKit (in-process) | Prompts for access on first use. Set `calendar_backend`/`reminders_backend = "applescript"` to use AppleScript instead. |
| Notes, Shortcuts | AppleScript, `shortcuts` | |
| Notifications, speech | `osascript`, `say` | |
| Hotkey daemon | `CGEventTap` | Needs **Accessibility** permission. Supports `option+space` (default) and `cmd+shift+f`. |

Permissions are granted to the app that runs Fern (Terminal, iTerm, your IDE). Fern embeds an `Info.plist` with Calendar and Reminders usage strings so macOS can show its permission prompt.

Optional: `brew install sox ffmpeg whisper-cpp tesseract`.

---

## Linux

The `system` backend uses common desktop tools. Install the ones for the features you want:

| Feature | Tried in order | Debian/Ubuntu | Fedora | Arch |
|---|---|---|---|---|
| Volume / mute | `wpctl`, `pactl`, `amixer` | `wireplumber` or `pulseaudio-utils` or `alsa-utils` | `wireplumber` | `wireplumber` |
| Media control | `playerctl` | `playerctl` | `playerctl` | `playerctl` |
| Lock screen | `loginctl lock-session`, `xdg-screensaver lock` | (systemd) / `xdg-utils` | | |
| Sleep display | X11: `xset dpms force off`. Wayland: `kscreen-doctor` (KDE), `swaymsg`, `hyprctl`, `wlopm`, or Mutter via `busctl` (GNOME) | `x11-xserver-utils` | `xset` | `xorg-xset` |
| Open app | `gtk-launch <app>`, then the binary on `PATH` | `libgtk-3-bin` | `gtk3` | `gtk3` |
| Quit app | `pkill -i -x <name>` | `procps` | `procps-ng` | `procps-ng` |
| Dark mode | `plasma-apply-colorscheme` (KDE), else `gsettings` (GNOME, GTK desktops) | `libglib2.0-bin` | `glib2` | `glib2` |
| File search | `plocate`, `locate`, then a home walk | `plocate` | `plocate` | `plocate` |
| Screenshot | `grim` (Wayland), `gnome-screenshot`, `spectacle`, `scrot`, `import` | `grim` / `gnome-screenshot` / `scrot` | | |
| Screen OCR | `tesseract` | `tesseract-ocr` | `tesseract` | `tesseract` |
| Notifications | `notify-send` | `libnotify-bin` | `libnotify` | `libnotify` |
| Speech | `espeak-ng`, `espeak`, `spd-say` | `espeak-ng` | `espeak-ng` | `espeak-ng` |
| Microphone | `rec` (sox), `ffmpeg` (PulseAudio input) | `sox`, `ffmpeg` | | |
| Battery context | `/sys/class/power_supply` (built in) | | | |
| Network context | `nmcli`, `iwgetid`, then `ip route` | `network-manager` | | |
| Clipboard context | `wl-paste`, `xclip`, `xsel` | `wl-clipboard` / `xclip` | | |
| Active window context | `xdotool` (X11) | `xdotool` | | |

**Media players:** `playerctl` controls any MPRIS player (Spotify, Firefox, Chromium, VLC, mpv with `mpv-mpris`). Without a player name it controls the active one; set `media_player = "spotify"` to pin one.

**Apps:** `open firefox` tries `gtk-launch firefox` (the `.desktop` id), then runs `firefox` from `PATH`. Multi-word names become dashed ids (`"visual studio code"` → `visual-studio-code`).

**Hotkey daemon:** global hotkeys work on **X11** (default `ctrl+alt+space`). Wayland doesn't let apps grab global keys, so the daemon falls back to "press Enter" in the terminal. Instead, bind **`fern --listen`** (one voice turn, then exit) to a shortcut in your desktop's keyboard settings or compositor config, e.g. sway: `bindsym Ctrl+Alt+space exec fern --listen`.

**Dark mode** switches KDE Plasma between Breeze Dark and Breeze Light, and on GNOME/GTK desktops sets `color-scheme` (and `gtk-theme`). Other desktops aren't supported yet.

---

## Windows

The backend uses PowerShell and inline C# that ships with Windows, so nothing extra is required for system control.

| Feature | Uses |
|---|---|
| Volume / mute | Core Audio (`IAudioEndpointVolume`) |
| Media play/pause/next/previous | Virtual media keys (any app that responds to them) |
| Lock screen | `rundll32 user32.dll,LockWorkStation` |
| Sleep display | `SC_MONITORPOWER` broadcast |
| Open app | `Start-Process <name>` (anything in `PATH` or App Paths, e.g. `chrome`, `notepad`, `spotify`) |
| Quit app | `Stop-Process -Name <name>` (process name without `.exe`, spaces removed) |
| Dark mode | `HKCU\Software\Microsoft\Windows\CurrentVersion\Themes\Personalize` |
| File search | Windows Search index, then a home walk |
| Screenshot | .NET `Graphics.CopyFromScreen` (all monitors) |
| Screen OCR | Built-in `Windows.Media.Ocr` (uses your installed language packs); `ocr_backend = "tesseract"` for Tesseract |
| Current track | System media session (GSMTC): Spotify, browsers, Media Player |
| Battery / network / clipboard / active window context | `Win32_Battery`, `netsh wlan`, `Get-Clipboard`, `GetForegroundWindow` |
| Notifications | PowerShell balloon tip |
| Speech | `System.Speech` (SAPI); `tts_voice` selects an installed voice by name |
| Hotkey daemon | `RegisterHotKey` via `global-hotkey` (default `ctrl+alt+space`) |
| Microphone | `rec` (sox) or `ffmpeg` (DirectShow default device) |

The config file lives at `%APPDATA%\fern\config.toml`.

---

## Calendar & Reminders everywhere (CalDAV)

The `caldav` toolset gives every OS the same `calendar` and `reminders` tools as the macOS `apple` toolset, backed by any CalDAV server: Fastmail, Nextcloud, iCloud (with an app-specific password), Radicale, Baïkal, and others. Set `caldav_calendar_url` and/or `caldav_tasks_url` to collection URLs (see [configuration.md](configuration.md#caldav-caldav-toolset)). On macOS, a configured CalDAV account replaces the EventKit tools because `caldav` is listed after `apple`.

---

## Other platforms

On other Unix systems, the core, `web` and `dev` toolsets work. The `system` toolset loads with an "unsupported" backend: file search works through the home-directory walk, and the other system actions report that they aren't supported. To add support, implement `SystemBackend` (see [extending.md](extending.md)).
