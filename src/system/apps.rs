//! Telling whether an app is running on Linux and Windows, where the name the
//! user says ("visual studio code") rarely matches the process name (`code`,
//! `Code.exe`). These are pure functions over already-gathered data (desktop
//! files, process lists), so they compile and are tested on every platform;
//! the OS backends only collect the data.
//!
//! The rule everywhere: a match means `Ok(true)`. A miss means `Ok(false)`
//! ("definitely not running") only when the process name could be resolved
//! confidently; otherwise it is an error, which the app tool reports as
//! "unconfirmed" instead of as a failure.

use std::path::{Path, PathBuf};

use super::SysResult;

// ---------------------------------------------------------------------------
// Linux: desktop entries and /proc.
// ---------------------------------------------------------------------------

/// The keys of a `.desktop` file that say which process an app runs as.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DesktopEntry {
    pub exec: Option<String>,
    pub wm_class: Option<String>,
}

/// Reads `Exec=` and `StartupWMClass=` from the `[Desktop Entry]` group.
pub fn parse_desktop_entry(text: &str) -> DesktopEntry {
    let mut entry = DesktopEntry::default();
    let mut in_main = false;
    for line in text.lines().map(str::trim) {
        if line.starts_with('[') {
            in_main = line == "[Desktop Entry]";
            continue;
        }
        if !in_main || line.starts_with('#') {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let value = value.trim();
        if value.is_empty() {
            continue;
        }
        match key.trim() {
            "Exec" if entry.exec.is_none() => entry.exec = Some(value.to_owned()),
            "StartupWMClass" if entry.wm_class.is_none() => {
                entry.wm_class = Some(value.to_owned());
            }
            _ => {}
        }
    }
    entry
}

/// Splits an `Exec=` value into arguments (desktop entry spec quoting), dropping
/// field codes like `%U`.
pub fn split_exec(exec: &str) -> Vec<String> {
    let mut args = Vec::new();
    let mut current = String::new();
    let mut started = false;
    let mut quoted = false;
    let mut chars = exec.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' => {
                quoted = !quoted;
                started = true;
            }
            '\\' if quoted => {
                if let Some(next) = chars.next() {
                    current.push(next);
                }
            }
            // A field code (%f, %U, %i, ...) expands to nothing we need.
            '%' => {
                if chars.next() == Some('%') {
                    current.push('%');
                }
            }
            c if c.is_whitespace() && !quoted => {
                if started || !current.is_empty() {
                    args.push(std::mem::take(&mut current));
                }
                started = false;
            }
            c => current.push(c),
        }
    }
    if started || !current.is_empty() {
        args.push(current);
    }
    args.retain(|a| !a.is_empty());
    args
}

/// The last path component of `path`.
pub fn basename(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

/// Programs that run something else, so their own name says nothing about
/// which process the app ends up as.
const LAUNCHERS: &[&str] = &[
    "sh",
    "bash",
    "dash",
    "zsh",
    "env",
    "python",
    "python3",
    "perl",
    "ruby",
    "node",
    "java",
    "mono",
    "wine",
    "electron",
    "gtk-launch",
    "xdg-open",
    "gio",
    "dbus-send",
    "gdbus",
    "snap",
    "flatpak",
];

/// The program an `Exec=` line starts, as written, and whether it runs inside
/// a sandbox wrapper (flatpak, snap), where the process name is only a guess.
/// `None` when it can't be told (e.g. `flatpak run` without `--command`).
pub fn exec_program(exec: &str) -> Option<(String, bool)> {
    let args = split_exec(exec);
    let mut rest = args.iter().map(String::as_str).peekable();
    // `env VAR=value ... program`
    if rest.peek().is_some_and(|a| basename(a) == "env") {
        rest.next();
        while rest
            .peek()
            .is_some_and(|a| a.starts_with('-') || a.contains('='))
        {
            rest.next();
        }
    }
    let program = rest.next()?;
    match basename(program) {
        "flatpak" => {
            let command = rest.find_map(|a| a.strip_prefix("--command="))?;
            Some((basename(command).to_owned(), true))
        }
        _ if program.starts_with("/snap/bin/") => Some((basename(program).to_owned(), true)),
        _ => Some((program.to_owned(), false)),
    }
}

/// What is known about the file a program name resolved to on disk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedProgram {
    /// The path found (e.g. via `PATH`).
    pub path: PathBuf,
    /// The path with symlinks followed.
    pub canonical: PathBuf,
    /// Whether the file is a `#!` script (which then runs as its interpreter
    /// or execs something else).
    pub is_script: bool,
}

/// The processes an app is expected to run as.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Expected {
    /// Process names (compared case-insensitively with `comm` and `argv[0]`).
    pub names: Vec<String>,
    /// Executable paths (compared with `/proc/<pid>/exe`).
    pub paths: Vec<PathBuf>,
    /// Whether a miss means the app isn't running. When the name is a guess
    /// (scripts, wrappers, sandboxes), a miss proves nothing.
    pub confident: bool,
}

/// Works out the processes for a program started directly or from a desktop
/// entry. `program` is from [`exec_program`] (or the binary name `open_app`
/// found), `wrapped` says it runs inside a sandbox, and `resolved` is the file
/// it resolved to, if any.
pub fn expected_processes(
    program: &str,
    wrapped: bool,
    wm_class: Option<&str>,
    resolved: Option<&ResolvedProgram>,
) -> Option<Expected> {
    fn add(names: &mut Vec<String>, name: &str) {
        if !name.is_empty() && !names.iter().any(|n| n.eq_ignore_ascii_case(name)) {
            names.push(name.to_owned());
        }
    }
    let name = basename(program);
    if LAUNCHERS.contains(&name) {
        return None;
    }
    let mut expected = Expected::default();
    add(&mut expected.names, name);
    if let Some(found) = resolved {
        let real = found
            .canonical
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        if !LAUNCHERS.contains(&real.as_str()) {
            add(&mut expected.names, &real);
            expected.paths.push(found.canonical.clone());
        }
        expected.confident = !wrapped && !found.is_script && !LAUNCHERS.contains(&real.as_str());
    }
    if let Some(class) = wm_class {
        add(&mut expected.names, class);
    }
    (!expected.names.is_empty() || !expected.paths.is_empty()).then_some(expected)
}

/// One running process, as read from `/proc/<pid>`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LinuxProcess {
    /// `comm`: the executable name, cut to 15 bytes by the kernel.
    pub comm: String,
    /// The first `cmdline` argument.
    pub argv0: String,
    /// `/proc/<pid>/exe` (only readable for the user's own processes).
    pub exe: Option<PathBuf>,
}

/// Longest `comm` the kernel keeps (`TASK_COMM_LEN` minus the NUL).
const COMM_LEN: usize = 15;

fn comm_matches(comm: &str, name: &str) -> bool {
    if comm.eq_ignore_ascii_case(name) {
        return true;
    }
    name.len() > COMM_LEN
        && name.is_char_boundary(COMM_LEN)
        && comm.eq_ignore_ascii_case(&name[..COMM_LEN])
}

fn process_matches(process: &LinuxProcess, expected: &Expected) -> bool {
    let argv0 = basename(&process.argv0);
    expected
        .names
        .iter()
        .any(|name| comm_matches(&process.comm, name) || argv0.eq_ignore_ascii_case(name))
        || process
            .exe
            .as_deref()
            .is_some_and(|exe| expected.paths.iter().any(|p| p == exe))
}

/// Whether any of `processes` is the expected app (see the module rule).
pub fn linux_app_running(
    app: &str,
    expected: &Expected,
    processes: &[LinuxProcess],
) -> SysResult<bool> {
    if processes.iter().any(|p| process_matches(p, expected)) {
        Ok(true)
    } else if expected.confident {
        Ok(false)
    } else {
        Err(format!(
            "can't tell whether {app} is running (it doesn't run under a predictable process name)"
        ))
    }
}

/// Where desktop files live, most specific first: `$XDG_DATA_HOME` (default
/// `~/.local/share`), then `$XDG_DATA_DIRS` (default `/usr/local/share:/usr/share`),
/// then the flatpak and snap export directories in case they're missing from it.
pub fn desktop_dirs(
    home: Option<&Path>,
    data_home: Option<&str>,
    data_dirs: Option<&str>,
) -> Vec<PathBuf> {
    let mut roots: Vec<PathBuf> = Vec::new();
    match data_home.filter(|d| !d.is_empty()) {
        Some(dir) => roots.push(PathBuf::from(dir)),
        None => roots.extend(home.map(|h| h.join(".local/share"))),
    }
    let system = data_dirs
        .filter(|d| !d.is_empty())
        .unwrap_or("/usr/local/share:/usr/share");
    roots.extend(
        system
            .split(':')
            .filter(|d| !d.is_empty())
            .map(PathBuf::from),
    );
    roots.extend(home.map(|h| h.join(".local/share/flatpak/exports/share")));
    roots.push(PathBuf::from("/var/lib/flatpak/exports/share"));
    let mut dirs: Vec<PathBuf> = Vec::new();
    for dir in roots.into_iter().map(|r| r.join("applications")) {
        if !dirs.contains(&dir) {
            dirs.push(dir);
        }
    }
    let snap = PathBuf::from("/var/lib/snapd/desktop/applications");
    if !dirs.contains(&snap) {
        dirs.push(snap);
    }
    dirs
}

// ---------------------------------------------------------------------------
// Windows: Get-Process output.
// ---------------------------------------------------------------------------

/// One process from `Get-Process`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WindowsProcess {
    /// `ProcessName` (no `.exe`).
    pub name: String,
    /// `MainWindowTitle` (empty without a window).
    pub title: String,
    /// The file description (e.g. "Visual Studio Code"); empty when unreadable.
    pub description: String,
}

/// What the Windows backend's script reports: the program `Start-Process`
/// would run for the app name (if it resolved to an executable) and every
/// running process.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WindowsSnapshot {
    /// Executable path for the app name, from `PATH` or the App Paths registry.
    pub exe: Option<String>,
    /// That executable's file description.
    pub exe_description: Option<String>,
    pub processes: Vec<WindowsProcess>,
}

/// Parses tab-separated lines: `X<TAB>path<TAB>description` for the resolved
/// executable and `P<TAB>name<TAB>title<TAB>description` per process.
pub fn parse_windows_snapshot(text: &str) -> WindowsSnapshot {
    let mut snapshot = WindowsSnapshot::default();
    let field = |s: Option<&str>| s.map(str::trim).unwrap_or_default().to_owned();
    let some = |s: String| (!s.is_empty()).then_some(s);
    for line in text.lines() {
        let mut parts = line.trim_end_matches('\r').split('\t');
        match parts.next() {
            Some("X") => {
                snapshot.exe = some(field(parts.next()));
                snapshot.exe_description = some(field(parts.next()));
            }
            Some("P") => {
                let name = field(parts.next());
                if name.is_empty() {
                    continue;
                }
                snapshot.processes.push(WindowsProcess {
                    name,
                    title: field(parts.next()),
                    description: field(parts.next()),
                });
            }
            _ => {}
        }
    }
    snapshot
}

/// Lowercase letters and digits only, so "Visual Studio Code" ~ "visualstudiocode".
fn squash(text: &str) -> String {
    text.chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// The file name of a Windows path without its extension (`C:\x\Code.exe` → `Code`).
fn windows_stem(path: &str) -> &str {
    let file = path.rsplit(['\\', '/']).next().unwrap_or(path);
    match file.rsplit_once('.') {
        Some((stem, _)) if !stem.is_empty() => stem,
        _ => file,
    }
}

fn windows_matches(process: &WindowsProcess, keys: &[String]) -> bool {
    let name = squash(&process.name);
    let description = squash(&process.description);
    // Window titles read "document - App Name"; only the app part counts, so a
    // browser tab that mentions an app isn't mistaken for it.
    let title = squash(process.title.rsplit(" - ").next().unwrap_or_default());
    keys.iter().any(|key| {
        name == *key
            || description == *key
            || (key.len() >= 4
                && (name.contains(key.as_str())
                    || description.contains(key.as_str())
                    || title.contains(key.as_str())))
    })
}

/// Whether the app is running according to `snapshot` (see the module rule).
/// A miss is only trusted when the app name resolved to an `.exe`, since that
/// is what `Start-Process` runs; scripts (`code.cmd`), shortcuts, store apps,
/// and protocols can run as anything.
pub fn windows_app_running(app: &str, snapshot: &WindowsSnapshot) -> SysResult<bool> {
    let mut keys: Vec<String> = Vec::new();
    let candidates = [
        Some(app),
        snapshot.exe.as_deref().map(windows_stem),
        snapshot.exe_description.as_deref(),
    ];
    for key in candidates.into_iter().flatten().map(squash) {
        if key.len() >= 2 && !keys.contains(&key) {
            keys.push(key);
        }
    }
    if keys.is_empty() {
        return Err(format!("can't tell whether {app} is running"));
    }
    if snapshot.processes.iter().any(|p| windows_matches(p, &keys)) {
        Ok(true)
    } else if snapshot
        .exe
        .as_deref()
        .is_some_and(|exe| exe.to_ascii_lowercase().ends_with(".exe"))
        && !snapshot.processes.is_empty()
    {
        Ok(false)
    } else {
        Err(format!(
            "can't tell whether {app} is running (it doesn't run under a predictable process name)"
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CODE_DESKTOP: &str = "\
[Desktop Entry]
Name=Visual Studio Code
Comment=Code Editing. Redefined.
Exec=/usr/share/code/code --unity-launch %F
Icon=vscode
Type=Application
StartupWMClass=Code

[Desktop Action new-empty-window]
Name=New Empty Window
Exec=/usr/share/code/code --new-window %F
";

    fn elf(path: &str) -> ResolvedProgram {
        ResolvedProgram {
            path: PathBuf::from(path),
            canonical: PathBuf::from(path),
            is_script: false,
        }
    }

    fn proc(comm: &str, argv0: &str) -> LinuxProcess {
        LinuxProcess {
            comm: comm.into(),
            argv0: argv0.into(),
            exe: None,
        }
    }

    #[test]
    fn desktop_entries_give_exec_and_window_class() {
        let entry = parse_desktop_entry(CODE_DESKTOP);
        assert_eq!(
            entry.exec.as_deref(),
            Some("/usr/share/code/code --unity-launch %F")
        );
        assert_eq!(entry.wm_class.as_deref(), Some("Code"));
        // Keys outside the main group are ignored.
        let entry = parse_desktop_entry("[Desktop Action x]\nExec=other\n");
        assert_eq!(entry, DesktopEntry::default());
    }

    #[test]
    fn exec_lines_are_split_and_unwrapped() {
        assert_eq!(
            split_exec(r#""/opt/My App/app" --flag "a \"b\"" %U 100%%"#),
            vec!["/opt/My App/app", "--flag", "a \"b\"", "100%"]
        );
        assert_eq!(
            exec_program("/usr/share/code/code --unity-launch %F"),
            Some(("/usr/share/code/code".into(), false))
        );
        assert_eq!(
            exec_program("env BAMF_DESKTOP_FILE_HINT=/x.desktop /snap/bin/firefox %u"),
            Some(("firefox".into(), true))
        );
        assert_eq!(
            exec_program(
                "/usr/bin/flatpak run --branch=stable --arch=x86_64 --command=spotify --file-forwarding com.spotify.Client @@u %U @@"
            ),
            Some(("spotify".into(), true))
        );
        assert_eq!(exec_program("flatpak run org.gnome.Maps"), None);
        assert_eq!(exec_program(""), None);
    }

    #[test]
    fn a_real_binary_is_trusted_both_ways() {
        let expected = expected_processes(
            "/usr/share/code/code",
            false,
            Some("Code"),
            Some(&elf("/usr/share/code/code")),
        )
        .unwrap();
        assert!(expected.confident);
        let running = [
            proc("bash", "/bin/bash"),
            proc("code", "/usr/share/code/code"),
        ];
        assert_eq!(linux_app_running("vs code", &expected, &running), Ok(true));
        assert_eq!(
            linux_app_running("vs code", &expected, &[proc("bash", "bash")]),
            Ok(false)
        );
        // Matched by the executable path even under another name.
        let renamed = LinuxProcess {
            comm: "electron-main".into(),
            argv0: "x".into(),
            exe: Some(PathBuf::from("/usr/share/code/code")),
        };
        assert_eq!(
            linux_app_running("vs code", &expected, &[renamed]),
            Ok(true)
        );
    }

    #[test]
    fn long_names_match_the_cut_comm() {
        let expected = expected_processes(
            "gnome-system-monitor",
            false,
            None,
            Some(&elf("/usr/bin/gnome-system-monitor")),
        )
        .unwrap();
        let running = [proc("gnome-system-mo", "")];
        assert_eq!(
            linux_app_running("system monitor", &expected, &running),
            Ok(true)
        );
    }

    #[test]
    fn scripts_and_wrappers_only_confirm_positives() {
        // google-chrome is a shell script that execs .../chrome.
        let script = ResolvedProgram {
            path: PathBuf::from("/usr/bin/google-chrome-stable"),
            canonical: PathBuf::from("/opt/google/chrome/google-chrome"),
            is_script: true,
        };
        let expected = expected_processes(
            "/usr/bin/google-chrome-stable",
            false,
            Some("Google-chrome"),
            Some(&script),
        )
        .unwrap();
        assert!(!expected.confident);
        let running = [proc("chrome", "/opt/google/chrome/chrome")];
        assert!(linux_app_running("chrome", &expected, &running).is_err());
        assert_eq!(
            linux_app_running("chrome", &expected, &[proc("google-chrome", "")]),
            Ok(true)
        );

        // Sandboxed apps and interpreters are guesses too.
        let snap = expected_processes("firefox", true, None, None).unwrap();
        assert!(!snap.confident);
        assert!(linux_app_running("firefox", &snap, &[]).is_err());
        let python = expected_processes("python3", false, None, Some(&elf("/usr/bin/python3")));
        assert_eq!(python, None);
        // Nothing found on disk: no confidence either.
        let unknown = expected_processes("frobnicate", false, None, None).unwrap();
        assert!(!unknown.confident);
    }

    #[test]
    fn desktop_dirs_follow_xdg_with_flatpak_and_snap() {
        let home = Path::new("/home/u");
        let dirs = desktop_dirs(Some(home), None, None);
        assert_eq!(dirs[0], PathBuf::from("/home/u/.local/share/applications"));
        for wanted in [
            "/usr/share/applications",
            "/var/lib/flatpak/exports/share/applications",
            "/home/u/.local/share/flatpak/exports/share/applications",
            "/var/lib/snapd/desktop/applications",
        ] {
            assert!(dirs.contains(&PathBuf::from(wanted)), "{wanted}");
        }
        let dirs = desktop_dirs(
            Some(home),
            Some("/data"),
            Some("/a:/var/lib/flatpak/exports/share"),
        );
        assert_eq!(dirs[0], PathBuf::from("/data/applications"));
        assert_eq!(dirs[1], PathBuf::from("/a/applications"));
        let flatpak = dirs
            .iter()
            .filter(|d| d.starts_with("/var/lib/flatpak"))
            .count();
        assert_eq!(flatpak, 1, "no duplicates: {dirs:#?}");
    }

    const SNAPSHOT: &str = "X\tC:\\Users\\u\\AppData\\Local\\Programs\\Microsoft VS Code\\Code.exe\tVisual Studio Code\r
P\tsvchost\t\t\r
P\tmsedge\tChrome download page - Microsoft Edge\tMicrosoft Edge\r
P\tCode\tmain.rs - fern - Visual Studio Code\tVisual Studio Code\r
";

    #[test]
    fn windows_snapshots_parse() {
        let snapshot = parse_windows_snapshot(SNAPSHOT);
        assert_eq!(
            snapshot.exe_description.as_deref(),
            Some("Visual Studio Code")
        );
        assert_eq!(snapshot.processes.len(), 3);
        assert_eq!(snapshot.processes[2].name, "Code");
        assert_eq!(snapshot.processes[0].title, "");
    }

    #[test]
    fn windows_matches_spoken_names_titles_and_descriptions() {
        let snapshot = parse_windows_snapshot(SNAPSHOT);
        assert_eq!(
            windows_app_running("visual studio code", &snapshot),
            Ok(true)
        );
        assert_eq!(windows_app_running("code", &snapshot), Ok(true));
        assert_eq!(windows_app_running("edge", &snapshot), Ok(true));

        // A tab that mentions Chrome isn't Chrome.
        let mut chrome = parse_windows_snapshot(SNAPSHOT);
        chrome.exe = Some(r"C:\Program Files\Google\Chrome\Application\chrome.exe".into());
        chrome.exe_description = Some("Google Chrome".into());
        assert_eq!(windows_app_running("chrome", &chrome), Ok(false));
        chrome.processes.push(WindowsProcess {
            name: "chrome".into(),
            ..WindowsProcess::default()
        });
        assert_eq!(windows_app_running("chrome", &chrome), Ok(true));

        // calc.exe hands off to the store app CalculatorApp.exe.
        let calc = WindowsSnapshot {
            exe: Some(r"C:\Windows\system32\calc.exe".into()),
            exe_description: Some("Windows Calculator".into()),
            processes: vec![WindowsProcess {
                name: "CalculatorApp".into(),
                title: "Calculator".into(),
                description: String::new(),
            }],
        };
        assert_eq!(windows_app_running("calculator", &calc), Ok(true));
        assert_eq!(windows_app_running("calc", &calc), Ok(true));
    }

    #[test]
    fn windows_misses_are_unsure_without_an_executable() {
        // A store app or shortcut: no executable to go by.
        let snapshot = WindowsSnapshot {
            exe: None,
            exe_description: None,
            processes: vec![WindowsProcess {
                name: "explorer".into(),
                ..WindowsProcess::default()
            }],
        };
        assert!(windows_app_running("photos", &snapshot).is_err());
        // An empty process list means the query failed, not that nothing runs.
        let empty = WindowsSnapshot {
            exe: Some(r"C:\x\notepad.exe".into()),
            ..WindowsSnapshot::default()
        };
        assert!(windows_app_running("notepad", &empty).is_err());
        // A .cmd wrapper (VS Code's `code` on PATH) only confirms positives.
        let wrapper = WindowsSnapshot {
            exe: Some(r"C:\x\bin\code.cmd".into()),
            exe_description: None,
            processes: vec![WindowsProcess {
                name: "explorer".into(),
                ..WindowsProcess::default()
            }],
        };
        assert!(windows_app_running("code", &wrapper).is_err());
    }
}
