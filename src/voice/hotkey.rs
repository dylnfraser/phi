use std::sync::Arc;

use tokio::sync::{Mutex, mpsc};

use crate::{BoxFuture, error::FernError, voice::HotkeyTrigger};

/// Virtual keycodes (macOS HIToolbox `kVK_*` constants).
pub mod keycode {
    pub const SPACE: i64 = 0x31;
    pub const F: i64 = 0x03;
}

/// Modifier bitmask matching macOS `CGEventFlags`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ModifierFlags(pub u64);

impl ModifierFlags {
    pub const SHIFT: u64 = 1 << 17;
    pub const CONTROL: u64 = 1 << 18;
    pub const OPTION: u64 = 1 << 19;
    pub const COMMAND: u64 = 1 << 20;
    pub const MASK: u64 = Self::SHIFT | Self::CONTROL | Self::OPTION | Self::COMMAND;
}

/// Discrete key transition emitted by [`MacOsHotkeyTrigger`] (enables both
/// tap-to-activate and hold-to-talk / push-to-talk).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum HotkeyEvent {
    Pressed,
    Released,
}

/// Global keyboard shortcut definition (keycode + required modifier flags).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct HotkeyCombo {
    pub keycode: i64,
    pub modifiers: u64,
}

impl HotkeyCombo {
    /// `Option + Space`
    pub const fn option_space() -> Self {
        Self {
            keycode: keycode::SPACE,
            modifiers: ModifierFlags::OPTION,
        }
    }

    /// `Cmd + Shift + F`
    pub const fn cmd_shift_f() -> Self {
        Self {
            keycode: keycode::F,
            modifiers: ModifierFlags::COMMAND | ModifierFlags::SHIFT,
        }
    }

    /// Parses a human-readable shortcut name (`"option+space"`, `"cmd+shift+f"`).
    pub fn parse(spec: &str) -> Option<Self> {
        match spec.trim().to_ascii_lowercase().replace(' ', "").as_str() {
            "option+space" | "alt+space" => Some(Self::option_space()),
            "cmd+shift+f" | "command+shift+f" => Some(Self::cmd_shift_f()),
            _ => None,
        }
    }

    /// Returns `true` when an incoming keydown event matches this combo exactly.
    pub const fn matches(&self, keycode: i64, raw_flags: u64) -> bool {
        keycode == self.keycode && (raw_flags & ModifierFlags::MASK) == self.modifiers
    }
}

/// macOS global hotkey listener backed by `CGEventTap` (supports both tap activation
/// and push-to-talk via [`HotkeyEvent::Pressed`] / [`HotkeyEvent::Released`]).
///
/// Requires Accessibility permission in macOS System Settings -> Privacy & Security -> Accessibility.
pub struct MacOsHotkeyTrigger {
    combo: HotkeyCombo,
    rx: Arc<Mutex<mpsc::UnboundedReceiver<HotkeyEvent>>>,
}

impl MacOsHotkeyTrigger {
    /// Starts a background `CFRunLoop` thread monitoring global `KeyDown` and `KeyUp`
    /// events for `combo`.
    pub fn start(combo: HotkeyCombo) -> Result<Self, FernError> {
        #[cfg(target_os = "macos")]
        {
            macos_tap::spawn_event_tap(combo).map(|rx| Self {
                combo,
                rx: Arc::new(Mutex::new(rx)),
            })
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = combo;
            Err(FernError::Io(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "CGEventTap global hotkeys are only supported on macOS",
            )))
        }
    }

    pub fn combo(&self) -> HotkeyCombo {
        self.combo
    }

    /// Awaits the next [`HotkeyEvent`] (`Pressed` or `Released`) for push-to-talk workflows.
    pub async fn next_event(&self) -> Result<HotkeyEvent, FernError> {
        let mut guard = self.rx.lock().await;
        guard.recv().await.ok_or_else(|| {
            FernError::Io(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "global hotkey listener thread terminated",
            ))
        })
    }
}

impl HotkeyTrigger for MacOsHotkeyTrigger {
    fn wait_for_activation(&self) -> BoxFuture<'_, Result<(), FernError>> {
        Box::pin(async move {
            loop {
                if self.next_event().await? == HotkeyEvent::Pressed {
                    return Ok(());
                }
            }
        })
    }
}

/// Default shortcut on Linux and Windows (`Alt+Space` is taken by window menus there).
pub const DEFAULT_PORTABLE_HOTKEY: &str = "ctrl+alt+space";

/// Global hotkey listener for Linux (X11) and Windows, backed by `global-hotkey`.
/// Supports any shortcut string like `"ctrl+alt+space"` or `"super+shift+f"`.
pub struct GlobalHotkeyTrigger {
    spec: String,
    rx: Arc<Mutex<mpsc::UnboundedReceiver<HotkeyEvent>>>,
}

impl GlobalHotkeyTrigger {
    /// Registers `spec` system-wide on a dedicated listener thread.
    pub fn start(spec: &str) -> Result<Self, FernError> {
        #[cfg(all(feature = "hotkey", any(target_os = "linux", target_os = "windows")))]
        {
            portable::spawn(spec).map(|rx| Self {
                spec: spec.to_owned(),
                rx: Arc::new(Mutex::new(rx)),
            })
        }
        #[cfg(not(all(feature = "hotkey", any(target_os = "linux", target_os = "windows"))))]
        {
            let _ = spec;
            Err(FernError::Io(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "global hotkeys need Linux (X11) or Windows with the `hotkey` feature",
            )))
        }
    }

    pub fn spec(&self) -> &str {
        &self.spec
    }

    /// Awaits the next [`HotkeyEvent`] (`Pressed` or `Released`).
    pub async fn next_event(&self) -> Result<HotkeyEvent, FernError> {
        let mut guard = self.rx.lock().await;
        guard.recv().await.ok_or_else(|| {
            FernError::Io(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "global hotkey listener thread terminated",
            ))
        })
    }
}

impl HotkeyTrigger for GlobalHotkeyTrigger {
    fn wait_for_activation(&self) -> BoxFuture<'_, Result<(), FernError>> {
        Box::pin(async move {
            loop {
                if self.next_event().await? == HotkeyEvent::Pressed {
                    return Ok(());
                }
            }
        })
    }
}

/// Fallback trigger that activates when Enter is pressed in the terminal. Works
/// everywhere, including Wayland sessions and SSH.
pub struct EnterKeyTrigger {
    lines: Mutex<tokio::io::Lines<tokio::io::BufReader<tokio::io::Stdin>>>,
}

impl EnterKeyTrigger {
    pub fn new() -> Self {
        use tokio::io::AsyncBufReadExt;
        Self {
            lines: Mutex::new(tokio::io::BufReader::new(tokio::io::stdin()).lines()),
        }
    }
}

impl Default for EnterKeyTrigger {
    fn default() -> Self {
        Self::new()
    }
}

impl HotkeyTrigger for EnterKeyTrigger {
    fn wait_for_activation(&self) -> BoxFuture<'_, Result<(), FernError>> {
        Box::pin(async move {
            let mut lines = self.lines.lock().await;
            match lines.next_line().await? {
                Some(_) => Ok(()),
                None => Err(FernError::Io(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "stdin closed",
                ))),
            }
        })
    }
}

/// Starts the best activation trigger for this platform and returns it with a
/// human-readable description.
///
/// - `spec = "enter"` always uses [`EnterKeyTrigger`].
/// - macOS: [`MacOsHotkeyTrigger`] (`option+space` default, or `cmd+shift+f`).
/// - Linux (X11) / Windows: [`GlobalHotkeyTrigger`] (default [`DEFAULT_PORTABLE_HOTKEY`]).
/// - If no global hotkey can be registered, falls back to [`EnterKeyTrigger`].
pub fn start_trigger(spec: Option<&str>) -> (Box<dyn HotkeyTrigger>, String) {
    let spec = spec.map(str::trim).filter(|s| !s.is_empty());
    if matches!(
        spec.map(str::to_ascii_lowercase).as_deref(),
        Some("enter" | "stdin")
    ) {
        return (Box::new(EnterKeyTrigger::new()), "press Enter".to_owned());
    }

    let attempt: Result<(Box<dyn HotkeyTrigger>, String), FernError> = if cfg!(target_os = "macos")
    {
        let combo = spec
            .map(|s| {
                HotkeyCombo::parse(s).ok_or_else(|| {
                    FernError::Io(std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        format!("unsupported macOS hotkey '{s}' (use option+space or cmd+shift+f)"),
                    ))
                })
            })
            .transpose()
            .map(|c| c.unwrap_or_else(HotkeyCombo::option_space));
        combo.and_then(|combo| {
            let label = spec.unwrap_or("option+space").to_owned();
            MacOsHotkeyTrigger::start(combo).map(|t| {
                (
                    Box::new(t) as Box<dyn HotkeyTrigger>,
                    format!("press {label}"),
                )
            })
        })
    } else {
        let label = spec.unwrap_or(DEFAULT_PORTABLE_HOTKEY);
        GlobalHotkeyTrigger::start(label).map(|t| {
            (
                Box::new(t) as Box<dyn HotkeyTrigger>,
                format!("press {label}"),
            )
        })
    };

    attempt.unwrap_or_else(|err| {
        (
            Box::new(EnterKeyTrigger::new()),
            format!("global hotkey unavailable ({err}); press Enter"),
        )
    })
}

#[cfg(all(feature = "hotkey", any(target_os = "linux", target_os = "windows")))]
mod portable {
    use std::{sync::mpsc as std_mpsc, thread};

    use global_hotkey::{GlobalHotKeyEvent, GlobalHotKeyManager, HotKeyState, hotkey::HotKey};
    use tokio::sync::mpsc;

    use super::HotkeyEvent;
    use crate::error::FernError;

    fn err(msg: String) -> FernError {
        FernError::Io(std::io::Error::other(msg))
    }

    pub fn spawn(spec: &str) -> Result<mpsc::UnboundedReceiver<HotkeyEvent>, FernError> {
        let hotkey: HotKey = spec
            .parse()
            .map_err(|e| err(format!("invalid hotkey '{spec}': {e}")))?;
        let id = hotkey.id();
        let (tx, rx) = mpsc::unbounded_channel();
        let (ready_tx, ready_rx) = std_mpsc::channel::<Result<(), String>>();

        GlobalHotKeyEvent::set_event_handler(Some(move |event: GlobalHotKeyEvent| {
            if event.id == id {
                let _ = tx.send(match event.state {
                    HotKeyState::Pressed => HotkeyEvent::Pressed,
                    HotKeyState::Released => HotkeyEvent::Released,
                });
            }
        }));

        // The manager must live on a thread that keeps running (and, on Windows,
        // pumps Win32 messages so hotkey events are delivered).
        thread::Builder::new()
            .name("fern-hotkey".to_owned())
            .spawn(move || {
                let manager = match GlobalHotKeyManager::new() {
                    Ok(m) => m,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e.to_string()));
                        return;
                    }
                };
                if let Err(e) = manager.register(hotkey) {
                    let _ = ready_tx.send(Err(e.to_string()));
                    return;
                }
                let _ = ready_tx.send(Ok(()));
                run_loop();
                drop(manager);
            })
            .map_err(|e| err(format!("failed to start hotkey thread: {e}")))?;

        ready_rx
            .recv()
            .map_err(|_| err("hotkey thread exited".to_owned()))?
            .map_err(|e| err(format!("couldn't register hotkey '{spec}': {e}")))?;
        Ok(rx)
    }

    #[cfg(target_os = "windows")]
    fn run_loop() {
        use windows_sys::Win32::UI::WindowsAndMessaging::{
            DispatchMessageW, GetMessageW, MSG, TranslateMessage,
        };
        // SAFETY: standard Win32 message loop on the thread that owns the hotkey window.
        unsafe {
            let mut msg: MSG = std::mem::zeroed();
            while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
    }

    #[cfg(target_os = "linux")]
    fn run_loop() {
        // global-hotkey runs its own X11 event thread; just keep the manager alive.
        loop {
            thread::park();
        }
    }
}

#[cfg(target_os = "macos")]
mod macos_tap {
    use std::{
        ffi::c_void,
        sync::{
            atomic::{AtomicBool, Ordering},
            mpsc as std_mpsc,
        },
        thread,
    };

    use tokio::sync::mpsc;

    use super::{HotkeyCombo, HotkeyEvent};
    use crate::error::FernError;

    type CFMachPortRef = *mut c_void;
    type CFRunLoopSourceRef = *mut c_void;
    type CFRunLoopRef = *mut c_void;
    type CFStringRef = *const c_void;
    type CGEventTapProxy = *mut c_void;
    type CGEventRef = *mut c_void;
    type CGEventType = u32;
    type CGEventMask = u64;

    const K_CG_SESSION_EVENT_TAP: u32 = 1;
    const K_CG_HEAD_INSERT_EVENT_TAP: u32 = 0;
    const K_CG_EVENT_TAP_OPTION_LISTEN_ONLY: u32 = 1;
    const K_CG_EVENT_KEY_DOWN: CGEventType = 10;
    const K_CG_EVENT_KEY_UP: CGEventType = 11;
    const K_CG_KEYBOARD_EVENT_KEYCODE: u32 = 9;

    type CGEventTapCallBack = extern "C" fn(
        proxy: CGEventTapProxy,
        event_type: CGEventType,
        event: CGEventRef,
        user_info: *mut c_void,
    ) -> CGEventRef;

    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        fn CGEventTapCreate(
            tap: u32,
            place: u32,
            options: u32,
            events_of_interest: CGEventMask,
            callback: CGEventTapCallBack,
            user_info: *mut c_void,
        ) -> CFMachPortRef;
        fn CGEventTapEnable(tap: CFMachPortRef, enable: bool);
        fn CGEventGetIntegerValueField(event: CGEventRef, field: u32) -> i64;
        fn CGEventGetFlags(event: CGEventRef) -> u64;
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        static kCFRunLoopCommonModes: CFStringRef;
        fn CFMachPortCreateRunLoopSource(
            allocator: *const c_void,
            port: CFMachPortRef,
            order: isize,
        ) -> CFRunLoopSourceRef;
        fn CFRunLoopGetCurrent() -> CFRunLoopRef;
        fn CFRunLoopAddSource(rl: CFRunLoopRef, source: CFRunLoopSourceRef, mode: CFStringRef);
        fn CFRunLoopRun();
    }

    struct TapContext {
        combo: HotkeyCombo,
        is_down: AtomicBool,
        tx: mpsc::UnboundedSender<HotkeyEvent>,
    }

    extern "C" fn event_callback(
        _proxy: CGEventTapProxy,
        event_type: CGEventType,
        event: CGEventRef,
        user_info: *mut c_void,
    ) -> CGEventRef {
        if !user_info.is_null() && !event.is_null() {
            // SAFETY: `user_info` points to a leaked `TapContext` alive for the tap's lifetime.
            let ctx = unsafe { &*(user_info as *const TapContext) };
            let keycode =
                unsafe { CGEventGetIntegerValueField(event, K_CG_KEYBOARD_EVENT_KEYCODE) };
            let flags = unsafe { CGEventGetFlags(event) };

            if event_type == K_CG_EVENT_KEY_DOWN && ctx.combo.matches(keycode, flags) {
                if !ctx.is_down.swap(true, Ordering::SeqCst) {
                    let _ = ctx.tx.send(HotkeyEvent::Pressed);
                }
            } else if event_type == K_CG_EVENT_KEY_UP
                && keycode == ctx.combo.keycode
                && ctx.is_down.swap(false, Ordering::SeqCst)
            {
                let _ = ctx.tx.send(HotkeyEvent::Released);
            }
        }
        event
    }

    pub fn spawn_event_tap(
        combo: HotkeyCombo,
    ) -> Result<mpsc::UnboundedReceiver<HotkeyEvent>, FernError> {
        let (tx, rx) = mpsc::unbounded_channel();
        let (init_tx, init_rx) = std_mpsc::sync_channel::<Result<(), String>>(1);

        thread::Builder::new()
            .name("fern-hotkey".to_owned())
            .spawn(move || {
                let ctx = Box::into_raw(Box::new(TapContext {
                    combo,
                    is_down: AtomicBool::new(false),
                    tx,
                }));
                let mask: CGEventMask = (1 << K_CG_EVENT_KEY_DOWN) | (1 << K_CG_EVENT_KEY_UP);

                // SAFETY: CoreGraphics/CoreFoundation C APIs called on a dedicated runloop thread.
                unsafe {
                    let tap = CGEventTapCreate(
                        K_CG_SESSION_EVENT_TAP,
                        K_CG_HEAD_INSERT_EVENT_TAP,
                        K_CG_EVENT_TAP_OPTION_LISTEN_ONLY,
                        mask,
                        event_callback,
                        ctx as *mut c_void,
                    );

                    if tap.is_null() {
                        drop(Box::from_raw(ctx));
                        let _ = init_tx.send(Err(
                            "CGEventTapCreate returned null — grant Accessibility permission to Fern in macOS System Settings".to_owned(),
                        ));
                        return;
                    }

                    let source = CFMachPortCreateRunLoopSource(std::ptr::null(), tap, 0);
                    let run_loop = CFRunLoopGetCurrent();
                    CFRunLoopAddSource(run_loop, source, kCFRunLoopCommonModes);
                    CGEventTapEnable(tap, true);

                    let _ = init_tx.send(Ok(()));
                    CFRunLoopRun();
                }
            })
            .map_err(FernError::Io)?;

        match init_rx.recv() {
            Ok(Ok(())) => Ok(rx),
            Ok(Err(msg)) => Err(FernError::Io(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                msg,
            ))),
            Err(_) => Err(FernError::Io(std::io::Error::other(
                "hotkey thread exited during initialization",
            ))),
        }
    }
}
