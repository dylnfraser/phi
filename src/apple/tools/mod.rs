//! Apple-only tools: Shortcuts, Calendar, Reminders, and Notes. Cross-platform
//! OS control (volume, media, apps, files, OCR) lives in [`crate::tools::system`].

pub mod extras;
pub mod productivity;

pub use extras::ShortcutsTool;
pub use productivity::{CalendarTool, NotesTool, RemindersTool, applescript_date_block};
