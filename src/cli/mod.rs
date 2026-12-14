pub mod doctor;
pub mod history;
pub mod repl;
pub mod server;
pub mod theme;
#[cfg(feature = "tui")]
pub mod tui;

pub use doctor::{doctor_report, probe_endpoint, style_report};
pub use repl::{
    COMMANDS, CommandSpec, SlashCommand, SubcommandSpec, apply_command, help_lines,
    parse_slash_command, run_repl,
};
pub use server::{dispatch_http_request, run_http_server};
