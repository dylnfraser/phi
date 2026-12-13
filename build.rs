//! Emits `cfg(fern_macos)` when building for macOS with the `macos` feature,
//! so platform-specific modules need a single, consistent gate.

fn main() {
    println!("cargo::rustc-check-cfg=cfg(fern_macos)");
    let is_macos = std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos");
    if is_macos && std::env::var_os("CARGO_FEATURE_MACOS").is_some() {
        println!("cargo::rustc-cfg=fern_macos");
    }
}
