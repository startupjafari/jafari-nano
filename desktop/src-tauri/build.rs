include!("src/command_names.rs");

fn main() {
    // Declaring the app's commands makes Tauri require an explicit permission for each;
    // capabilities/default.json grants exactly these to the main window.
    tauri_build::try_build(
        tauri_build::Attributes::new().app_manifest(tauri_build::AppManifest::new().commands(COMMANDS)),
    )
    .expect("failed to run tauri-build");
}
