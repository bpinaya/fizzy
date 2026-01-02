use anyhow::Result;
use std::os::unix::process::CommandExt;
use std::process::Command;

/// Runs the interactive fuzzy-search mode using `fzf` and `chafa`.
///
/// This function replaces the current process with a shell pipeline that
/// manages previews and selection.
pub fn run(limit: usize, preview_size: String, show_scores: bool) -> Result<()> {
    let fizzy_bin = std::env::current_exe()?;
    let fizzy_bin_str = fizzy_bin.to_string_lossy();

    // Remove --plain to respect show_scores from config
    let reload_cmd = format!("'{}' --search \"{{q}}\" --limit {}", fizzy_bin_str, limit);

    let mut command = Command::new("fzf");
    command.arg("--disabled"); // We rely on our semantic search for ordering
    command.arg("--bind");
    command.arg(format!("change:reload:{} || true", reload_cmd));

    command.arg("--bind");
    command.arg("start:reload:echo 'Type to search...'");

    command.arg("--preview");
    // If scores are shown, the path is in the second field onwards ({2..})
    let preview_field = if show_scores { "{2..}" } else { "{}" };
    command.arg(format!(
        "chafa -s {} {} 2>/dev/null || echo 'No preview'",
        preview_size, preview_field
    ));

    command.arg("--prompt");
    command.arg("fizzy> ");

    // Replace process
    Err(command.exec().into())
}
