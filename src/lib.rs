pub mod config;
pub mod db;
pub mod index;
pub mod interactive;
pub mod model;
pub mod search;
pub mod vector;

use dirs;
use std::path::PathBuf;

/// Returns the application data directory.
/// 
/// On Linux, this is typically `~/.local/share/fizzy`.
/// Falls back to `.fizzy` in the current directory if the data directory cannot be determined.
pub fn get_data_dir() -> PathBuf {
    if let Some(base) = dirs::data_dir() {
        base.join("fizzy")
    } else {
        PathBuf::from(".fizzy")
    }
}

