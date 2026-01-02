use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;

/// Application configuration.
#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct Config {
    pub default_index_dir: Option<PathBuf>,
    pub model: Option<String>,
    pub search_limit: Option<usize>,
    pub show_scores: Option<bool>,
    pub preview_size: Option<String>,
    pub num_threads: Option<usize>,
    pub tags: Option<std::collections::HashMap<String, PathBuf>>,
    pub use_gpu: Option<bool>,
    pub gpu_ids: Option<Vec<usize>>,
    pub batch_size: Option<usize>,
}

impl Config {
    /// Loads configuration from the default location (`~/.config/fzy/config.toml`).
    /// Returns default values if the file is missing or invalid.
    pub fn load() -> Self {
        dirs::config_dir()
            .map(|p| p.join("fzy").join("config.toml"))
            .filter(|p| p.exists())
            .and_then(|p| fs::read_to_string(p).ok())
            .and_then(|content| toml::from_str::<Config>(&content).ok())
            .unwrap_or_default()
    }

    /// Saves the configuration to the default location.
    pub fn save(&self) -> anyhow::Result<()> {
        let config_path = dirs::config_dir()
            .ok_or_else(|| anyhow::anyhow!("Could not determine config directory"))?
            .join("fzy")
            .join("config.toml");

        if let Some(parent) = config_path.parent() {
            fs::create_dir_all(parent)?;
        }

        let toml_string = toml::to_string_pretty(self)?;
        fs::write(config_path, toml_string)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_config() {
        let cfg = Config::default();
        assert_eq!(cfg.model, Some("clip".to_string()));
        assert_eq!(cfg.batch_size, Some(8));
        assert_eq!(cfg.use_gpu, Some(false));
    }

    #[test]
    fn test_parse_toml() {
        let toml_str = r#"
            model = "siglip-b16"
            batch_size = 16
            use_gpu = true
        "#;
        let cfg: Config = toml::from_str(toml_str).unwrap();
        assert_eq!(cfg.model, Some("siglip-b16".to_string()));
        assert_eq!(cfg.batch_size, Some(16));
        assert_eq!(cfg.use_gpu, Some(true));
    }
}

impl Default for Config {
    fn default() -> Self {
        Self {
            default_index_dir: None,
            model: Some("clip".to_string()),
            search_limit: Some(10),
            show_scores: Some(false),
            preview_size: Some("20x20".to_string()),
            num_threads: None,
            tags: None,
            use_gpu: Some(false),
            gpu_ids: Some(vec![0]),
            batch_size: Some(8),
        }
    }
}
