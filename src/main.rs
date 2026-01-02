use anyhow::Result;
use clap::Parser;
use fizzy::{config::Config, index, interactive, search};
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "fzy",
    version,
    about = "Semantic Image Search",
    after_help = "\
EXAMPLES:
  Index images:
    fzy --index ~/Pictures

  Search (CLI):
    fzy --search \"dog playing in snow\"

  Interactive Mode:
    fzy

  Search with limit:
    fzy --search \"cat\" --limit 5

  Search without scores:
    fzy --search \"car\" --plain
"
)]
struct Cli {
    /// Index a directory of images
    #[arg(long)]
    index: Option<PathBuf>,

    /// Search for images
    #[arg(long)]
    search: Option<String>,

    /// Find similar images to input image
    #[arg(long)]
    compare: Option<PathBuf>,

    /// Limit number of results
    #[arg(long)]
    limit: Option<usize>,

    /// Don't show scores in search results
    #[arg(long)]
    plain: bool,

    /// Show configuration and index statistics
    #[arg(long)]
    info: bool,

    /// Add a tag: --tag <IMAGE_PATH> <TAG_NAME>
    #[arg(long, num_args = 2, value_names = ["IMAGE", "TAG"])]
    tag: Option<Vec<String>>,

    /// Delete the database and index
    #[arg(long)]
    cleanup: bool,
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Cli::parse();
    let config = Config::load();

    let model_type = config.model.clone().unwrap_or_else(|| "clip".to_string());

    if let Some(num_threads) = config.num_threads {
        if num_threads > 0 {
            rayon::ThreadPoolBuilder::new()
                .num_threads(num_threads)
                .build_global()
                .expect("Failed to build Rayon global thread pool");
        }
    }

    if args.info {
        cmd_info(&config).await?;
    } else if let Some(tag_args) = args.tag {
        cmd_tag(tag_args, &config).await?;
    } else if let Some(dir) = args.index {
        let (use_gpu, batch_size, gpu_ids) = get_index_params(&config);
        index::index_directory(dir, model_type, use_gpu, gpu_ids, batch_size).await?;
    } else if let Some(query) = args.search {
        let limit = args.limit.or(config.search_limit).unwrap_or(10);
        let show_scores = config.show_scores.unwrap_or(false);
        let verbose = show_scores && !args.plain;
        search::search_cmd(query, limit, verbose, model_type, &config).await?;
    } else if let Some(image_path) = args.compare {
        let limit = args.limit.or(config.search_limit).unwrap_or(10);
        let show_scores = config.show_scores.unwrap_or(false);
        let verbose = show_scores && !args.plain;
        let use_gpu = config.use_gpu.unwrap_or(false);
        let gpu_id = config.gpu_ids.as_ref().and_then(|ids| ids.first()).copied();
        search::compare_cmd(image_path, limit, verbose, model_type, use_gpu, gpu_id).await?;
    } else if args.cleanup {
        cmd_cleanup()?;
    } else {
        // Interactive mode replaces the current process
        let limit = config.search_limit.unwrap_or(15);
        let preview_size = config
            .preview_size
            .clone()
            .unwrap_or_else(|| "20x20".to_string());
        let show_scores = config.show_scores.unwrap_or(false);
        interactive::run(limit, preview_size, show_scores)?;
    }

    Ok(())
}

/// Displays configuration and indexing statistics.
async fn cmd_info(config: &Config) -> Result<()> {
    println!("Configuration:");
    println!(
        "  Model Type:    {}",
        config.model.as_deref().unwrap_or("Default (clip)")
    );
    println!("  Search Limit:  {}", config.search_limit.unwrap_or(10));
    println!("  Show Scores:   {}", config.show_scores.unwrap_or(false));
    println!("  GPU Accel:     {}", config.use_gpu.unwrap_or(false));
    if config.use_gpu.unwrap_or(false) {
        println!(
            "  GPU IDs:       {:?}",
            config.gpu_ids.clone().unwrap_or_else(|| vec![0])
        );
    }
    println!("  Batch Size:    {}", config.batch_size.unwrap_or(8));
    println!(
        "  Preview Size:  {}",
        config.preview_size.as_deref().unwrap_or("20x20")
    );
    println!(
        "  Num Threads:   {}",
        config
            .num_threads
            .map(|n| n.to_string())
            .unwrap_or_else(|| "All".to_string())
    );
    println!("\nIndex Statistics:");

    let db = fizzy::db::Database::new().await?;
    match db.get_folder_stats().await {
        Ok(stats) => {
            if stats.is_empty() {
                println!("  No images indexed.");
            } else {
                use comfy_table::Table;
                let mut table = Table::new();
                table.set_header(vec!["Folder", "Images"]);

                for (folder, count) in stats {
                    table.add_row(vec![folder, count.to_string()]);
                }
                println!("{}", table);
            }
        }
        Err(e) => println!("  Error fetching stats: {}", e),
    }

    if let Some(tags) = &config.tags {
        if !tags.is_empty() {
            println!("\nTags:");
            use comfy_table::Table;
            let mut table = Table::new();
            table.set_header(vec!["Tag", "Image Path"]);

            for (tag, path) in tags {
                table.add_row(vec![tag.clone(), path.to_string_lossy().to_string()]);
            }
            println!("{}", table);
        }
    }
    Ok(())
}

/// Adds a custom tag mapping for an image.
async fn cmd_tag(tag_args: Vec<String>, config: &Config) -> Result<()> {
    if tag_args.len() != 2 {
        return Ok(());
    }
    let image_path = PathBuf::from(&tag_args[0]);
    let tag_name = &tag_args[1];

    if !image_path.exists() {
        eprintln!("Error: Image file not found: {:?}", image_path);
    } else {
        let abs_path = std::fs::canonicalize(&image_path)?;
        let mut new_config = config.clone();

        let mut tags = new_config.tags.unwrap_or_default();
        tags.insert(tag_name.clone(), abs_path.clone());
        new_config.tags = Some(tags);

        if let Err(e) = new_config.save() {
            eprintln!("Error saving config: {}", e);
        } else {
            println!("Added tag '{}' -> {:?}", tag_name, abs_path);
        }
    }
    Ok(())
}

/// Cleans up the application database.
fn cmd_cleanup() -> Result<()> {
    let data_dir = fizzy::get_data_dir();
    let db_path = data_dir.join("fizzy.db");

    if db_path.exists() {
        match std::fs::remove_file(&db_path) {
            Ok(_) => println!("Cleaned up database at {:?}", db_path),
            Err(e) => eprintln!("Error removing database: {}", e),
        }
    } else {
        println!("No database found at {:?}", db_path);
    }
    Ok(())
}

/// Resolves indexing parameters (GPU usage, batch size) based on configuration.
fn get_index_params(config: &Config) -> (bool, usize, Vec<usize>) {
    let use_gpu = config.use_gpu.unwrap_or(false);
    let batch_size = config.batch_size.unwrap_or(8);
    let gpu_ids = if use_gpu {
        if let Some(ids) = &config.gpu_ids {
            if !ids.is_empty() {
                ids.clone()
            } else {
                let count = fizzy::model::SmartModel::get_num_gpus();
                (0..count).collect()
            }
        } else {
            let count = fizzy::model::SmartModel::get_num_gpus();
            (0..count).collect()
        }
    } else {
        Vec::new()
    };
    (use_gpu, batch_size, gpu_ids)
}
