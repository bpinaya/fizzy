use crate::db::Database;
use crate::model::SmartModel;
use anyhow::Result;
use candle_core::Tensor;
use rayon::prelude::*;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::UNIX_EPOCH;
use walkdir::WalkDir;

/// Recursively indexes a directory of images.
/// 
/// Scans for supported image formats, checks for modifications, and processes images in parallel
/// batches using available GPUs or CPU.
pub async fn index_directory(
    path: PathBuf,
    model_id: String,
    use_gpu: bool,
    gpu_ids: Vec<usize>,
    batch_size: usize,
) -> Result<()> {
    let db = Database::new().await?;
    let db = Arc::new(db);

    let models: Vec<Arc<SmartModel>> = if use_gpu && !gpu_ids.is_empty() {
        let mut m = Vec::new();
        for &id in &gpu_ids {
            m.push(Arc::new(SmartModel::new(model_id.clone(), true, Some(id))?));
        }
        m
    } else {
        vec![Arc::new(SmartModel::new(model_id, use_gpu, None)?)]
    };

    println!("Scanning directory: {:?}", path);
    let files: Vec<PathBuf> = WalkDir::new(&path)
        .into_iter()
        .filter_map(|e| e.ok())
        .collect::<Vec<_>>()
        .into_par_iter()
        .filter(|e| e.file_type().is_file())
        .filter_map(|entry| {
            let p = entry.path();
            if let Some(ext) = p.extension().and_then(|s| s.to_str()) {
                match ext.to_lowercase().as_str() {
                    "jpg" | "jpeg" | "png" | "bmp" | "webp" => Some(p.to_path_buf()),
                    _ => None,
                }
            } else {
                None
            }
        })
        .collect();

    println!(
        "Found {} candidate files. Checking modifications...",
        files.len()
    );

    // Bulk fetch existing files from DB
    let known_files = db.get_all_files().await?;

    let todo: Vec<(PathBuf, String, i64)> = files
        .into_par_iter()
        .filter_map(|p| {
            if let Ok(metadata) = std::fs::metadata(&p) {
                if let Ok(modified) = metadata.modified() {
                    let mtime = modified
                        .duration_since(UNIX_EPOCH)
                        .unwrap_or_default()
                        .as_secs() as i64;
                    if let Ok(canonical_path) = p.canonicalize() {
                        let path_str = canonical_path.to_string_lossy().to_string();

                        // Check if file needs re-indexing using local map
                        match known_files.get(&path_str) {
                            Some(&db_mtime) => {
                                if mtime > db_mtime {
                                    return Some((p, path_str, mtime));
                                }
                            }
                            None => {
                                return Some((p, path_str, mtime)); // New file
                            }
                        }
                    }
                }
            }
            None
        })
        .collect();

    println!("Indexing {} files...", todo.len());

    if todo.is_empty() {
        println!("Nothing to do.");
        return Ok(());
    }

    use indicatif::{ProgressBar, ProgressStyle};
    let pb = ProgressBar::new(todo.len() as u64);
    pb.set_style(
        ProgressStyle::default_bar()
            .template(
                "{spinner:.green} [{elapsed_precise}] [{bar:40.cyan/blue}] {pos}/{len} ({eta})",
            )
            .unwrap()
            .progress_chars("#>-"),
    );

    let num_models = models.len();
    let total_batch_size = batch_size * num_models;

    for chunk in todo.chunks(total_batch_size) {
        // Prepare batch
        let chunk_data: Vec<_> = chunk.to_vec();
        let models_ref = models.clone();

        let processed: Vec<_> = tokio::task::spawn_blocking(move || {
            // Split chunk_data into sub-batches for each model/GPU
            let mut sub_batches = vec![Vec::new(); num_models];
            for (idx, item) in chunk_data.into_iter().enumerate() {
                sub_batches[idx % num_models].push(item);
            }

            sub_batches
                .into_par_iter()
                .enumerate()
                .flat_map(|(m_idx, items)| {
                    if items.is_empty() {
                        return Vec::new();
                    }
                    process_sub_batch(&models_ref[m_idx], items)
                })
                .collect::<Vec<_>>()
        })
        .await?;

        let mut ids = Vec::new();
        let mut vectors = Vec::new();
        let mut mtimes = Vec::new();

        for item in processed {
            if let Some((vec, id, mtime)) = item {
                ids.push(id);
                vectors.push(vec);
                mtimes.push(mtime);
            }
        }

        if !ids.is_empty() {
            if let Err(e) = db.upsert_batch(ids, vectors, mtimes).await {
                eprintln!("Error upserting batch: {}", e);
            }
        }
        pb.inc(chunk.len() as u64);
    }
    pb.finish_with_message("Done");

    Ok(())
}

/// Processes a single sub-batch of images on a specific model instance.
fn process_sub_batch(
    model: &SmartModel,
    items: Vec<(PathBuf, String, i64)>,
) -> Vec<Option<(Vec<f32>, String, i64)>> {
    // 1. Preprocess images in parallel on CPU
    let pre: Vec<_> = items
        .into_par_iter()
        .map(|(path, id, mtime)| match model.preprocess_image(&path) {
            Ok(t) => Ok((t, id, mtime)),
            Err(e) => Err((id, e)),
        })
        .collect();

    let mut tensors = Vec::new();
    let mut meta = Vec::new();

    for res in pre {
        match res {
            Ok((t, id, mtime)) => {
                tensors.push(t);
                meta.push((id, mtime));
            }
            Err((id, e)) => {
                eprintln!("Error preprocessing {}: {}", id, e);
            }
        }
    }

    if tensors.is_empty() {
        return Vec::new();
    }

    // 2. Stack tensors and run GPU/CPU batch inference
    match Tensor::stack(&tensors, 0) {
        Ok(batch_tensor) => match model.get_image_embeddings_batch(&batch_tensor) {
            Ok(embeddings) => embeddings
                .into_iter()
                .zip(meta)
                .map(|(vec, (id, mtime))| Some((vec, id, mtime)))
                .collect::<Vec<_>>(),
            Err(e) => {
                eprintln!("Batch inference error: {}", e);
                vec![None; meta.len()]
            }
        },
        Err(e) => {
            eprintln!("Tensor stack error: {}", e);
            vec![None; meta.len()]
        }
    }
}
