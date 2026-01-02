use crate::db::Database;
use crate::model::SmartModel;
use anyhow::Result;
use std::path::PathBuf;

async fn execute_search(vector: Vec<f32>, limit: usize, verbose: bool) -> Result<()> {
    let db = Database::new().await?;
    let results = db.search(vector, limit).await?;

    for (path, score) in results {
        if verbose {
            println!("{:.4} {}", score, path);
        } else {
            println!("{}", path);
        }
    }
    Ok(())
}

/// Executes the semantic search command.
///
/// Handles query parsing for tags and text-embedding generation.
pub async fn search_cmd(
    query: String,
    limit: usize,
    verbose: bool,
    model_id: String,
    config: &crate::config::Config,
) -> Result<()> {
    let use_gpu = config.use_gpu.unwrap_or(false);
    let gpu_id = config.gpu_ids.as_ref().and_then(|ids| ids.first()).copied();
    let model = SmartModel::new(model_id, use_gpu, gpu_id)?;

    let final_vector = resolve_query(
        &query,
        config,
        |text| model.get_text_embedding(text),
        |path| model.get_image_embedding(path),
    )?;

    execute_search(final_vector, limit, verbose).await
}

/// Resolves a query string into a final embedding vector by combining text and tag-based image embeddings.
fn resolve_query<FT, FI>(
    query: &str,
    config: &crate::config::Config,
    get_text_emb: FT,
    get_image_emb: FI,
) -> Result<Vec<f32>>
where
    FT: Fn(&str) -> Result<Vec<f32>>,
    FI: Fn(&std::path::Path) -> Result<Vec<f32>>,
{
    use crate::vector;
    let mut embedding_sum: Option<Vec<f32>> = None;

    if let Some(tags) = &config.tags {
        let parts: Vec<&str> = query.split_whitespace().collect();
        let mut text_parts = Vec::new();

        for part in parts {
            if let Some(image_path) = tags.get(part) {
                if let Ok(vec) = get_image_emb(std::path::Path::new(image_path)) {
                    if let Some(ref mut sum) = embedding_sum {
                        vector::add_in_place(sum, &vec);
                    } else {
                        embedding_sum = Some(vec);
                    }
                } else {
                    eprintln!("Warning: Could not load image for tag '{}'", part);
                    text_parts.push(part);
                }
            } else {
                text_parts.push(part);
            }
        }

        if !text_parts.is_empty() {
            let text = text_parts.join(" ");
            let vec = get_text_emb(&text)?;
            if let Some(ref mut sum) = embedding_sum {
                vector::add_in_place(sum, &vec);
            } else {
                embedding_sum = Some(vec);
            }
        }
    }

    if let Some(mut sum) = embedding_sum {
        vector::normalize(&mut sum);
        Ok(sum)
    } else {
        get_text_emb(query)
    }
}

/// Executes the image comparison command.
///
/// Finds images similar to the provided reference image.
pub async fn compare_cmd(
    image_path: PathBuf,
    limit: usize,
    verbose: bool,
    model_id: String,
    use_gpu: bool,
    gpu_id: Option<usize>,
) -> Result<()> {
    let model = SmartModel::new(model_id, use_gpu, gpu_id)?;
    let vector = model.get_image_embedding(&image_path)?;
    execute_search(vector, limit, verbose).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use std::collections::HashMap;

    #[test]
    fn test_resolve_query_pure_text() {
        let config = Config::default();
        let query = "scientific diagram";

        let result = resolve_query(
            query,
            &config,
            |text| {
                Ok(vec![if text == "scientific diagram" {
                    1.0
                } else {
                    0.0
                }])
            },
            |_| Ok(vec![0.5]),
        )
        .unwrap();

        assert_eq!(result, vec![1.0]);
    }

    #[test]
    fn test_resolve_query_with_tags() {
        let mut config = Config::default();
        let mut tags = HashMap::new();
        tags.insert("mytag".to_string(), "path/to/img.jpg".into());
        config.tags = Some(tags);

        let query = "mytag in forest";

        // Mock embeddings:
        // mytag -> [1.0, 0.0]
        // "in forest" -> [0.0, 1.0]
        // Result should be normalized([1.0, 1.0]) -> [0.707, 0.707]
        let result = resolve_query(
            query,
            &config,
            |text| {
                if text == "in forest" {
                    Ok(vec![0.0, 1.0])
                } else {
                    Ok(vec![0.0, 0.0])
                }
            },
            |path| {
                if path.to_str().unwrap() == "path/to/img.jpg" {
                    Ok(vec![1.0, 0.0])
                } else {
                    Ok(vec![0.0, 0.0])
                }
            },
        )
        .unwrap();

        assert!(result[0] > 0.707 && result[0] < 0.708);
        assert!(result[1] > 0.707 && result[1] < 0.708);
    }
}
