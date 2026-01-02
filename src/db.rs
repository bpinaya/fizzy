use crate::get_data_dir;
use anyhow::Result;
use rusqlite::{params, OptionalExtension};
use std::path::PathBuf;

/// SQLite-backed database for storing image embeddings and metadata.
pub struct Database {
    pool: r2d2::Pool<r2d2_sqlite::SqliteConnectionManager>,
}

impl Database {
    /// Creates a new database instance in the default location.
    pub async fn new() -> Result<Self> {
        let dir = get_data_dir();
        std::fs::create_dir_all(&dir)?;
        Self::at_path(dir.join("fizzy.db")).await
    }

    /// Creates a new database instance at the specified path.
    pub async fn at_path(path: PathBuf) -> Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }

        let manager = r2d2_sqlite::SqliteConnectionManager::file(path);
        let pool = r2d2::Pool::builder()
            .max_size(10) // Small pool for CLI usage
            .build(manager)?;

        // Ensure table exists and set optimized PRAGMAs
        let pool_clone = pool.clone();
        tokio::task::spawn_blocking(move || {
            let conn = pool_clone.get()?;
            conn.execute_batch(
                "PRAGMA journal_mode=WAL;
                 PRAGMA synchronous=NORMAL;
                 CREATE TABLE IF NOT EXISTS images (
                    id TEXT PRIMARY KEY,
                    vector BLOB,
                    last_modified INTEGER
                )",
            )?;
            Ok::<(), anyhow::Error>(())
        })
        .await??;

        Ok(Self { pool })
    }

    /// Returns the last modified timestamp for a file, if indexed.
    pub async fn get_last_modified(&self, id: &str) -> Result<Option<i64>> {
        let pool = self.pool.clone();
        let id = id.to_string();
        tokio::task::spawn_blocking(move || {
            let conn = pool.get()?;
            let mut stmt = conn.prepare("SELECT last_modified FROM images WHERE id = ?1")?;
            let mtime: Option<i64> = stmt.query_row([&id], |row| row.get(0)).optional()?;
            Ok(mtime)
        })
        .await?
    }

    /// Inserts or updates multiple image records in a single transaction.
    pub async fn upsert_batch(
        &self,
        ids: Vec<String>,
        vectors: Vec<Vec<f32>>,
        last_modifieds: Vec<i64>,
    ) -> Result<()> {
        let pool = self.pool.clone();
        tokio::task::spawn_blocking(move || {
            let mut conn = pool.get()?;
            let tx = conn.transaction()?;
            {
                let mut stmt = tx.prepare(
                    "INSERT OR REPLACE INTO images (id, vector, last_modified) VALUES (?1, ?2, ?3)",
                )?;
                for i in 0..ids.len() {
                    let vec_bytes: Vec<u8> =
                        vectors[i].iter().flat_map(|f| f.to_le_bytes()).collect();
                    stmt.execute(params![ids[i], vec_bytes, last_modifieds[i]])?;
                }
            }
            tx.commit()?;
            Ok(())
        })
        .await?
    }

    /// Performs a semantic search using cosine similarity (dot product on normalized vectors).
    pub async fn search(&self, query_vector: Vec<f32>, limit: usize) -> Result<Vec<(String, f32)>> {
        let pool = self.pool.clone();
        tokio::task::spawn_blocking(move || {
            let conn = pool.get()?;
            let mut stmt = conn.prepare("SELECT id, vector FROM images")?;

            let rows = stmt.query_map([], |row| {
                let id: String = row.get(0)?;
                let vec_blob: Vec<u8> = row.get(1)?;
                let vec: Vec<f32> = vec_blob
                    .chunks_exact(4)
                    .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
                    .collect();
                Ok((id, vec))
            })?;

            let mut scores = Vec::new();
            for r in rows {
                let (id, vec) = r?;
                let score = crate::vector::dot_product(&query_vector, &vec);
                scores.push((id, score));
            }

            scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

            let result: Vec<(String, f32)> = scores.into_iter().take(limit).collect();
            Ok(result)
        })
        .await?
    }

    /// Returns statistics about indexed folders (number of images per folder).
    pub async fn get_folder_stats(&self) -> Result<Vec<(String, usize)>> {
        let pool = self.pool.clone();
        tokio::task::spawn_blocking(move || {
            let conn = pool.get()?;
            let mut stmt = conn.prepare("SELECT id FROM images")?;

            let ids = stmt.query_map([], |row| row.get::<_, String>(0))?;

            let mut counts = std::collections::HashMap::new();

            for id_res in ids {
                if let Ok(id) = id_res {
                    let path = PathBuf::from(&id);
                    if let Some(parent) = path.parent() {
                        let parent_str = parent.to_string_lossy().to_string();
                        *counts.entry(parent_str).or_insert(0) += 1;
                    }
                }
            }

            let mut result: Vec<_> = counts.into_iter().collect();
            result.sort_by(|a, b| a.0.cmp(&b.0));
            Ok(result)
        })
        .await?
    }

    /// Bulk fetches all indexed filenames and their last modified timestamps.
    pub async fn get_all_files(&self) -> Result<std::collections::HashMap<String, i64>> {
        let pool = self.pool.clone();
        tokio::task::spawn_blocking(move || {
            let conn = pool.get()?;
            let mut stmt = conn.prepare("SELECT id, last_modified FROM images")?;

            let mut files = std::collections::HashMap::new();
            let rows = stmt.query_map([], |row| {
                let id: String = row.get(0)?;
                let last_modified: i64 = row.get(1)?;
                Ok((id, last_modified))
            })?;

            for row in rows {
                if let Ok((id, mtime)) = row {
                    files.insert(id, mtime);
                }
            }
            Ok(files)
        })
        .await?
    }
}
