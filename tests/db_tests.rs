use fizzy::db::Database;
use tempfile::tempdir;

#[tokio::test]
async fn test_db_upsert_and_search() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("test.db");
    let db = Database::at_path(db_path).await.unwrap();

    let ids = vec!["img1.jpg".to_string(), "img2.jpg".to_string()];
    let vectors = vec![
        vec![1.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0],
    ];
    let mtimes = vec![12345, 12346];

    db.upsert_batch(ids, vectors, mtimes).await.unwrap();

    // Verify last modified
    let mtime = db.get_last_modified("img1.jpg").await.unwrap();
    assert_eq!(mtime, Some(12345));

    // Verify search (img1 should be identical to 1,0,0)
    let results = db.search(vec![1.0, 0.0, 0.0], 10).await.unwrap();
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].0, "img1.jpg");
    assert!(results[0].1 > 0.999);

    // Verify folder stats
    let stats = db.get_folder_stats().await.unwrap();
    // Both images share the same parent (empty string for these relative paths)
    assert!(!stats.is_empty());
}
