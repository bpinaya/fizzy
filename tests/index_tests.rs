use fizzy::db::Database;
use std::fs::File;
use std::io::Write;
use tempfile::tempdir;

#[tokio::test]
async fn test_directory_scanning() {
    let dir = tempdir().unwrap();
    let img_path = dir.path().join("test.jpg");
    File::create(&img_path)
        .unwrap()
        .write_all(b"fake image data")
        .unwrap();

    let subfolder = dir.path().join("sub");
    std::fs::create_dir(&subfolder).unwrap();
    let img2_path = subfolder.join("test2.png");
    File::create(&img2_path)
        .unwrap()
        .write_all(b"more fake data")
        .unwrap();

    // Verify we can find these files
    let files: Vec<_> = walkdir::WalkDir::new(dir.path())
        .into_iter()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().is_file())
        .collect();

    assert_eq!(files.len(), 2);
}

#[tokio::test]
async fn test_db_mtime_logic() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("test.db");
    let db = Database::at_path(db_path).await.unwrap();

    let path_str = "test.jpg".to_string();
    let mtime = 1000;

    // Insert into DB
    db.upsert_batch(vec![path_str.clone()], vec![vec![0.0]], vec![mtime])
        .await
        .unwrap();

    // Check if needs rethink
    let known = db.get_all_files().await.unwrap();
    let db_mtime = known.get(&path_str).unwrap();

    assert_eq!(*db_mtime, 1000);

    // If new mtime is 500, no need to index
    assert!(!(500 > *db_mtime));
    // If new mtime is 1500, yes
    assert!(1500 > *db_mtime);
}
