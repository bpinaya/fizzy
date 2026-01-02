# Fizzy: fzf for Images using CLIP or SigLIP

Fizzy is a high-performance, CLI-first semantic image search tool. It uses state-of-the-art vision models (CLIP, SigLIP) to understand the content of your images, allowing you to search through thousands of files using natural language.

## Features

- **Blazing Fast Indexing**: Parallel file scanning and batch processing (CPU/GPU).
- **Interactive Fuzzy Search**: Live preview and search powered by `fzf` and `chafa`.
- **Hybrid Search**: Combine custom tags with natural language queries.
- **Robust Persistence**: SQLite-backed index with WAL mode for fast concurrent access.
- **Multiple Backends**: Support for CLIP (ViT-B/32) and SigLIP (B16, SO400M) models.

## Installation

### Prerequisites

- **Required**: [Rust & Cargo](https://rustup.rs/) (for building).
- **Required**: [fzf](https://github.com/junegunn/fzf) (for interactive mode).
- **Recommended**: [chafa](https://hpjansson.org/chafa/) (for high-quality terminal image previews).

### Building from Source

```bash
# Clone the repository
git clone https://github.com/yourusername/fizzy.git
cd fizzy

# Build for CPU
cargo build --release

# OR Build with GPU support (Linux/CUDA)
cargo build --release --features cuda

# OR Build with GPU support (macOS/Metal)
cargo build --release --features metal
```

The binary will be available at `./target/release/fzy`. You can move it to your `/usr/local/bin` or add it to your `PATH`.

## Usage

### 1. Indexing
Initialize or update your image index. Fizzy automatically detects new or modified files.
```bash
fzy --index ~/Pictures
```

### 2. Interactive Mode (The "Magic" way)
Launch a live search interface with image previews.
```bash
fzy
```

### 3. Semantic Search (CLI)
Query your images directly from the command line.
```bash
fzy --search "a sunset over the mountains"
```

### 4. Image Comparison
Find images that look similar to a specific file.
```bash
fzy --compare path/to/my_photo.jpg
```

### 5. Tagging & Hybrid Search
Give images custom names for easy recall.
```bash
# Tag an image
fzy --tag path/to/target.jpg mydog

# Search using the tag as a reference
fzy --search "mydog playing in the park"
```

## Configuration

Fizzy searches for a configuration file at `~/.config/fzy/config.toml`. 

### Configuration Template
Copy this to `~/.config/fzy/config.toml` to customize your experience:

```toml
# The model architecture to use. 
# Options: "clip", "siglip-b16", "siglip-so400m" (default: "clip")
model = "clip"

# Enable GPU acceleration (requires building with 'cuda' or 'metal' features)
use_gpu = true

# Specify GPU IDs to use (default: [0])
gpu_ids = [0]

# Number of images to process in one batch during indexing (default: 8)
batch_size = 8

# Number of results to return in search (default: 10)
search_limit = 20

# Show similarity scores in list output (default: false)
show_scores = true

# The size of the chafa preview in interactive mode (default: "20x20")
preview_size = "60x60"

# Number of threads to use for parallel operations. Empty means all logical cores.
# num_threads = 4
```

## Architecture

- **Inference Engine**: Powered by [Candle](https://github.com/huggingface/candle), a minimalist ML framework for Rust.
- **Database**: Uses SQLite for localized, low-overhead metadata and embedding storage.
- **Preprocessing**: Optimized image resizing via `fast_image_resize` (SIMD) for maximum throughput.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

MIT License. See `LICENSE` for details.

## TODO

- [ ] Add support for more image formats (WebP, TIFF)
- [ ] Add support for video search
- [ ] Add better tagging support (face tagging, location tagging, multiple image tagging)
- [ ] Add support for `usls`, since currently we only use `candle`, this will allow us to add support for latest models like MobileCLIP-S0 or MobileCLIP-S2