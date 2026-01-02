use anyhow::{Error, Result};
use candle_core::{Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::clip::{ClipConfig, ClipModel};
use candle_transformers::models::siglip::{Config as SiglipConfig, Model as SiglipModel};
use hf_hub::api::sync::Api;
use std::num::NonZeroU32;
use std::path::Path;
use tokenizers::Tokenizer;

enum ModelBackend {
    Clip(ClipModel),
    Siglip(SiglipModel),
}

struct ModelMetadata {
    repo_id: &'static str,
    is_siglip: bool,
    resolution: (u32, u32),
    layers: usize,
    heads: usize,
    hidden_size: usize,
    intermediate_size: usize,
    mean: Vec<f32>,
    std: Vec<f32>,
}

impl ModelMetadata {
    fn get(model_type: &str) -> Self {
        match model_type {
            "siglip-b16" => Self {
                repo_id: "google/siglip-base-patch16-224",
                is_siglip: true,
                resolution: (224, 224),
                layers: 12,
                heads: 12,
                hidden_size: 768,
                intermediate_size: 3072,
                mean: vec![0.5, 0.5, 0.5],
                std: vec![0.5, 0.5, 0.5],
            },
            "siglip-so400m" => Self {
                repo_id: "google/siglip-so400m-patch14-384",
                is_siglip: true,
                resolution: (384, 384),
                layers: 27,
                heads: 16,
                hidden_size: 1152,
                intermediate_size: 4304,
                mean: vec![0.5, 0.5, 0.5],
                std: vec![0.5, 0.5, 0.5],
            },
            "clip" | _ => Self {
                repo_id: "laion/CLIP-ViT-B-32-laion2B-s34B-b79K",
                is_siglip: false,
                resolution: (224, 224),
                layers: 12,
                heads: 12,
                hidden_size: 768,
                intermediate_size: 3072,
                mean: vec![0.48145466, 0.4578275, 0.40821073],
                std: vec![0.26862954, 0.26130258, 0.27577711],
            },
        }
    }
}

/// A high-level model interface that handles both CLIP and SigLIP models,
/// including GPU/CPU dispatch, batch inference, and persistent normalization.
pub struct SmartModel {
    backend: ModelBackend,
    tokenizer: Tokenizer,
    device: Device,
    resolution: (u32, u32),
    mean: Tensor,
    std: Tensor,
}

fn patch(obj: &mut serde_json::Map<String, serde_json::Value>, key: &str, val: serde_json::Value) {
    obj.entry(key.to_string()).or_insert(val);
}

impl SmartModel {
    /// Initializes a new model instance.
    /// 
    /// Downloads the model from Hugging Face Hub if not cached.
    pub fn new(model_type: String, use_gpu: bool, gpu_id: Option<usize>) -> Result<Self> {
        let device = if use_gpu {
            Self::get_gpu_device(gpu_id.unwrap_or(0)).unwrap_or_else(|| {
                eprintln!("Warning: GPU support requested but chosen GPU or binary features not available. Falling back to CPU.");
                Device::Cpu
            })
        } else {
            Device::Cpu
        };

        let meta = ModelMetadata::get(&model_type);
        let api = Api::new()?;
        let repo = api.model(meta.repo_id.to_string());

        let model_file = repo.get("model.safetensors")?;
        let tokenizer_file = repo.get("tokenizer.json")?;

        let tokenizer =
            Tokenizer::from_file(tokenizer_file).map_err(|e| Error::msg(e.to_string()))?;

        let backend = if meta.is_siglip {
            let config_file = repo.get("config.json")?;
            let mut config_val: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(config_file)?)?;

            Self::patch_siglip_config(&mut config_val, &meta);

            let config: SiglipConfig = serde_json::from_value(config_val)
                .map_err(|e| Error::msg(format!("Failed to parse SigLIP config: {}", e)))?;

            let vb = unsafe {
                VarBuilder::from_mmaped_safetensors(
                    &[model_file],
                    candle_core::DType::F32,
                    &device,
                )?
            };
            let model = SiglipModel::new(&config, vb)?;
            ModelBackend::Siglip(model)
        } else {
            let config = ClipConfig::vit_base_patch32();
            let vb = unsafe {
                VarBuilder::from_mmaped_safetensors(
                    &[model_file],
                    candle_core::DType::F32,
                    &device,
                )?
            };
            let model = ClipModel::new(vb, &config)?;
            ModelBackend::Clip(model)
        };

        let mean = Tensor::new(meta.mean, &device)?.reshape((1, 3, 1, 1))?;
        let std = Tensor::new(meta.std, &device)?.reshape((1, 3, 1, 1))?;

        Ok(Self {
            backend,
            tokenizer,
            device,
            resolution: meta.resolution,
            mean,
            std,
        })
    }

    fn get_gpu_device(_gpu_id: usize) -> Option<Device> {
        #[cfg(feature = "cuda")]
        {
            if let Ok(dev) = Device::new_cuda(_gpu_id) {
                return Some(dev);
            }
        }
        #[cfg(feature = "metal")]
        {
            if let Ok(dev) = Device::new_metal(_gpu_id) {
                return Some(dev);
            }
        }
        None
    }

    /// Returns the number of available GPUs on the system.
    pub fn get_num_gpus() -> usize {
        #[cfg(feature = "cuda")]
        {
            candle_core::Device::cuda_is_available();
            if let Ok(count) = candle_core::cuda::device_count() {
                return count;
            }
        }
        #[cfg(feature = "metal")]
        {
            return 1;
        }
        0
    }

    fn patch_siglip_config(config_val: &mut serde_json::Value, meta: &ModelMetadata) {
        use serde_json::json;
        if let Some(obj) = config_val.as_object_mut() {
            if let Some(text_config) = obj.get_mut("text_config").and_then(|v| v.as_object_mut()) {
                patch(text_config, "num_hidden_layers", json!(meta.layers));
                patch(text_config, "max_position_embeddings", json!(64));
                patch(text_config, "hidden_act", json!("gelu"));
                patch(text_config, "layer_norm_eps", json!(1e-6));
                patch(text_config, "pad_token_id", json!(1));
                patch(text_config, "bos_token_id", json!(1));
                patch(text_config, "eos_token_id", json!(2));
            }

            if let Some(vision_config) =
                obj.get_mut("vision_config").and_then(|v| v.as_object_mut())
            {
                patch(vision_config, "num_hidden_layers", json!(meta.layers));
                patch(vision_config, "hidden_act", json!("gelu"));
                patch(vision_config, "layer_norm_eps", json!(1e-6));
                patch(vision_config, "hidden_size", json!(meta.hidden_size));
                patch(
                    vision_config,
                    "intermediate_size",
                    json!(meta.intermediate_size),
                );
                patch(vision_config, "num_attention_heads", json!(meta.heads));
                patch(vision_config, "image_size", json!(meta.resolution.0));
                patch(vision_config, "num_channels", json!(3));
            }

            patch(obj, "num_hidden_layers", json!(meta.layers));
            patch(obj, "pad_token_id", json!(1));
            patch(obj, "bos_token_id", json!(1));
            patch(obj, "eos_token_id", json!(2));
            patch(obj, "hidden_size", json!(meta.hidden_size));
            patch(obj, "vocab_size", json!(32000));
        }
    }

    fn normalize_vector(features: Vec<f32>) -> Vec<f32> {
        let norm = features.iter().map(|x| x * x).sum::<f32>().sqrt();
        features.iter().map(|x| x / norm).collect()
    }

    /// Generates a normalized embedding for the provided text query.
    pub fn get_text_embedding(&self, text: &str) -> Result<Vec<f32>> {
        let tokens = self
            .tokenizer
            .encode(text, true)
            .map_err(|e| Error::msg(e.to_string()))?;

        let input_ids = Tensor::new(tokens.get_ids(), &self.device)?.unsqueeze(0)?;

        let features = match &self.backend {
            ModelBackend::Clip(model) => {
                let text_features = model.get_text_features(&input_ids)?;
                text_features.flatten_all()?.to_vec1::<f32>()?
            }
            ModelBackend::Siglip(model) => {
                let text_features = model.get_text_features(&input_ids)?;
                text_features.flatten_all()?.to_vec1::<f32>()?
            }
        };

        Ok(Self::normalize_vector(features))
    }

    /// Preprocesses an image file into a tensor suitable for model inference.
    /// 
    /// Uses SIMD acceleration on CPU and Candle-based resizing on GPU.
    pub fn preprocess_image(&self, image_path: &Path) -> Result<Tensor> {
        preprocess_image(image_path, &self.device, self.resolution)
    }

    /// Runs batch inference on a stack of image tensors.

    /// Runs batch inference on a stack of image tensors.
    pub fn get_image_embeddings_batch(&self, batch: &Tensor) -> Result<Vec<Vec<f32>>> {
        let batch = batch.to_device(&self.device)?;

        let batch = (batch.broadcast_sub(&self.mean)? / self.std.broadcast_as(batch.shape())?)?;

        let features = match &self.backend {
            ModelBackend::Clip(model) => model.get_image_features(&batch)?,
            ModelBackend::Siglip(model) => model.get_image_features(&batch)?,
        };

        let (b_size, _d_model) = features.dims2()?;
        let mut results = Vec::with_capacity(b_size);
        for i in 0..b_size {
            let vec = features.get(i)?.flatten_all()?.to_vec1::<f32>()?;
            results.push(Self::normalize_vector(vec));
        }

        Ok(results)
    }

    /// Utility method to get an embedding for a single image file.
    pub fn get_image_embedding(&self, image_path: &Path) -> Result<Vec<f32>> {
        let tensor = self.preprocess_image(image_path)?.unsqueeze(0)?;
        let embeddings = self.get_image_embeddings_batch(&tensor)?;
        Ok(embeddings[0].clone())
    }
}

/// Standalone image preprocessing function for better testability.
fn preprocess_image(image_path: &Path, device: &Device, resolution: (u32, u32)) -> Result<Tensor> {
    let (width, height) = resolution;
    let img = image::open(image_path)?;

    if device.is_cpu() {
        // CPU path: use fast_image_resize for SIMD-accelerated resizing
        use fast_image_resize as fr;

        let rgb_img = img.into_rgb8();
        let (orig_w, orig_h) = rgb_img.dimensions();

        let src_image = fr::Image::from_vec_u8(
            NonZeroU32::new(orig_w).unwrap(),
            NonZeroU32::new(orig_h).unwrap(),
            rgb_img.into_raw(),
            fr::PixelType::U8x3,
        )
        .map_err(|e| Error::msg(e.to_string()))?;

        let mut dst_image = fr::Image::new(
            NonZeroU32::new(width).unwrap(),
            NonZeroU32::new(height).unwrap(),
            fr::PixelType::U8x3,
        );

        let mut resizer =
            fr::Resizer::new(fr::ResizeAlg::SuperSampling(fr::FilterType::Bilinear, 2));
        resizer
            .resize(&src_image.view(), &mut dst_image.view_mut())
            .map_err(|e| Error::msg(e.to_string()))?;

        let data = dst_image.into_vec();
        let tensor =
            Tensor::from_vec(data, (height as usize, width as usize, 3), &Device::Cpu)?
                .permute((2, 0, 1))?;
        let tensor = (tensor.to_dtype(candle_core::DType::F32)? / 255.0)?;
        Ok(tensor)
    } else {
        // GPU path: Load to CPU, then resize on GPU using Candle
        let rgb_img = img.into_rgb8();
        let (orig_w, orig_h) = rgb_img.dimensions();
        let data = rgb_img.into_raw();

        let tensor =
            Tensor::from_vec(data, (orig_h as usize, orig_w as usize, 3), &Device::Cpu)?
                .permute((2, 0, 1))? // (C, H, W)
                .to_device(device)?;

        let tensor = (tensor.to_dtype(candle_core::DType::F32)? / 255.0)?;

        // upsample_nearest2d expects (B, C, H, W). We use nearest for speed.
        let tensor = tensor
            .unsqueeze(0)?
            .upsample_nearest2d(height as usize, width as usize)?
            .squeeze(0)?;

        Ok(tensor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_preprocess_image_shape() {
        // Create a fake test image (10x10 RGB) with a proper extension
        let tmp_file = tempfile::Builder::new().suffix(".jpg").tempfile().unwrap();
        let mut img_buffer = image::RgbImage::new(10, 10);
        for pixel in img_buffer.pixels_mut() {
            *pixel = image::Rgb([255, 255, 255]);
        }
        img_buffer.save_with_format(tmp_file.path(), image::ImageFormat::Jpeg).unwrap();

        let tensor = preprocess_image(tmp_file.path(), &Device::Cpu, (224, 224)).unwrap();
        
        // Shape should be (3, 224, 224)
        assert_eq!(tensor.dims(), &[3, 224, 224]);
        
        // Values should be normalized to [0, 1]
        let data = tensor.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!(data.iter().all(|&v| (v - 1.0).abs() < 1e-6));
    }
}
