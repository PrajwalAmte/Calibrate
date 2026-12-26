use std::path::Path;

/// What kind of model `--model` points to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFormat {
    Onnx,
    Gguf,
    TorchScript,
    SafeTensors,
    /// A directory with `config.json` and weights, or a weights file in one.
    HuggingFace,
}

impl ModelFormat {
    pub fn detect(path: &Path) -> Option<Self> {
        let has_config = |dir: &Path| dir.join("config.json").is_file();
        if path.is_dir() {
            return has_config(path).then_some(Self::HuggingFace);
        }
        match path.extension()?.to_str()? {
            "onnx" => Some(Self::Onnx),
            "gguf" => Some(Self::Gguf),
            "pt" | "pth" | "torchscript" => Some(Self::TorchScript),
            "safetensors" if path.parent().is_some_and(has_config) => Some(Self::HuggingFace),
            "safetensors" => Some(Self::SafeTensors),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Onnx => "ONNX",
            Self::Gguf => "GGUF",
            Self::TorchScript => "TorchScript",
            Self::SafeTensors => "SafeTensors",
            Self::HuggingFace => "Hugging Face",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn files_are_recognised_by_extension() {
        for (name, expected) in [
            ("model.onnx", Some(ModelFormat::Onnx)),
            ("weights.gguf", Some(ModelFormat::Gguf)),
            ("model.pt", Some(ModelFormat::TorchScript)),
            ("model.safetensors", Some(ModelFormat::SafeTensors)),
            ("model.bin", None),
            ("model", None),
        ] {
            assert_eq!(ModelFormat::detect(Path::new(name)), expected, "{name}");
        }
    }

    #[test]
    fn a_directory_needs_a_config() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(ModelFormat::detect(dir.path()), None);
        std::fs::write(dir.path().join("config.json"), "{}").unwrap();
        assert_eq!(
            ModelFormat::detect(dir.path()),
            Some(ModelFormat::HuggingFace)
        );
        let weights = dir.path().join("model.safetensors");
        std::fs::write(&weights, b"x").unwrap();
        assert_eq!(
            ModelFormat::detect(&weights),
            Some(ModelFormat::HuggingFace)
        );
    }
}
