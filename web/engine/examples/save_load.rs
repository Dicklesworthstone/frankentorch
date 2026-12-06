//! Save and load weights as safetensors, as shown on frankentorch.com.
use ft_api::FrankenTorchSession;
use ft_core::ExecutionMode;
use ft_nn::{Linear, Module};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::temp_dir().join("frankentorch-site-example");
    std::fs::create_dir_all(&dir)?;
    let path = dir.join("model.safetensors");
    let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
    // site:begin save
    let model = Linear::new(&mut session, 4, 2, true)?;
    let state = model.state_dict(&session)?;
    ft_serialize::save_safetensors(&state, &path, None)?;

    let restored = Linear::new(&mut session, 4, 2, true)?;
    let weights = ft_serialize::load_safetensors(&path)?;
    restored.load_state_dict(&mut session, &weights, true)?;
    // site:end
    let (a, b) = (model.parameters(), restored.parameters());
    for (p, q) in a.iter().zip(&b) {
        assert_eq!(session.tensor_values(*p)?, session.tensor_values(*q)?);
    }
    println!("restored {} tensors from {}", weights.len(), path.display());
    Ok(())
}
