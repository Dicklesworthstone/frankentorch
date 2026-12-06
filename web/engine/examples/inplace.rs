//! The saved-tensor version check, as shown on frankentorch.com.
use ft_api::FrankenTorchSession;
use ft_core::ExecutionMode;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
    // site:begin inplace
    let a = s.tensor_variable(vec![2.0, 3.0], vec![2], true)?;
    let b = s.tensor_variable(vec![4.0, 5.0], vec![2], false)?;
    let c = s.tensor_mul(a, b)?; // saves b for the backward pass
    let loss = s.tensor_sum(c)?;

    let two = s.tensor_variable(vec![2.0, 2.0], vec![2], false)?;
    s.tensor_mul_(b, two)?; // b changes after it was saved

    let err = s.tensor_backward(loss).unwrap_err();
    println!("{err}");
    // site:end
    assert!(
        err.to_string()
            .contains("modified by an in-place operation")
    );
    Ok(())
}
