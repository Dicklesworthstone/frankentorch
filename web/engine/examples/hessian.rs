//! A Hessian through a linear solve, as shown on frankentorch.com.
use ft_api::FrankenTorchSession;
use ft_core::ExecutionMode;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
    // site:begin hessian
    let a = session.tensor_variable(vec![4.0, 1.0, 2.0, 3.0], vec![2, 2], true)?;
    let b = session.tensor_variable(vec![1.0, 2.0], vec![2], false)?;
    let x = session.tensor_linalg_solve(a, b)?;
    let out = session.tensor_sum(x)?;
    let hessian = session.tensor_functional_hessian(out, a)?; // 4 × 4, row-major
    // site:end
    println!("hessian {hessian:?}");
    assert_eq!(hessian.len(), 16);
    Ok(())
}
