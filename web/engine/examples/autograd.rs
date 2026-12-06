//! Operator-overloaded tensors and backward, as shown on frankentorch.com.
use ft_api::TensorContext;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // site:begin autograd
    let ctx = TensorContext::strict();
    let x = ctx.tensor(vec![1.0, 2.0, -1.0, 0.5], vec![2, 2], false)?;
    let y = ctx.tensor(vec![1.0, -1.0], vec![2, 1], false)?;
    let w1 = ctx.tensor(vec![0.5, -0.25, 0.25, 0.75], vec![2, 2], true)?;
    let b1 = ctx.tensor(vec![0.1, -0.1], vec![1, 2], true)?;
    let w2 = ctx.tensor(vec![0.6, -0.4], vec![2, 1], true)?;

    let hidden = (x.matmul(&w1) + &b1).relu();
    let diff = &hidden.matmul(&w2) - &y;
    let loss = (&diff * &diff).mean();
    loss.backward();

    let grad_w1 = w1.grad().ok_or("w1 has no gradient")?;
    // site:end
    println!("loss {} grad_w1 {grad_w1:?}", loss.item()?);
    Ok(())
}
