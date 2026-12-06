//! Reading the backward report and the evidence ledger, as shown on frankentorch.com.
use ft_api::FrankenTorchSession;
use ft_core::ExecutionMode;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // site:begin evidence
    let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
    let w = s.tensor_variable(vec![0.5, -1.5], vec![2], true)?;
    let x = s.tensor_variable(vec![2.0, 4.0], vec![2], false)?;
    let y = s.tensor_mul(w, x)?;
    let loss = s.tensor_sum(y)?;
    let report = s.tensor_backward(loss)?;

    for step in &report.steps {
        println!("node {:>2}  {}", step.node.0, step.rule);
    }
    println!("order {:?}", report.telemetry.execution_order);
    for entry in s.evidence() {
        println!("{:?}: {}", entry.kind, entry.summary);
    }
    // site:end
    Ok(())
}
