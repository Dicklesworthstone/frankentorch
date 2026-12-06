//! The training loop on frankentorch.com, beside the PyTorch it mirrors.
//! The site shows the lines between the `site:` markers; `bun run examples` compiles and runs it.
use ft_api::FrankenTorchSession;
use ft_core::ExecutionMode;
use ft_data::{DataItem, DataLoader, DataLoaderConfig, TensorDataset};
use ft_nn::{Linear, Module};
use ft_optim::{Adam, LRScheduler, Optimizer, StepLR};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // y = 2·x1 + 3·x2 + 1 on an 8 × 8 grid.
    let items: Vec<DataItem> = (0..64)
        .map(|i| {
            let (x1, x2) = (f64::from(i % 8) / 4.0 - 1.0, f64::from(i / 8) / 4.0 - 1.0);
            DataItem::input_target(
                vec![x1, x2],
                vec![2],
                vec![2.0 * x1 + 3.0 * x2 + 1.0],
                vec![1],
            )
        })
        .collect();
    let dataset = TensorDataset::new(items);
    let (mut first, mut last) = (f64::NAN, f64::NAN);
    // site:begin train
    let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
    let l1 = Linear::new(&mut session, 2, 8, true)?;
    let l2 = Linear::new(&mut session, 8, 1, true)?;
    let mut params = l1.parameters();
    params.extend(l2.parameters());
    let mut optimizer = Adam::new(params, 0.01);
    let mut scheduler = StepLR::new(&optimizer, 40);
    let keep = session.autograd_graph_node_count();

    for _epoch in 0..100 {
        let config = DataLoaderConfig::new(16).with_shuffle(true);
        let mut loader = DataLoader::new(&dataset, config);
        while let Some(batch) = loader.next_batch(&mut session)? {
            let x = batch.input().ok_or("no input")?;
            let y = batch.target().ok_or("no target")?;
            let h = l1.forward(&mut session, x)?;
            let h = session.tensor_relu(h)?;
            let pred = l2.forward(&mut session, h)?;
            let loss = session.mse_loss(pred, y)?;
            optimizer.zero_grad(&mut session)?;
            let report = session.tensor_backward(loss)?;
            optimizer.step(&mut session, &report)?;
            // site:skip
            last = session.tensor_values(loss)?[0];
            if first.is_nan() {
                first = last;
            }
            // site:resume
            session.truncate_autograd_graph(keep);
        }
        scheduler.step(&mut optimizer, None);
    }
    // site:end
    println!("first batch loss {first:.6}, last {last:.6}");
    assert!(
        last < first / 20.0,
        "the loop should fit a linear target: {first} -> {last}"
    );
    Ok(())
}
