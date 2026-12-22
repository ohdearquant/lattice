//! Inspect the pinned decision model without instantiating an inference engine.

#[path = "support/decision_snapshot.rs"]
mod snapshot;

fn main() -> snapshot::Result<()> {
    snapshot::admit()?;
    println!("DEC_END mode=admit");
    Ok(())
}
