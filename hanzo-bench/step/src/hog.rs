//! A second GPU job: short compute command buffers, back to back, until the
//! time is up. Bounded, so it never outlives the measurement.
use crate::row::Opts;

#[cfg(target_os = "macos")]
pub fn run(o: &Opts) -> anyhow::Result<()> {
    let device =
        metal::Device::system_default().ok_or_else(|| anyhow::anyhow!("no Metal device"))?;
    let source = "#include <metal_stdlib>\nusing namespace metal;\n\
        kernel void spin(device float *d [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n\
        float x = d[i]; for (int k = 0; k < 4000; k++) { x = fma(x, 1.000001f, 0.5f); } d[i] = x; }";
    let library = device
        .new_library_with_source(source, &metal::CompileOptions::new())
        .map_err(anyhow::Error::msg)?;
    let function = library
        .get_function("spin", None)
        .map_err(anyhow::Error::msg)?;
    let pipeline = device
        .new_compute_pipeline_state_with_function(&function)
        .map_err(anyhow::Error::msg)?;
    let threads = 1u64 << 18;
    let buffer = device.new_buffer(threads * 4, metal::MTLResourceOptions::StorageModeShared);
    let queue = device.new_command_queue();
    let seconds = o.num("seconds", 120) as u64;
    let start = std::time::Instant::now();
    let mut count = 0u64;
    while start.elapsed().as_secs() < seconds {
        let command = queue.new_command_buffer();
        let encoder = command.new_compute_command_encoder();
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_buffer(0, Some(&buffer), 0);
        encoder.dispatch_threads(
            metal::MTLSize::new(threads, 1, 1),
            metal::MTLSize::new(256, 1, 1),
        );
        encoder.end_encoding();
        command.commit();
        command.wait_until_completed();
        count += 1;
    }
    println!(
        "hog: {count} buffers, {:.1} ms each",
        start.elapsed().as_secs_f64() * 1e3 / count as f64
    );
    Ok(())
}

#[cfg(not(target_os = "macos"))]
pub fn run(_: &Opts) -> anyhow::Result<()> {
    anyhow::bail!("the GPU hog is Metal only")
}
