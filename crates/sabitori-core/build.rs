//! Builds the vendored libsamplerate 0.1.9 (the resampler UVR's VR models
//! use, through python-samplerate 0.1.0) and stages the ONNX Runtime DLLs
//! (fetched by yojin's `download_ort.ps1 -Dest .` into the repo root) next to
//! every executable built in this workspace (`yojin_build::stage_runtime`).

use std::path::PathBuf;

fn main() {
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let src = manifest.join("vendor/libsamplerate-0.1.9");
    println!("cargo:rerun-if-changed={}", src.display());
    cc::Build::new()
        .include(&src)
        .files(["samplerate.c", "src_sinc.c", "src_zoh.c", "src_linear.c"].map(|f| src.join("src").join(f)))
        .warnings(false)
        .compile("samplerate");

    let root = manifest.ancestors().nth(2).expect("crates/<name> has a workspace root");
    yojin_build::stage_runtime(root);
}
