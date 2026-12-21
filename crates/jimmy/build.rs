use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=assets/jimmy.rc");
    println!("cargo:rerun-if-changed=assets/jimmy.ico");
    println!("cargo:rerun-if-changed=assets/jimmy-transcribing.ico");
    println!("cargo:rerun-if-changed=assets/jimmy-muted.ico");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    if target_os == "macos" {
        // Prebuilt `ort-sys` CoreML objects reference Clang's
        // `___isPlatformVersionAtLeast` helper in `libclang_rt.osx.a`.
        if let Ok(output) = Command::new("clang").arg("--print-resource-dir").output()
            && output.status.success()
        {
            let resource_dir = String::from_utf8_lossy(&output.stdout).trim().to_owned();
            let darwin_lib = PathBuf::from(resource_dir).join("lib").join("darwin");
            if darwin_lib.join("libclang_rt.osx.a").is_file() {
                println!("cargo:rustc-link-search=native={}", darwin_lib.display());
                println!("cargo:rustc-link-lib=static=clang_rt.osx");
            }
        }
        return;
    }
    if target_os != "windows" {
        return;
    }

    if target_env == "msvc" {
        // Jimmy runs ONNX Runtime strictly on CPU (0 VRAM) and never initializes
        // the DirectML EP. Delay-loading DirectML / D3D12 / DXGI guarantees the
        // single-file `jimmy.exe` launches cleanly on any Windows 10/11 machine
        // even without DirectML.dll next to the binary.
        println!("cargo:rustc-link-lib=delayimp");
        println!("cargo:rustc-link-arg=/DELAYLOAD:DirectML.dll");
        println!("cargo:rustc-link-arg=/DELAYLOAD:d3d12.dll");
        println!("cargo:rustc-link-arg=/DELAYLOAD:dxgi.dll");
    }

    // Embed the Jimmy mascot icon as the Windows Explorer `.exe` icon when a
    // resource compiler (`llvm-rc` or `rc`) is available.
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let rc_path = manifest_dir.join("assets").join("jimmy.rc");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let res_path = out_dir.join("jimmy.res");
    let compiled = ["llvm-rc", "rc"]
        .into_iter()
        .any(|tool| {
            Command::new(tool)
                .args([
                    "/fo",
                    res_path.to_str().unwrap(),
                    rc_path.to_str().unwrap(),
                ])
                .status()
                .is_ok_and(|s| s.success())
        });
    if compiled && res_path.is_file() {
        println!("cargo:rustc-link-arg={}", res_path.display());
    }
}
