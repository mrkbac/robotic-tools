//! Builds the vendored Cloudini C++ library (`scripts/update_cloudini.sh` updates it) and the shim around it.

use std::env;
use std::path::{Path, PathBuf};

fn main() {
    let vendor = Path::new("vendor/cloudini");
    println!("cargo::rerun-if-changed=vendor");
    println!("cargo::rerun-if-changed=src/shim.cpp");
    println!("cargo::rerun-if-changed=src/msvc.h");

    let sources: Vec<PathBuf> = vendor
        .join("src")
        .read_dir()
        .expect("vendored Cloudini sources")
        .map(|entry| entry.expect("vendored Cloudini source").path())
        .filter(|path| path.extension().is_some_and(|extension| extension == "cpp"))
        .collect();
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++20")
        .warnings(false)
        // As upstream: the codec needs it, and the bytes must not depend on fused multiply-add.
        .opt_level(3)
        .flag_if_supported("-ffp-contract=off")
        .include(vendor.join("include"))
        .include(vendor.join("src"))
        .file("src/shim.cpp")
        .files(sources);
    for library in ["ZSTD", "LZ4"] {
        let include = env::var(format!("DEP_{library}_INCLUDE")).expect("headers of the C library");
        build.include(include);
    }
    // Upstream's SIMD code is written for SSE4.1. ARM translates it with sse2neon.
    let architecture = env::var("CARGO_CFG_TARGET_ARCH").expect("set by cargo");
    let compiler = env::var("CARGO_CFG_TARGET_ENV").expect("set by cargo");
    match (architecture.as_str(), compiler.as_str()) {
        (_, "msvc") => {
            // MSVC includes this header before every source.
            build.include("src").flag("/FImsvc.h").flag("/EHsc");
        }
        ("x86_64", _) => {
            build.flag("-msse4.1");
        }
        ("aarch64", _) => {
            build
                .include("vendor/sse2neon")
                .define("CLOUDINI_USE_SSE2NEON", None);
        }
        _ => {}
    }
    build.compile("cloudini");
}
