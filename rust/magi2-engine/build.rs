use std::path::PathBuf;

fn main() {
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let repo_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .expect("rust/magi2-engine must live two levels under repo root");
    let libexec = std::env::var("MAGI2_LIBEXEC")
        .map(PathBuf::from)
        .unwrap_or_else(|_| repo_root.join("libexec"));
    let cann = std::env::var("CANN_ROOT")
        .or_else(|_| std::env::var("ASCEND_HOME_PATH"))
        .unwrap_or_else(|_| "/usr/local/Ascend/ascend-toolkit/latest".to_string());

    println!("cargo:rustc-link-search=native={}/lib64", cann);
    println!("cargo:rustc-link-search=native={}/aarch64-linux/lib64", cann);
    println!("cargo:rustc-link-search=native={}", libexec.display());
    println!("cargo:rustc-link-lib=dylib=ascendcl");
    println!("cargo:rustc-link-lib=dylib=magi2_ascendc_c");
    // Resolve sibling libmagi2_ascendc_c.so inside libexec/ regardless of clone path.
    println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=CANN_ROOT");
    println!("cargo:rerun-if-env-changed=ASCEND_HOME_PATH");
    println!("cargo:rerun-if-env-changed=MAGI2_LIBEXEC");
}
