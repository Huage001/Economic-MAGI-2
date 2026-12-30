use std::{env, path::PathBuf};

fn main() {
    for key in ["MAGI2_LIBEXEC", "MAGI2_CANN", "ASCEND_HOME_PATH"] {
        println!("cargo:rerun-if-env-changed={key}");
    }
    let cann = env::var("MAGI2_CANN")
        .or_else(|_| env::var("ASCEND_HOME_PATH"))
        .unwrap_or_else(|_| "/usr/local/Ascend/cann-9.2.1".to_owned());
    let libexec = env::var_os("MAGI2_LIBEXEC").map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../libexec")
    });
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed={}/libmagi2_mxfp4_c.so", libexec.display());
    println!("cargo:rustc-link-search=native={}", libexec.display());
    println!("cargo:rustc-link-search=native={cann}/lib64");
    for lib in ["magi2_mxfp4_c", "ascendcl", "opapi", "nnopbase"] {
        println!("cargo:rustc-link-lib=dylib={lib}");
    }
    // Keep both the cdylib and benchmark relocatable. CANN is provided by set_env.sh.
    println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN");
}
