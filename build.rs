#[path = "backend/build.rs"]
mod backend;

fn main() {
    backend::configure();
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        println!("cargo:rustc-link-arg=-Wl,--export-dynamic-symbol=drmCommandWriteRead");
    }
}
