fn main() {
    println!("cargo:rerun-if-env-changed=LARP_PERM_TEST_AGILITY");
    println!("cargo:rustc-check-cfg=cfg(larp_perm_test_agility)");
    if std::env::var("LARP_PERM_TEST_AGILITY").as_deref() == Ok("1")
        && std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-cfg=larp_perm_test_agility");
        println!("cargo:rustc-link-arg=/EXPORT:D3D12SDKVersion,DATA");
        println!("cargo:rustc-link-arg=/EXPORT:D3D12SDKPath,DATA");
    }
}
