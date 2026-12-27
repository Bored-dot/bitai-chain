#[cfg(all(feature = "std", feature = "metadata-hash"))]
fn build_canonical_wasm() {
	substrate_wasm_builder::WasmBuilder::init_with_defaults()
		.enable_metadata_hash("UNIT", 12)
		.build();
}

#[cfg(all(feature = "std", not(feature = "metadata-hash")))]
fn build_canonical_wasm() {
	substrate_wasm_builder::WasmBuilder::build_using_defaults();
}

/// Live mainnet still reports specVersion 106. Substrate WASM overrides only
/// replace an on-chain runtime when the override blob reports that same spec.
/// Build a second v2.1 blob that keeps the live spec so existing databases
/// execute the upgraded rules without a manual `--wasm-runtime-overrides` flag.
#[cfg(feature = "std")]
fn build_live_compat_wasm() {
	use std::{env, fs, path::PathBuf, process::Command};

	println!("cargo:rerun-if-env-changed=BITAI_BUILDING_LIVE_COMPAT");
	println!("cargo:rerun-if-env-changed=SKIP_WASM_BUILD");

	let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
	let live_rs = out_dir.join("wasm_binary_live.rs");
	let live_wasm = out_dir.join("bitai_runtime_live_compat.wasm");

	if env::var("BITAI_BUILDING_LIVE_COMPAT").ok().as_deref() == Some("1")
		|| env::var("SKIP_WASM_BUILD").is_ok()
	{
		if !live_rs.exists() {
			fs::write(
				&live_rs,
				"pub const WASM_BINARY_LIVE_COMPAT: Option<&[u8]> = None;\n",
			)
			.expect("write live compat stub");
		}
		return;
	}

	let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
	let workspace = manifest_dir
		.parent()
		.expect("runtime crate lives in the workspace")
		.to_path_buf();
	let target_dir = out_dir.join("live-compat-target");
	let cargo = env::var("CARGO").unwrap_or_else(|_| "cargo".into());

	let mut cmd = Command::new(cargo);
	cmd.current_dir(&workspace)
		.env("CARGO_TARGET_DIR", &target_dir)
		.env("BITAI_BUILDING_LIVE_COMPAT", "1")
		.env("WASM_BUILD_TYPE", "release")
		.args([
			"build",
			"-p",
			"solochain-template-runtime",
			"--release",
			"--offline",
			"--features",
			"live-compat-spec",
		]);
	if env::var("CARGO_NET_OFFLINE").ok().as_deref() != Some("true") {
		// Keep the nested build offline-friendly, but allow the parent flags to win.
	}

	let status = cmd.status().expect("spawn live-compat runtime build");
	assert!(
		status.success(),
		"live-compat runtime WASM build failed; existing chain databases need a specVersion 106 override blob"
	);

	let wbuild = target_dir
		.join("release")
		.join("wbuild")
		.join("solochain-template-runtime");
	let candidates = [
		wbuild.join("solochain_template_runtime.compact.wasm"),
		wbuild.join("solochain_template_runtime.wasm"),
		wbuild.join("solochain_template_runtime.compact.compressed.wasm"),
	];
	let source = candidates
		.iter()
		.find(|path| path.exists())
		.unwrap_or_else(|| panic!("live-compat WASM missing under {}", wbuild.display()));
	fs::copy(source, &live_wasm).expect("copy live-compat WASM");
	fs::write(
		&live_rs,
		format!(
			"pub const WASM_BINARY_LIVE_COMPAT: Option<&[u8]> = Some(include_bytes!({:?}));\n",
			live_wasm
		),
	)
	.expect("write live compat include");
}

#[cfg(feature = "std")]
fn main() {
	build_canonical_wasm();
	build_live_compat_wasm();
}

/// The wasm builder is deactivated when compiling
/// this crate for wasm to speed up the compilation.
#[cfg(not(feature = "std"))]
fn main() {}
