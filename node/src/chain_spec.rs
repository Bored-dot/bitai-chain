use sc_service::{ChainType, Properties};
use solochain_template_runtime::{
	genesis_config_presets::MAINNET_RUNTIME_PRESET, GENESIS_MESSAGE, TOKEN_DECIMALS, TOKEN_SYMBOL,
	WASM_BINARY,
};

/// Specialized `ChainSpec`. This is a specialization of the general Substrate ChainSpec type.
pub type ChainSpec = sc_service::GenericChainSpec;

fn bitai_properties() -> Properties {
	let mut properties = Properties::new();
	properties.insert("tokenSymbol".into(), TOKEN_SYMBOL.into());
	properties.insert("tokenDecimals".into(), TOKEN_DECIMALS.into());
	properties.insert("ss58Format".into(), 42.into());
	properties.insert("genesisMessage".into(), GENESIS_MESSAGE.into());
	properties
}

/// Development and local chains connect manually (`--bootnodes`).
fn bootnodes_placeholder() -> Vec<sc_network::config::MultiaddrWithPeerId> {
	vec![]
}

/// Public bitAI Mainnet bootnode.
fn mainnet_boot_nodes() -> Vec<sc_network::config::MultiaddrWithPeerId> {
	vec![
		"/dns/bitai-node.duckdns.org/tcp/30333/p2p/12D3KooWNDMTaf4Jw2prHVA4yugYu6m7A82pFHEdFxPkhWCqvnAZ"
			.parse()
			.expect("valid mainnet bootnode multiaddr"),
	]
}

pub fn development_chain_spec() -> Result<ChainSpec, String> {
	Ok(ChainSpec::builder(
		WASM_BINARY.ok_or_else(|| "Development wasm not available".to_string())?,
		None,
	)
	.with_name("bitAI Development")
	.with_id("dev")
	.with_chain_type(ChainType::Development)
	.with_genesis_config_preset_name(sp_genesis_builder::DEV_RUNTIME_PRESET)
	.with_protocol_id("bitai")
	.with_properties(bitai_properties())
	.with_boot_nodes(bootnodes_placeholder())
	.build())
}

pub fn local_chain_spec() -> Result<ChainSpec, String> {
	Ok(ChainSpec::builder(
		WASM_BINARY.ok_or_else(|| "Development wasm not available".to_string())?,
		None,
	)
	.with_name("bitAI Local Testnet")
	.with_id("local_testnet")
	.with_chain_type(ChainType::Local)
	.with_genesis_config_preset_name(sp_genesis_builder::LOCAL_TESTNET_RUNTIME_PRESET)
	.with_protocol_id("bitai")
	.with_properties(bitai_properties())
	.with_boot_nodes(bootnodes_placeholder())
	.build())
}

/// bitAI Mainnet chain spec: Fair Launch genesis with 0 pre-mine and no sudo key.
///
/// Session keys for the initial Pi 5 validator are inscribed in the runtime
/// `mainnet` preset:
/// - Aura: `5DSLbBQPxFFyDKwKqwXQsd7egwtXGpyKKEihjf6demKVXg4L`
/// - GRANDPA: `5HnMw77M83Rwq3zoTfrggW8QCddGtCg5x3QsD5nUY3N7GTyb`
///
/// After genesis, any operator can register as a validator, call
/// `author_rotateKeys` + `session.setKeys`, and enter Aura/GRANDPA rotation
/// at the next 50-block session without founder intervention.
pub fn mainnet_chain_spec() -> Result<ChainSpec, String> {
	Ok(ChainSpec::builder(
		WASM_BINARY.ok_or_else(|| "Development wasm not available".to_string())?,
		None,
	)
	.with_name("bitAI Mainnet")
	.with_id("bitai_mainnet")
	.with_chain_type(ChainType::Live)
	.with_genesis_config_preset_name(MAINNET_RUNTIME_PRESET)
	.with_protocol_id("bitai")
	.with_properties(bitai_properties())
	.with_boot_nodes(mainnet_boot_nodes())
	.build())
}
