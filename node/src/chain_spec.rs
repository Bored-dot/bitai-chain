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

/// BOOTNODES — placeholder for the public bitAI seed / bootnode server.
///
/// Before the public network launch, enter the public server multiaddr here, e.g.:
///   `/ip4/<PUBLIC_SERVER_IP>/tcp/30333/p2p/<PEER_ID>`
///
/// The list is currently empty: local and development nodes connect manually (`--bootnodes`).
/// When the public server is ready, uncomment and fill in `mainnet_boot_nodes()`.
fn bootnodes_placeholder() -> Vec<sc_network::config::MultiaddrWithPeerId> {
	vec![
		// BOOTNODES: add the public bitAI server multiaddr here before mainnet launch.
		// Example:
		// "/ip4/<PUBLIC_SERVER_IP>/tcp/30333/p2p/<PEER_ID>"
		//     .parse()
		//     .expect("valid bootnode multiaddr"),
	]
}

/// Mainnet bootnodes. Keep in sync with `bootnodes_placeholder`.
fn mainnet_boot_nodes() -> Vec<sc_network::config::MultiaddrWithPeerId> {
	// =====================================================================
	// BOOTNODES (public server) — insert production multiaddr records here.
	// =====================================================================
	bootnodes_placeholder()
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

/// bitAI mainnet chain spec: Fair Launch genesis with 0 pre-mine and no sudo key.
pub fn mainnet_chain_spec() -> Result<ChainSpec, String> {
	Ok(ChainSpec::builder(
		WASM_BINARY.ok_or_else(|| "Development wasm not available".to_string())?,
		None,
	)
	.with_name("bitAI")
	.with_id("bitai")
	.with_chain_type(ChainType::Live)
	.with_genesis_config_preset_name(MAINNET_RUNTIME_PRESET)
	.with_protocol_id("bitai")
	.with_properties(bitai_properties())
	.with_boot_nodes(mainnet_boot_nodes())
	.build())
}
