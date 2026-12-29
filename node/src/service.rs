//! Service and ServiceFactory implementation. Specialized wrapper over substrate service.

use futures::FutureExt;
use sc_client_api::{Backend, BlockBackend, HeaderBackend};
use sc_consensus_aura::{ImportQueueParams, SlotProportion, StartAuraParams};
use sc_consensus_grandpa::{GrandpaApi, GrandpaPruningFilter, SharedVoterState};
use sp_api::ProvideRuntimeApi;
use sc_service::{
	error::Error as ServiceError, ChainType, Configuration, PruningMode, TaskManager, WarpSyncConfig,
};
use sc_telemetry::{Telemetry, TelemetryWorker};
use sc_transaction_pool_api::OffchainTransactionPoolFactory;
use solochain_template_runtime::{self, apis::RuntimeApi, opaque::Block};
use sp_consensus_aura::sr25519::AuthorityPair as AuraPair;
use std::{sync::Arc, time::Duration};

pub(crate) type FullClient = sc_service::TFullClient<
	Block,
	RuntimeApi,
	sc_executor::WasmExecutor<sp_io::SubstrateHostFunctions>,
>;
type FullBackend = sc_service::TFullBackend<Block>;
type FullSelectChain = sc_consensus::LongestChain<FullBackend, Block>;

/// The minimum period of blocks on which justifications will be
/// imported and generated.
const GRANDPA_JUSTIFICATION_PERIOD: u32 = 512;

/// Default state-pruning window for lightweight verifying full nodes.
const DEFAULT_STATE_PRUNING: u32 = crate::command::DEFAULT_STATE_PRUNING;

fn pruning_is_archive(config: &Configuration) -> bool {
	config.state_pruning.as_ref().map(|mode| mode.is_archive()).unwrap_or(false)
}

fn live_chain(config: &Configuration) -> bool {
	matches!(config.chain_spec.chain_type(), ChainType::Live | ChainType::Custom(_))
}

/// Write the embedded v2.2.1 runtime blobs into `dir`.
///
/// Substrate applies an override only when the blob `spec_version` matches the
/// on-chain runtime. Mainnet is still spec 106, so the live-compat blob is
/// required for existing databases. The canonical 111 blob is kept for a later
/// on-chain runtime.
pub fn write_embedded_wasm_overrides(dir: &std::path::Path) -> bool {
	if std::fs::create_dir_all(dir).is_err() {
		return false;
	}
	let mut wrote = false;
	if let Some(wasm) = solochain_template_runtime::WASM_BINARY {
		wrote |= std::fs::write(dir.join("bitai-runtime.wasm"), wasm).is_ok();
	}
	if let Some(wasm) = solochain_template_runtime::WASM_BINARY_LIVE_COMPAT {
		wrote |= std::fs::write(dir.join("bitai-runtime-live.wasm"), wasm).is_ok();
	}
	wrote
}

/// Write the embedded v2.2.1 runtime into a local overrides directory.
///
/// Full nodes then execute this WASM against the existing chain database without
/// requiring a manual `--wasm-runtime-overrides` / `--wasm-override` flag.
pub fn apply_embedded_wasm_override(config: &mut Configuration) {
	if config.wasm_runtime_overrides.is_some() {
		return;
	}
	let override_dir = config.base_path.path().join("wasm-overrides");
	if write_embedded_wasm_overrides(&override_dir) {
		config.wasm_runtime_overrides = Some(override_dir);
	}
}

/// Fill in lightweight defaults that keep a full verifying node affordable.
///
/// Full nodes verify every block locally. No stake or permission is required.
fn apply_lightweight_service_defaults(config: &mut Configuration) {
	if config.state_pruning.is_none() {
		config.state_pruning = Some(PruningMode::blocks_pruning(DEFAULT_STATE_PRUNING));
	}

	let user_set_sync = crate::command::user_passed_cli_flag("--sync");
	if live_chain(config)
		&& !pruning_is_archive(config)
		&& !user_set_sync
		&& matches!(config.network.sync_mode, sc_network::config::SyncMode::Full)
	{
		config.network.sync_mode = sc_network::config::SyncMode::Warp;
	}
}

fn sync_mode_label(config: &Configuration) -> &'static str {
	match config.network.sync_mode {
		sc_network::config::SyncMode::Full => "full",
		sc_network::config::SyncMode::Warp => "warp",
		sc_network::config::SyncMode::LightState { skip_proofs: false } => "fast",
		sc_network::config::SyncMode::LightState { skip_proofs: true } => "fast-unsafe",
	}
}

fn pruning_label(config: &Configuration) -> String {
	match &config.state_pruning {
		Some(PruningMode::ArchiveAll) => "archive".into(),
		Some(PruningMode::ArchiveCanonical) => "archive-canonical".into(),
		Some(PruningMode::Constrained(constraints)) => constraints
			.max_blocks
			.map(|n| n.to_string())
			.unwrap_or_else(|| DEFAULT_STATE_PRUNING.to_string()),
		None => DEFAULT_STATE_PRUNING.to_string(),
	}
}

pub type Service = sc_service::PartialComponents<
	FullClient,
	FullBackend,
	FullSelectChain,
	sc_consensus::DefaultImportQueue<Block>,
	sc_transaction_pool::TransactionPoolHandle<Block>,
	(
		sc_consensus_grandpa::GrandpaBlockImport<FullBackend, Block, FullClient, FullSelectChain>,
		sc_consensus_grandpa::LinkHalf<Block, FullClient, FullSelectChain>,
		Option<Telemetry>,
	),
>;

pub fn new_partial(config: &Configuration) -> Result<Service, ServiceError> {
	let telemetry = config
		.telemetry_endpoints
		.clone()
		.filter(|x| !x.is_empty())
		.map(|endpoints| -> Result<_, sc_telemetry::Error> {
			let worker = TelemetryWorker::new(16)?;
			let telemetry = worker.handle().new_telemetry(endpoints);
			Ok((worker, telemetry))
		})
		.transpose()?;

	let executor = sc_service::new_wasm_executor::<sp_io::SubstrateHostFunctions>(&config.executor);

	let (client, backend, keystore_container, task_manager) =
		sc_service::new_full_parts::<Block, RuntimeApi, _>(
			config,
			telemetry.as_ref().map(|(_, telemetry)| telemetry.handle()),
			executor,
			vec![Arc::new(GrandpaPruningFilter)],
		)?;
	let client = Arc::new(client);

	let telemetry = telemetry.map(|(worker, telemetry)| {
		task_manager.spawn_handle().spawn("telemetry", None, worker.run());
		telemetry
	});

	let select_chain = sc_consensus::LongestChain::new(backend.clone());

	let best_hash = client.info().best_hash;
	let grandpa_authorities = client
		.runtime_api()
		.grandpa_authorities(best_hash)
		.map_err(|err| ServiceError::Other(format!("Unable to read GRANDPA authorities: {err}")))?;
	if grandpa_authorities.is_empty() {
		return Err(ServiceError::Other(
			"Genesis GRANDPA authority set is empty. Insert production validator session keys \
			 into the chain spec before starting this network."
				.into(),
		));
	}

	let transaction_pool = sc_transaction_pool::Builder::new(
		task_manager.spawn_essential_handle(),
		client.clone(),
		config.role.is_authority().into(),
	)
	.with_options(config.transaction_pool.clone())
	.with_prometheus(config.prometheus_registry())
	.build();

	let (grandpa_block_import, grandpa_link) = sc_consensus_grandpa::block_import(
		client.clone(),
		GRANDPA_JUSTIFICATION_PERIOD,
		&client,
		select_chain.clone(),
		telemetry.as_ref().map(|x| x.handle()),
	)?;

	let cidp_client = client.clone();
	let import_queue =
		sc_consensus_aura::import_queue::<AuraPair, _, _, _, _, _>(ImportQueueParams {
			block_import: grandpa_block_import.clone(),
			justification_import: Some(Box::new(grandpa_block_import.clone())),
			client: client.clone(),
			create_inherent_data_providers: move |parent_hash, _| {
				let cidp_client = cidp_client.clone();
				async move {
					let slot_duration = sc_consensus_aura::standalone::slot_duration_at(
						&*cidp_client,
						parent_hash,
					)?;
					let timestamp = sp_timestamp::InherentDataProvider::from_system_time();

					let slot =
						sp_consensus_aura::inherents::InherentDataProvider::from_timestamp_and_slot_duration(
							*timestamp,
							slot_duration,
						);

					Ok((slot, timestamp))
				}
			},
			spawner: &task_manager.spawn_essential_handle(),
			registry: config.prometheus_registry(),
			check_for_equivocation: Default::default(),
			telemetry: telemetry.as_ref().map(|x| x.handle()),
			compatibility_mode: Default::default(),
		})?;

	Ok(sc_service::PartialComponents {
		client,
		backend,
		task_manager,
		import_queue,
		keystore_container,
		select_chain,
		transaction_pool,
		other: (grandpa_block_import, grandpa_link, telemetry),
	})
}

fn network_mode_label(chain_type: sc_service::ChainType) -> String {
	match chain_type {
		sc_service::ChainType::Development => "Development".into(),
		sc_service::ChainType::Local => "Local".into(),
		sc_service::ChainType::Live => "Mainnet".into(),
		sc_service::ChainType::Custom(name) => name,
	}
}

fn rpc_listen_summary(config: &Configuration) -> String {
	if let Some(endpoints) = config.rpc.addr.as_ref() {
		let required: Vec<String> = endpoints
			.iter()
			.filter(|endpoint| !endpoint.is_optional)
			.map(|endpoint| endpoint.listen_addr.to_string())
			.collect();
		if !required.is_empty() {
			return required.join(", ");
		}
		let all: Vec<String> =
			endpoints.iter().map(|endpoint| endpoint.listen_addr.to_string()).collect();
		if !all.is_empty() {
			return all.join(", ");
		}
	}
	format!("127.0.0.1:{}", config.rpc.port)
}

fn p2p_listen_summary(config: &Configuration) -> String {
	if config.network.listen_addresses.is_empty() {
		return "/ip4/0.0.0.0/tcp/30333".into();
	}
	config
		.network
		.listen_addresses
		.iter()
		.map(|addr| addr.to_string())
		.collect::<Vec<_>>()
		.join(", ")
}

/// Print chain name, network mode, and active P2P/RPC ports on launch.
fn print_startup_banner(config: &Configuration) {
	let chain = config.chain_spec.name();
	let mode = network_mode_label(config.chain_spec.chain_type());
	let role = if config.role.is_authority() { "Validator / Authority" } else { "Full Node" };
	println!("bitAI (BTAI)");
	println!("  Chain         {chain}");
	println!("  Network mode  {mode}");
	println!("  Role          {role}");
	println!("  Sync          {}", sync_mode_label(config));
	println!("  State pruning {}", pruning_label(config));
	if !config.role.is_authority() {
		println!("  Verify        Full verification, no stake required");
	}
	println!("  RPC           {}", rpc_listen_summary(config));
	println!("  P2P           {}", p2p_listen_summary(config));
	println!();
}

/// Builds a new service for a full client.
pub fn new_full<
	N: sc_network::NetworkBackend<Block, <Block as sp_runtime::traits::Block>::Hash>,
>(
	mut config: Configuration,
) -> Result<TaskManager, ServiceError> {
	apply_lightweight_service_defaults(&mut config);
	apply_embedded_wasm_override(&mut config);
	print_startup_banner(&config);
	let sc_service::PartialComponents {
		client,
		backend,
		mut task_manager,
		import_queue,
		keystore_container,
		select_chain,
		transaction_pool,
		other: (block_import, grandpa_link, mut telemetry),
	} = new_partial(&config)?;

	let mut net_config = sc_network::config::FullNetworkConfiguration::<
		Block,
		<Block as sp_runtime::traits::Block>::Hash,
		N,
	>::new(&config.network, config.prometheus_registry().cloned());
	let metrics = N::register_notification_metrics(config.prometheus_registry());

	let peer_store_handle = net_config.peer_store_handle();
	let grandpa_protocol_name = sc_consensus_grandpa::protocol_standard_name(
		&client.block_hash(0).ok().flatten().expect("Genesis block exists; qed"),
		&config.chain_spec,
	);
	let (grandpa_protocol_config, grandpa_notification_service) =
		sc_consensus_grandpa::grandpa_peers_set_config::<_, N>(
			grandpa_protocol_name.clone(),
			metrics.clone(),
			peer_store_handle,
		);
	net_config.add_notification_protocol(grandpa_protocol_config);

	let warp_sync = Arc::new(sc_consensus_grandpa::warp_proof::NetworkProvider::new(
		backend.clone(),
		grandpa_link.shared_authority_set().clone(),
		Vec::default(),
	));

	let (network, system_rpc_tx, tx_handler_controller, sync_service, _bitswap_handle) =
		sc_service::build_network(sc_service::BuildNetworkParams {
			config: &config,
			net_config,
			client: client.clone(),
			transaction_pool: transaction_pool.clone(),
			spawn_handle: task_manager.spawn_handle(),
			spawn_essential_handle: task_manager.spawn_essential_handle(),
			import_queue,
			block_announce_validator_builder: None,
			warp_sync_config: Some(WarpSyncConfig::WithProvider(warp_sync)),
			block_relay: None,
			metrics,
			gap_sync_body_policy: None,
		})?;

	if config.offchain_worker.enabled {
		let offchain_workers =
			sc_offchain::OffchainWorkers::new(sc_offchain::OffchainWorkerOptions {
				runtime_api_provider: client.clone(),
				is_validator: config.role.is_authority(),
				keystore: Some(keystore_container.keystore()),
				offchain_db: backend.offchain_storage(),
				transaction_pool: Some(OffchainTransactionPoolFactory::new(
					transaction_pool.clone(),
				)),
				network_provider: Arc::new(network.clone()),
				enable_http_requests: true,
				custom_extensions: |_| vec![],
			})?;
		task_manager.spawn_handle().spawn(
			"offchain-workers-runner",
			"offchain-worker",
			offchain_workers.run(client.clone(), task_manager.spawn_handle()).boxed(),
		);
	}

	let role = config.role;
	let force_authoring = config.force_authoring;
	let backoff_authoring_blocks: Option<()> = None;
	let name = config.network.node_name.clone();
	let enable_grandpa = !config.disable_grandpa;
	let prometheus_registry = config.prometheus_registry().cloned();

	let rpc_extensions_builder = {
		let client = client.clone();
		let pool = transaction_pool.clone();

		Box::new(move |_| {
			let deps = crate::rpc::FullDeps { client: client.clone(), pool: pool.clone() };
			crate::rpc::create_full(deps).map_err(Into::into)
		})
	};

	let _rpc_handlers = sc_service::spawn_tasks(sc_service::SpawnTasksParams {
		network: Arc::new(network.clone()),
		client: client.clone(),
		keystore: keystore_container.keystore(),
		task_manager: &mut task_manager,
		transaction_pool: transaction_pool.clone(),
		rpc_builder: rpc_extensions_builder,
		backend,
		system_rpc_tx,
		tx_handler_controller,
		sync_service: sync_service.clone(),
		config,
		telemetry: telemetry.as_mut(),
		tracing_execute_block: None,
	})?;

	if role.is_authority() {
		let proposer_factory = sc_basic_authorship::ProposerFactory::new(
			task_manager.spawn_handle(),
			client.clone(),
			transaction_pool.clone(),
			prometheus_registry.as_ref(),
			telemetry.as_ref().map(|x| x.handle()),
		);

		let slot_duration = sc_consensus_aura::slot_duration(&*client)?;

		let aura = sc_consensus_aura::start_aura::<AuraPair, _, _, _, _, _, _, _, _, _, _>(
			StartAuraParams {
				slot_duration,
				client,
				select_chain,
				block_import,
				proposer_factory,
				create_inherent_data_providers: move |_, ()| async move {
					let timestamp = sp_timestamp::InherentDataProvider::from_system_time();

					let slot =
						sp_consensus_aura::inherents::InherentDataProvider::from_timestamp_and_slot_duration(
							*timestamp,
							slot_duration,
						);

					Ok((slot, timestamp))
				},
				force_authoring,
				backoff_authoring_blocks,
				keystore: keystore_container.keystore(),
				sync_oracle: sync_service.clone(),
				justification_sync_link: sync_service.clone(),
				block_proposal_slot_portion: SlotProportion::new(2f32 / 3f32),
				max_block_proposal_slot_portion: None,
				telemetry: telemetry.as_ref().map(|x| x.handle()),
				compatibility_mode: Default::default(),
			},
		)?;

		// the AURA authoring task is considered essential, i.e. if it
		// fails we take down the service with it.
		task_manager
			.spawn_essential_handle()
			.spawn_blocking("aura", Some("block-authoring"), aura);
	}

	if enable_grandpa {
		// if the node isn't actively participating in consensus then it doesn't
		// need a keystore, regardless of which protocol we use below.
		let keystore = if role.is_authority() { Some(keystore_container.keystore()) } else { None };

		let grandpa_config = sc_consensus_grandpa::Config {
			// FIXME #1578 make this available through chainspec
			gossip_duration: Duration::from_millis(333),
			justification_generation_period: GRANDPA_JUSTIFICATION_PERIOD,
			name: Some(name),
			observer_enabled: false,
			keystore,
			local_role: role,
			telemetry: telemetry.as_ref().map(|x| x.handle()),
			protocol_name: grandpa_protocol_name,
		};

		// start the full GRANDPA voter
		// NOTE: non-authorities could run the GRANDPA observer protocol, but at
		// this point the full voter should provide better guarantees of block
		// and vote data availability than the observer. The observer has not
		// been tested extensively yet and having most nodes in a network run it
		// could lead to finality stalls.
		let grandpa_config = sc_consensus_grandpa::GrandpaParams {
			config: grandpa_config,
			link: grandpa_link,
			network,
			sync: Arc::new(sync_service),
			notification_service: grandpa_notification_service,
			voting_rule: sc_consensus_grandpa::VotingRulesBuilder::default().build(),
			prometheus_registry,
			shared_voter_state: SharedVoterState::empty(),
			telemetry: telemetry.as_ref().map(|x| x.handle()),
			offchain_tx_pool_factory: OffchainTransactionPoolFactory::new(transaction_pool),
		};

		// the GRANDPA voter task is considered infallible, i.e.
		// if it fails we take down the service with it.
		task_manager.spawn_essential_handle().spawn_blocking(
			"grandpa-voter",
			None,
			sc_consensus_grandpa::run_grandpa_voter(grandpa_config)?,
		);
	}

	Ok(task_manager)
}
