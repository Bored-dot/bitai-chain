use crate::{
	benchmarking::{inherent_benchmark_data, RemarkBuilder, TransferKeepAliveBuilder},
	chain_spec,
	cli::{Cli, Subcommand},
	service,
};
use frame_benchmarking_cli::{BenchmarkCmd, ExtrinsicFactory, SUBSTRATE_REFERENCE_HARDWARE};
use sc_cli::{DatabasePruningMode, SubstrateCli, SyncMode};
use sc_service::PartialComponents;
use solochain_template_runtime::{Block, EXISTENTIAL_DEPOSIT};
use sp_keyring::Sr25519Keyring;

/// Default state-pruning window for lightweight full nodes (`--state-pruning 256`).
pub(crate) const DEFAULT_STATE_PRUNING: u32 = 256;

/// Return true when the operator passed `flag` or `flag=value` on the command line.
pub(crate) fn user_passed_cli_flag(flag: &str) -> bool {
	std::env::args().any(|arg| arg == flag || arg.starts_with(&format!("{flag}=")))
}

fn pruning_flag_passed() -> bool {
	user_passed_cli_flag("--state-pruning") || user_passed_cli_flag("--pruning")
}

fn pruning_is_archive(mode: Option<DatabasePruningMode>) -> bool {
	matches!(
		mode,
		Some(DatabasePruningMode::Archive | DatabasePruningMode::ArchiveCanonical)
	)
}

fn is_live_sync_target(cli: &Cli) -> bool {
	if cli.run.shared_params.is_dev() {
		return false;
	}
	!matches!(cli.run.shared_params.chain.as_deref(), Some("dev" | "local"))
}

/// Apply lightweight defaults so a verifying full node stays cheap to run.
///
/// - `--state-pruning 256` unless the operator set pruning explicitly
/// - `--sync warp` on live networks unless the operator set `--sync` or archive pruning
///
/// `--pruning archive` remains available for a full archive node; warp sync is
/// skipped in that case because archive databases require full sync.
fn apply_lightweight_node_defaults(cli: &mut Cli) {
	if cli.subcommand.is_some() {
		return;
	}

	if !pruning_flag_passed() {
		cli.run.import_params.pruning_params.state_pruning =
			Some(DatabasePruningMode::Custom(DEFAULT_STATE_PRUNING));
	}

	let archive = pruning_is_archive(cli.run.import_params.pruning_params.state_pruning);
	if is_live_sync_target(cli) && !archive && !user_passed_cli_flag("--sync") {
		cli.run.network_params.sync = SyncMode::Warp;
	}

	// `--dev` already allows first-run node-key generation. Local testnets use
	// `--alice` / `--bob` without `--dev`, and Substrate otherwise refuses to
	// create `secret_ed25519` for an authority. Keep mainnet validators on the
	// explicit `--unsafe-force-node-key-generation` / `--node-key-file` path.
	if is_local_or_dev_chain(cli)
		&& cli.run.network_params.node_key_params.node_key.is_none()
		&& cli.run.network_params.node_key_params.node_key_file.is_none()
	{
		cli.run.network_params.node_key_params.unsafe_force_node_key_generation = true;
	}

	// v2.1 nodes execute the embedded runtime against the existing chain DB.
	// Operators do not need to pass `--wasm-runtime-overrides` themselves.
	if cli.run.import_params.wasm_runtime_overrides.is_none() {
		let override_dir = std::env::temp_dir().join("bitai-wasm-overrides");
		if service::write_embedded_wasm_overrides(&override_dir) {
			cli.run.import_params.wasm_runtime_overrides = Some(override_dir);
		}
	}
}

fn is_local_or_dev_chain(cli: &Cli) -> bool {
	cli.run.shared_params.is_dev()
		|| matches!(cli.run.shared_params.chain.as_deref(), Some("dev" | "local"))
}

impl SubstrateCli for Cli {
	fn impl_name() -> String {
		"bitAI (BTAI) Layer-1 Node".into()
	}

	fn impl_version() -> String {
		env!("SUBSTRATE_CLI_IMPL_VERSION").into()
	}

	fn description() -> String {
		env!("CARGO_PKG_DESCRIPTION").into()
	}

	fn author() -> String {
		env!("CARGO_PKG_AUTHORS").into()
	}

	fn support_url() -> String {
		"support.anonymous.an".into()
	}

	fn copyright_start_year() -> i32 {
		2017
	}

	fn load_spec(&self, id: &str) -> Result<Box<dyn sc_service::ChainSpec>, String> {
		Ok(match id {
			"dev" => Box::new(chain_spec::development_chain_spec()?),
			"local" => Box::new(chain_spec::local_chain_spec()?),
			"" | "bitai" | "mainnet" => Box::new(chain_spec::mainnet_chain_spec()?),
			path => {
				Box::new(chain_spec::ChainSpec::from_json_file(std::path::PathBuf::from(path))?)
			},
		})
	}
}

/// Parse and run command line arguments
pub fn run() -> sc_cli::Result<()> {
	let mut cli = Cli::from_args();
	apply_lightweight_node_defaults(&mut cli);

	match &cli.subcommand {
		Some(Subcommand::Key(cmd)) => cmd.run(&cli),
		Some(Subcommand::CheckBlock(cmd)) => {
			let runner = cli.create_runner(cmd)?;
			runner.async_run(|config| {
				let PartialComponents { client, task_manager, import_queue, .. } =
					service::new_partial(&config)?;
				Ok((cmd.run(client, import_queue), task_manager))
			})
		},
		Some(Subcommand::ExportChainSpec(cmd)) => {
			let chain_spec = cli.load_spec(&cmd.chain)?;
			cmd.run(chain_spec)
		},
		Some(Subcommand::ExportBlocks(cmd)) => {
			let runner = cli.create_runner(cmd)?;
			runner.async_run(|config| {
				let PartialComponents { client, task_manager, .. } = service::new_partial(&config)?;
				Ok((cmd.run(client, config.database), task_manager))
			})
		},
		Some(Subcommand::ExportState(cmd)) => {
			let runner = cli.create_runner(cmd)?;
			runner.async_run(|config| {
				let PartialComponents { client, task_manager, .. } = service::new_partial(&config)?;
				Ok((cmd.run(client, config.chain_spec), task_manager))
			})
		},
		Some(Subcommand::ImportBlocks(cmd)) => {
			let runner = cli.create_runner(cmd)?;
			runner.async_run(|config| {
				let PartialComponents { client, task_manager, import_queue, .. } =
					service::new_partial(&config)?;
				Ok((cmd.run(client, import_queue), task_manager))
			})
		},
		Some(Subcommand::PurgeChain(cmd)) => {
			let runner = cli.create_runner(cmd)?;
			runner.sync_run(|config| cmd.run(config.database))
		},
		Some(Subcommand::Revert(cmd)) => {
			let runner = cli.create_runner(cmd)?;
			runner.async_run(|config| {
				let PartialComponents { client, task_manager, backend, .. } =
					service::new_partial(&config)?;
				let aux_revert = Box::new(|client, _, blocks| {
					sc_consensus_grandpa::revert(client, blocks)?;
					Ok(())
				});
				Ok((cmd.run(client, backend, Some(aux_revert)), task_manager))
			})
		},
		Some(Subcommand::Benchmark(cmd)) => {
			let runner = cli.create_runner(cmd)?;

			runner.sync_run(|config| {
				// This switch needs to be in the client, since the client decides
				// which sub-commands it wants to support.
				match cmd {
					BenchmarkCmd::Pallet(cmd) => {
						if !cfg!(feature = "runtime-benchmarks") {
							return Err(
								"Runtime benchmarking wasn't enabled when building the node. \
							You can enable it with `--features runtime-benchmarks`."
									.into(),
							);
						}

						cmd.run_with_spec::<sp_runtime::traits::HashingFor<Block>, ()>(Some(
							config.chain_spec,
						))
					},
					BenchmarkCmd::Block(cmd) => {
						let PartialComponents { client, .. } = service::new_partial(&config)?;
						cmd.run(client)
					},
					#[cfg(not(feature = "runtime-benchmarks"))]
					BenchmarkCmd::Storage(_) => Err(
						"Storage benchmarking can be enabled with `--features runtime-benchmarks`."
							.into(),
					),
					#[cfg(feature = "runtime-benchmarks")]
					BenchmarkCmd::Storage(cmd) => {
						let PartialComponents { client, backend, .. } =
							service::new_partial(&config)?;
						let db = backend.expose_db();
						let storage = backend.expose_storage();
						let shared_cache = backend.expose_shared_trie_cache();

						cmd.run(config, client, db, storage, shared_cache)
					},
					BenchmarkCmd::Overhead(cmd) => {
						let PartialComponents { client, .. } = service::new_partial(&config)?;
						let ext_builder = RemarkBuilder::new(client.clone());

						cmd.run(
							config.chain_spec.name().into(),
							client,
							inherent_benchmark_data()?,
							Vec::new(),
							&ext_builder,
							false,
						)
					},
					BenchmarkCmd::Extrinsic(cmd) => {
						let PartialComponents { client, .. } = service::new_partial(&config)?;
						// Register the *Remark* and *TKA* builders.
						let ext_factory = ExtrinsicFactory(vec![
							Box::new(RemarkBuilder::new(client.clone())),
							Box::new(TransferKeepAliveBuilder::new(
								client.clone(),
								Sr25519Keyring::Alice.to_account_id(),
								EXISTENTIAL_DEPOSIT,
							)),
						]);

						cmd.run(client, inherent_benchmark_data()?, Vec::new(), &ext_factory)
					},
					BenchmarkCmd::Machine(cmd) => {
						cmd.run(&config, SUBSTRATE_REFERENCE_HARDWARE.clone())
					},
				}
			})
		},
		Some(Subcommand::ChainInfo(cmd)) => {
			let runner = cli.create_runner(cmd)?;
			runner.sync_run(|config| cmd.run::<Block>(&config))
		},
		None => {
			let runner = cli.create_runner(&cli.run)?;
			runner.run_node_until_exit(|config| async move {
				match config.network.network_backend {
					sc_network::config::NetworkBackendType::Libp2p => service::new_full::<
						sc_network::NetworkWorker<
							solochain_template_runtime::opaque::Block,
							<solochain_template_runtime::opaque::Block as sp_runtime::traits::Block>::Hash,
						>,
					>(config)
					.map_err(sc_cli::Error::Service),
					sc_network::config::NetworkBackendType::Litep2p =>
						service::new_full::<sc_network::Litep2pNetworkBackend>(config)
							.map_err(sc_cli::Error::Service),
				}
			})
		},
	}
}
