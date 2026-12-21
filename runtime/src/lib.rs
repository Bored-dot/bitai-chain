#![cfg_attr(not(feature = "std"), no_std)]

#[cfg(feature = "std")]
include!(concat!(env!("OUT_DIR"), "/wasm_binary.rs"));

pub mod apis;
#[cfg(feature = "runtime-benchmarks")]
mod benchmarks;
pub mod configs;

extern crate alloc;
use alloc::vec::Vec;
use frame_support::weights::{constants::WEIGHT_REF_TIME_PER_SECOND, Weight};
use sp_runtime::{
	generic, impl_opaque_keys,
	traits::{BlakeTwo256, IdentifyAccount, Verify},
	MultiAddress, MultiSignature,
};
use sp_version::RuntimeVersion;

pub use frame_system::Call as SystemCall;
pub use pallet_balances::Call as BalancesCall;
pub use pallet_timestamp::Call as TimestampCall;
#[cfg(any(feature = "std", test))]
pub use sp_runtime::BuildStorage;

pub mod genesis_config_presets;

/// Opaque types. These are used by the CLI to instantiate machinery that don't need to know
/// the specifics of the runtime. They can then be made to be agnostic over specific formats
/// of data like extrinsics, allowing for them to continue syncing the network through upgrades
/// to even the core data structures.
pub mod opaque {
	use super::*;
	use sp_runtime::{
		generic,
		traits::{BlakeTwo256, Hash as HashT},
	};

	pub use sp_runtime::OpaqueExtrinsic as UncheckedExtrinsic;

	/// Opaque block header type.
	pub type Header = generic::Header<BlockNumber, BlakeTwo256>;
	/// Opaque block type.
	pub type Block = generic::Block<Header, UncheckedExtrinsic>;
	/// Opaque block identifier type.
	pub type BlockId = generic::BlockId<Block>;
	/// Opaque block hash type.
	pub type Hash = <BlakeTwo256 as HashT>::Output;
}

impl_opaque_keys! {
	pub struct SessionKeys {
		pub aura: Aura,
		pub grandpa: Grandpa,
	}
}

// To learn more about runtime versioning, see:
// https://docs.substrate.io/main-docs/build/upgrade#runtime-versioning
#[sp_version::runtime_version]
pub const VERSION: RuntimeVersion = RuntimeVersion {
	spec_name: alloc::borrow::Cow::Borrowed("bitai-runtime"),
	impl_name: alloc::borrow::Cow::Borrowed("bitai-runtime"),
	authoring_version: 1,
	// The version of the runtime specification. A full node will not attempt to use its native
	//   runtime in substitute for the on-chain Wasm runtime unless all of `spec_name`,
	//   `spec_version`, and `authoring_version` are the same between Wasm and native.
	// This value is set to 100 to notify Polkadot-JS App (https://polkadot.js.org/apps) to use
	//   the compatible custom types.
	spec_version: 104,
	impl_version: 1,
	apis: apis::RUNTIME_API_VERSIONS,
	transaction_version: 3,
	system_version: 1,
};

mod block_times {
	/// This determines the average expected block time that we are targeting. Blocks will be
	/// produced at a minimum duration defined by `SLOT_DURATION`. `SLOT_DURATION` is picked up by
	/// `pallet_timestamp` which is in turn picked up by `pallet_aura` to implement `fn
	/// slot_duration()`.
	///
	/// Change this to adjust the block time.
	pub const MILLI_SECS_PER_BLOCK: u64 = 12000;
	/// Architecture alias: 12 second target block time.
	pub const MILLISECS_PER_BLOCK: u64 = MILLI_SECS_PER_BLOCK;

	// NOTE: Currently it is not possible to change the slot duration after the chain has started.
	// Attempting to do so will brick block production.
	pub const SLOT_DURATION: u64 = MILLI_SECS_PER_BLOCK;
}
pub use block_times::*;

// Time is measured by number of blocks.
pub const MINUTES: BlockNumber = 60_000 / (MILLI_SECS_PER_BLOCK as BlockNumber);
pub const HOURS: BlockNumber = MINUTES * 60;
pub const DAYS: BlockNumber = HOURS * 24;

pub const BLOCK_HASH_COUNT: BlockNumber = 2400;

/// Maximum encoded block length: 512 KiB per 12-second block.
///
/// This is roughly 15× Bitcoin's throughput while keeping long-term chain
/// growth bounded so a Raspberry Pi 5 or entry-level laptop can store and
/// verify the chain on a small SSD.
pub const MAX_BLOCK_LENGTH: u32 = 512 * 1024;

/// Conservative maximum block weight (`MaximumBlockWeight`).
///
/// Two seconds of compute on a 12-second slot leaves ample headroom for
/// low-power CPUs to verify every block effortlessly. Proof size is capped
/// at [`MAX_BLOCK_LENGTH`] so state witnesses stay proportional to the block.
pub const MAXIMUM_BLOCK_WEIGHT: Weight =
	Weight::from_parts(2 * WEIGHT_REF_TIME_PER_SECOND, MAX_BLOCK_LENGTH as u64);

/// Network display name.
pub const NETWORK_NAME: &str = "bitAI";
/// Native token ticker.
pub const TOKEN_SYMBOL: &str = "BTAI";
/// Native token decimals. 1 BTAI = 10^12 Planck.
pub const TOKEN_DECIMALS: u8 = 12;

// Unit = the base number of indivisible units for balances (12 decimals).
pub const UNIT: Balance = 1_000_000_000_000;
pub const MILLI_UNIT: Balance = 1_000_000_000;
pub const MICRO_UNIT: Balance = 1_000_000;

/// Existential deposit.
pub const EXISTENTIAL_DEPOSIT: Balance = MILLI_UNIT;

/// Genesis launch message inscribed for block #0.
pub const GENESIS_MESSAGE: &str =
	"NYT 21/Dec/2026: Cancer Research Has Been Disrupted Under Trump — bitAI Fair Launch Genesis";

/// Hard cap on total BTAI issuance: 100,000,000 BTAI.
pub const MAX_SUPPLY: Balance = 100_000_000 * UNIT;

/// AI training round length. Rewards are settled every 50 blocks.
pub const BLOCKS_PER_ROUND: BlockNumber = 50;

/// Initial reward minted per AI round, before halvings.
pub const INITIAL_ROUND_REWARD: Balance = 100 * UNIT;

/// Round reward share for GPU miners.
pub const MINER_REWARD_PERCENT: u32 = 84;
/// Round reward share for validators.
pub const VALIDATOR_REWARD_PERCENT: u32 = 15;
/// Round reward share for the founder account.
pub const FOUNDER_REWARD_PERCENT: u32 = 1;

/// Initial miner reward per round: 84 BTAI.
pub const INITIAL_MINER_ROUND_REWARD: Balance = 84 * UNIT;
/// Initial validator reward per round: 15 BTAI.
pub const INITIAL_VALIDATOR_ROUND_REWARD: Balance = 15 * UNIT;
/// Initial founder reward per round: 1 BTAI.
pub const INITIAL_FOUNDER_ROUND_REWARD: Balance = 1 * UNIT;

/// Alias to 512-bit hash when used in the context of a transaction signature on the chain.
pub type Signature = MultiSignature;

/// Some way of identifying an account on the chain. We intentionally make it equivalent
/// to the public key of our transaction signing scheme.
pub type AccountId = <<Signature as Verify>::Signer as IdentifyAccount>::AccountId;

/// Mainnet founder account that receives the 1% round reward.
/// SS58: `5HW4bZgvQk5ZVBbyF5iXJgyiQoNqdLcQfL1HmeHu9LorE12p`
pub const FOUNDER_ACCOUNT: AccountId = AccountId::new([
	0xf0, 0x84, 0x1e, 0x36, 0xdc, 0x16, 0x7b, 0xdf, 0x5d, 0x11, 0x64, 0xa9, 0x70, 0x7a, 0x37, 0x6b,
	0x19, 0xf6, 0x3c, 0x87, 0x6e, 0x5a, 0xb6, 0x4f, 0xcc, 0xe3, 0x1c, 0xa7, 0x84, 0x95, 0x80, 0x17,
]);

/// Balance of an account.
pub type Balance = u128;

/// Index of a transaction in the chain.
pub type Nonce = u32;

/// A hash of some data used by the chain.
pub type Hash = sp_core::H256;

/// An index to a block.
pub type BlockNumber = u32;

/// The address format for describing accounts.
pub type Address = MultiAddress<AccountId, ()>;

/// Block header type as expected by this runtime.
pub type Header = generic::Header<BlockNumber, BlakeTwo256>;

/// Block type as expected by this runtime.
pub type Block = generic::Block<Header, UncheckedExtrinsic>;

/// A Block signed with a Justification
pub type SignedBlock = generic::SignedBlock<Block>;

/// BlockId type as expected by this runtime.
pub type BlockId = generic::BlockId<Block>;

/// The `TransactionExtension` to the basic transaction logic.
pub type TxExtension = (
	frame_system::AuthorizeCall<Runtime>,
	frame_system::CheckNonZeroSender<Runtime>,
	frame_system::CheckSpecVersion<Runtime>,
	frame_system::CheckTxVersion<Runtime>,
	frame_system::CheckGenesis<Runtime>,
	frame_system::CheckEra<Runtime>,
	frame_system::CheckNonce<Runtime>,
	frame_system::CheckWeight<Runtime>,
	pallet_transaction_payment::ChargeTransactionPayment<Runtime>,
	frame_metadata_hash_extension::CheckMetadataHash<Runtime>,
	frame_system::WeightReclaim<Runtime>,
);

/// Unchecked extrinsic type as expected by this runtime.
pub type UncheckedExtrinsic =
	generic::UncheckedExtrinsic<Address, RuntimeCall, Signature, TxExtension>;

/// The payload being signed in transactions.
pub type SignedPayload = generic::SignedPayload<RuntimeCall, TxExtension>;

/// Executive: handles dispatch to the various modules.
pub type Executive = frame_executive::Executive<
	Runtime,
	Block,
	frame_system::ChainContext<Runtime>,
	Runtime,
	AllPalletsWithSystem,
>;

// Create the runtime by composing the FRAME pallets that were previously configured.
#[frame_support::runtime]
mod runtime {
	#[runtime::runtime]
	#[runtime::derive(
		RuntimeCall,
		RuntimeEvent,
		RuntimeError,
		RuntimeOrigin,
		RuntimeFreezeReason,
		RuntimeHoldReason,
		RuntimeSlashReason,
		RuntimeLockId,
		RuntimeTask,
		RuntimeViewFunction
	)]
	pub struct Runtime;

	#[runtime::pallet_index(0)]
	pub type System = frame_system;

	#[runtime::pallet_index(1)]
	pub type Timestamp = pallet_timestamp;

	#[runtime::pallet_index(2)]
	pub type Aura = pallet_aura;

	#[runtime::pallet_index(3)]
	pub type Grandpa = pallet_grandpa;

	#[runtime::pallet_index(4)]
	pub type Balances = pallet_balances;

	#[runtime::pallet_index(5)]
	pub type TransactionPayment = pallet_transaction_payment;

	#[runtime::pallet_index(6)]
	pub type Sudo = pallet_sudo;

	/// Proof of Useful Work: AI rounds, DAA, Commit-Reveal and reward settlement.
	#[runtime::pallet_index(7)]
	pub type BitaiPouw = pallet_bitai_pouw;
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn architecture_constants_match_spec() {
		assert_eq!(MAX_BLOCK_LENGTH, 512 * 1024);
		assert_eq!(MILLI_SECS_PER_BLOCK, 12_000);
		assert_eq!(MILLISECS_PER_BLOCK, 12_000);
		assert_eq!(MAX_SUPPLY, 100_000_000 * UNIT);
		assert_eq!(MINER_REWARD_PERCENT, 84);
		assert_eq!(VALIDATOR_REWARD_PERCENT, 15);
		assert_eq!(FOUNDER_REWARD_PERCENT, 1);
		assert_eq!(
			MINER_REWARD_PERCENT + VALIDATOR_REWARD_PERCENT + FOUNDER_REWARD_PERCENT,
			100
		);
		assert_eq!(INITIAL_MINER_ROUND_REWARD, 84 * UNIT);
		assert_eq!(INITIAL_VALIDATOR_ROUND_REWARD, 15 * UNIT);
		assert_eq!(INITIAL_FOUNDER_ROUND_REWARD, 1 * UNIT);
		assert_eq!(BLOCKS_PER_ROUND, 50);
		assert_eq!(TOKEN_SYMBOL, "BTAI");
		assert_eq!(TOKEN_DECIMALS, 12);
		assert_eq!(
			GENESIS_MESSAGE,
			"NYT 21/Dec/2026: Cancer Research Has Been Disrupted Under Trump — bitAI Fair Launch Genesis"
		);
	}

	#[test]
	fn mainnet_genesis_is_fair_launch_without_sudo() {
		let preset = genesis_config_presets::mainnet_config_genesis();
		assert!(preset.get("sudo").is_some());
		assert_eq!(preset["sudo"]["key"], serde_json::Value::Null);
		assert_eq!(preset["balances"]["balances"], serde_json::json!([]));
		assert_eq!(preset["aura"]["authorities"].as_array().map(|v| v.len()), Some(1));
		assert_eq!(preset["grandpa"]["authorities"].as_array().map(|v| v.len()), Some(1));
	}

	#[test]
	fn founder_account_matches_mainnet_ss58() {
		use sp_core::crypto::Ss58Codec;
		let decoded = AccountId::from_ss58check("5HW4bZgvQk5ZVBbyF5iXJgyiQoNqdLcQfL1HmeHu9LorE12p")
			.expect("mainnet founder SS58");
		assert_eq!(FOUNDER_ACCOUNT, decoded);
	}
}
