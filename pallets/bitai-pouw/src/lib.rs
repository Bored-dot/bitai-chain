//! # bitAI Proof of Useful Work Pallet
//!
//! MVP runtime logic for AI training rounds:
//! - 50-block rounds with 100 BTAI initial reward split 84 / 15 / 1
//! - 100,000,000 BTAI hard cap, smooth halving, 100-block coinbase maturity
//! - Bootstrap without `MinerBond` for the first 10,000 blocks, then a staged mandatory bond + slashing
//! - Paid AI tasks (IPFS CID + VRAM tier + escrowed BTAI bounty) and a built-in fallback public task
//! - Commit-Reveal training proofs (Merkle root, loss, gradient)
//! - Validator verification via on-chain gradient cosine similarity
//! - Difficulty adjustment every 20 rounds (1,000 blocks)
//! - At most 4,096 miner slots per round
//! - Honeypot/Canary tasks that slash lazy validators
//! - Reporter `report_fraud` during coinbase maturity (50% reporter / 50% burn)
//! - Fair Launch: feeless successful `commit_proof` / `reveal_proof`; failed calls pay fees
//! - Fair Launch bootstrap: feeless successful `register_validator` / `verify_proof` /
//!   `verify_canary` during the first `BootstrapBlocks` so 0 BTAI validators can start
//! - Best-model IPFS CID published at the end of every round
//! - Permissionless Aura/GRANDPA block-producer rotation via `pallet_session::SessionManager`
//! - Safe-quorum anti-grinding rotation: 1 fallback authority below 4 producers, all 4–20,
//!   and a deterministic O(20) Fisher-Yates sample above 20
//! - Quorum hysteresis: enter multi-authority at 4 eligible producers, leave only below 3
//! - Session shuffle seeded from a historical block hash, not the last-block `parent_hash`

#![cfg_attr(not(feature = "std"), no_std)]
#![allow(clippy::clone_on_copy)]

extern crate alloc;

pub use pallet::*;
pub use pallet::JailReason;

#[cfg(test)]
mod mock;

#[cfg(test)]
mod tests;

#[cfg(feature = "runtime-benchmarks")]
mod benchmarking;
pub mod weights;
pub use weights::*;

use alloc::vec::Vec;
use codec::{Decode, DecodeWithMemTracking, Encode, MaxEncodedLen};
use frame_support::traits::{
    Currency, ExistenceRequirement, GetStorageVersion, Imbalance, LockIdentifier, LockableCurrency,
    ReservableCurrency, StorageVersion, WithdrawReasons,
};
use scale_info::TypeInfo;
use sp_runtime::{
    traits::{SaturatedConversion, Saturating, UniqueSaturatedFrom, UniqueSaturatedInto, Zero},
    Debug,
};

/// Lock identifier for newly minted coinbase rewards.
pub const COINBASE_LOCK_ID: LockIdentifier = *b"btaicbse";

/// Cosine-similarity is stored in parts-per-million. 995_000 == 0.995.
pub const SIMILARITY_SCALE: u32 = 1_000_000;

/// Maximum bytes stored in the immutable genesis timestamp proof.
pub const MAX_GENESIS_MESSAGE_LEN: u32 = 256;

/// Checks whether an operator has registered Aura/GRANDPA session keys.
pub trait SessionKeyOwner<AccountId> {
    /// Return `true` when `who` can be scheduled as a block producer.
    fn has_session_keys(who: &AccountId) -> bool;
}

impl<AccountId> SessionKeyOwner<AccountId> for () {
    fn has_session_keys(_who: &AccountId) -> bool {
        true
    }
}

/// Runtime bridge used to snapshot live Aura/GRANDPA keys and seed `pallet_session`.
pub trait ConsensusBridge<AccountId> {
    /// First live Aura authority mapped to an account, plus both consensus keys.
    fn snapshot_live_authorities() -> Option<(AccountId, [u8; 32], [u8; 32])>;
    /// Populate empty session storage so the fallback authority keeps producing.
    fn seed_session_if_empty(account: &AccountId, aura: [u8; 32], grandpa: [u8; 32], session_index: u32);
    /// Current `pallet_session` index.
    fn current_session_index() -> u32;
    /// Resolve the controller account that owns an Aura session key.
    fn account_for_aura_key(_aura: [u8; 32]) -> Option<AccountId> {
        None
    }
}

impl<AccountId> ConsensusBridge<AccountId> for () {
    fn snapshot_live_authorities() -> Option<(AccountId, [u8; 32], [u8; 32])> {
        None
    }
    fn seed_session_if_empty(
        _account: &AccountId,
        _aura: [u8; 32],
        _grandpa: [u8; 32],
        _session_index: u32,
    ) {
    }
    fn current_session_index() -> u32 {
        0
    }
}

/// Satoshi-style NYT genesis timestamp proof inscribed at Fair Launch.
pub const DEFAULT_GENESIS_MESSAGE: &[u8] =
    "NYT 22/Dec/2026: U.S. Seizes Second Oil Tanker Off Venezuela".as_bytes();

/// Pallet storage layout version. v4 is the v2.1 upgrade: exact 64-element
/// proofs, quorum slashing, frozen round tasks, and the excess-bond refund.
/// v5 is the v2.2 upgrade: fallback Aura/GRANDPA capture, producer bonds, and
/// safe-quorum session rotation.
/// v6 is the v2.2.1 upgrade: eligible-producer index, 100-block unbonding,
/// KeyOwner fallback resolution, and equivocation exclusion.
/// v7 is the v2.2.2 upgrade: clear downtime jails so proof validators resume
/// after a PC shutdown, power loss, network drop, or crash.
pub const STORAGE_VERSION: StorageVersion = StorageVersion::new(7);

/// Storage version written by the v2.2.1 runtime.
pub const STORAGE_VERSION_V221: StorageVersion = StorageVersion::new(6);

/// Maximum `JailedValidators` entries cleared in one v2.2.2 migration pass.
pub const MAX_JAIL_MIGRATION_BATCH: u32 = 4_096;

/// Minimum registered producers required before multi-authority sessions activate.
pub const MIN_MULTI_AUTHORITY_QUORUM: u32 = 4;

/// Eligible producers required to remain in multi-authority mode after it starts.
pub const MULTI_AUTHORITY_EXIT_QUORUM: u32 = 3;

/// Historical lookback used to seed the session shuffle.
pub const SESSION_SEED_LOOKBACK: u32 = 5;

/// Blocks a producer bond stays locked after `unregister_block_producer`.
pub const PRODUCER_UNBONDING_BLOCKS: u32 = 100;

/// Maximum active Aura/GRANDPA producers in one 50-block session.
pub const MAX_ACTIVE_BLOCK_PRODUCERS: u32 = 20;

/// Maximum registered block producers.
pub const MAX_REGISTERED_BLOCK_PRODUCERS: u32 = 4_096;

/// Sessions a producer bond stays locked after `unregister_block_producer`.
pub const PRODUCER_UNBONDING_SESSIONS: u32 = 2;

/// Consecutive rounds without `reveal_proof` after which an idle miner is evicted.
pub const INACTIVITY_EVICTION_ROUNDS: u32 = 10;

/// Active miner count at which the staged bond rises from 1 BTAI to 100 BTAI.
pub const MINER_BOND_TIER_MID_MINERS: u32 = 100;

/// Active miner count at which the staged bond rises from 100 BTAI to 1,000 BTAI.
pub const MINER_BOND_TIER_HIGH_MINERS: u32 = 2_048;

/// Independent validator rejections required before a reveal is marked invalid and slashed.
pub const PROOF_REJECT_QUORUM: u32 = 2;

/// Independent validator confirmations required before a fraud report can slash.
pub const FRAUD_CONFIRM_QUORUM: u32 = 2;

/// Upper bound on stored reject / fraud-confirm votes per miner per round.
pub const MAX_PROOF_VOTES: u32 = 256;

/// VRAM hardware class advertised by a miner or required by a task.
#[derive(
    Clone,
    Copy,
    Encode,
    Decode,
    DecodeWithMemTracking,
    Eq,
    PartialEq,
    Debug,
    TypeInfo,
    MaxEncodedLen,
)]
pub enum VramTier {
    /// 4–6 GB VRAM: small models and LoRA adapters.
    Tier1,
    /// 8–12 GB VRAM: medium models with quantization.
    Tier2,
    /// 16–24+ GB VRAM: large models.
    Tier3,
}

impl VramTier {
    /// Relative work multiplier used when scoring confirmed training.
    pub fn work_multiplier(self) -> u32 {
        match self {
            Self::Tier1 => 1,
            Self::Tier2 => 2,
            Self::Tier3 => 4,
        }
    }
}

/// Registered GPU miner.
#[derive(
    Clone, Encode, Decode, DecodeWithMemTracking, Eq, PartialEq, Debug, TypeInfo, MaxEncodedLen,
)]
pub struct MinerInfo<Balance> {
    pub tier: VramTier,
    pub bonded: Balance,
    pub active: bool,
}

/// Registered proof validator.
#[derive(
    Clone, Encode, Decode, DecodeWithMemTracking, Eq, PartialEq, Debug, TypeInfo, MaxEncodedLen,
)]
pub struct ValidatorInfo<Balance> {
    pub bonded: Balance,
    pub active: bool,
}

/// Live Aura/GRANDPA authority captured at the v2.2 upgrade.
#[derive(
    Clone, Encode, Decode, DecodeWithMemTracking, Eq, PartialEq, Debug, TypeInfo, MaxEncodedLen,
)]
pub struct FallbackAuthorityRecord<AccountId> {
    pub account: AccountId,
    pub aura: [u8; 32],
    pub grandpa: [u8; 32],
}

/// Registered Aura/GRANDPA block producer.
#[derive(
    Clone, Encode, Decode, DecodeWithMemTracking, Eq, PartialEq, Debug, TypeInfo, MaxEncodedLen,
)]
pub struct BlockProducerInfo<Balance> {
    pub bonded: Balance,
    pub active: bool,
}

/// AI training task published to miners.
#[derive(
    Clone, Encode, Decode, DecodeWithMemTracking, Eq, PartialEq, Debug, TypeInfo, MaxEncodedLen,
)]
#[scale_info(skip_type_params(MaxCidLen))]
pub struct TaskInfo<AccountId, Balance, MaxCidLen: frame_support::traits::Get<u32>> {
    pub owner: Option<AccountId>,
    pub model_cid: frame_support::BoundedVec<u8, MaxCidLen>,
    pub data_cid: frame_support::BoundedVec<u8, MaxCidLen>,
    pub tier: VramTier,
    pub paid: bool,
    pub active: bool,
    /// Original bounty escrowed from the submitter.
    pub bounty: Balance,
    /// Bounty still reserved for unpaid epochs or a later refund.
    pub remaining_bounty: Balance,
    /// Requested training rounds for this paid task.
    pub epochs: u32,
    /// Training rounds still assigned to this task.
    pub remaining_epochs: u32,
}

/// Hidden proof submitted in the commit phase.
#[derive(
    Clone, Encode, Decode, DecodeWithMemTracking, Eq, PartialEq, Debug, TypeInfo, MaxEncodedLen,
)]
pub struct CommitRecord<Hash, BlockNumber> {
    pub commitment: Hash,
    pub block: BlockNumber,
}

/// Opened training proof.
#[derive(
    Clone, Encode, Decode, DecodeWithMemTracking, Eq, PartialEq, Debug, TypeInfo, MaxEncodedLen,
)]
#[scale_info(skip_type_params(MaxGradientLen, MaxCidLen))]
pub struct RevealRecord<
    Hash,
    MaxGradientLen: frame_support::traits::Get<u32>,
    MaxCidLen: frame_support::traits::Get<u32>,
> {
    pub merkle_root: Hash,
    pub loss_before: u64,
    pub loss_after: u64,
    pub gradient: frame_support::BoundedVec<i32, MaxGradientLen>,
    pub iterations: u64,
    pub work: u128,
    pub verified: bool,
    pub valid: bool,
    pub model_cid: frame_support::BoundedVec<u8, MaxCidLen>,
}

/// Coinbase output waiting for maturity.
#[derive(
    Clone, Encode, Decode, DecodeWithMemTracking, Eq, PartialEq, Debug, TypeInfo, MaxEncodedLen,
)]
pub struct ImmatureOutput<AccountId, Balance> {
    pub who: AccountId,
    pub amount: Balance,
}

/// Random invalid honeypot proof used to catch lazy validators.
#[derive(
    Clone, Encode, Decode, DecodeWithMemTracking, Eq, PartialEq, Debug, TypeInfo, MaxEncodedLen,
)]
#[scale_info(skip_type_params(MaxGradientLen))]
pub struct CanaryChallenge<Hash, MaxGradientLen: frame_support::traits::Get<u32>> {
    pub merkle_root: Hash,
    pub loss_before: u64,
    pub loss_after: u64,
    pub gradient: frame_support::BoundedVec<i32, MaxGradientLen>,
    pub active: bool,
}

/// Pending fraud claim waiting for an independent validator quorum.
#[derive(
    Clone, Encode, Decode, DecodeWithMemTracking, Eq, PartialEq, Debug, TypeInfo, MaxEncodedLen,
)]
#[scale_info(skip_type_params(MaxGradientLen))]
pub struct FraudClaim<AccountId, MaxGradientLen: frame_support::traits::Get<u32>> {
    pub reporter: AccountId,
    pub gradient: frame_support::BoundedVec<i32, MaxGradientLen>,
}

#[frame_support::pallet]
pub mod pallet {
    use super::*;
    use alloc::vec;
    use frame_support::{
        dispatch::{DispatchErrorWithPostInfo, DispatchResultWithPostInfo, PostDispatchInfo},
        pallet_prelude::*,
    };
    use frame_system::pallet_prelude::*;
    use sp_runtime::traits::Hash;

    pub type BalanceOf<T> =
        <<T as Config>::Currency as Currency<<T as frame_system::Config>::AccountId>>::Balance;
    pub type Cid<T> = BoundedVec<u8, <T as Config>::MaxCidLen>;
    pub type Gradient<T> = BoundedVec<i32, <T as Config>::MaxGradientLen>;
    pub type RevealOf<T> = RevealRecord<
        <T as frame_system::Config>::Hash,
        <T as Config>::MaxGradientLen,
        <T as Config>::MaxCidLen,
    >;
    pub type CanaryOf<T> =
        CanaryChallenge<<T as frame_system::Config>::Hash, <T as Config>::MaxGradientLen>;

    #[pallet::pallet]
    #[pallet::storage_version(STORAGE_VERSION)]
    pub struct Pallet<T>(_);

    #[pallet::config]
    pub trait Config: frame_system::Config {
        /// The overarching runtime event type.
        #[allow(deprecated)]
        type RuntimeEvent: From<Event<Self>> + IsType<<Self as frame_system::Config>::RuntimeEvent>;

        /// Native currency used for rewards, bonds and slashing.
        type Currency: ReservableCurrency<Self::AccountId>
            + LockableCurrency<Self::AccountId, Moment = BlockNumberFor<Self>>;

        /// Account that receives the 1% founder share.
        #[pallet::constant]
        type FounderAccount: Get<Self::AccountId>;

        /// Hard cap on total issuance.
        #[pallet::constant]
        type MaxSupply: Get<BalanceOf<Self>>;

        /// Initial reward minted per AI round, before halvings.
        #[pallet::constant]
        type InitialRoundReward: Get<BalanceOf<Self>>;

        /// Length of one AI training round, in blocks.
        #[pallet::constant]
        type BlocksPerRound: Get<BlockNumberFor<Self>>;

        /// Newly minted rewards stay locked for this many blocks.
        #[pallet::constant]
        type CoinbaseMaturity: Get<BlockNumberFor<Self>>;

        /// Number of bootstrap blocks during which `MinerBond` is optional.
        #[pallet::constant]
        type BootstrapBlocks: Get<BlockNumberFor<Self>>;

        /// Top-tier miner bond after bootstrap (`1,000 * BTAI`). Lower stages are
        /// derived as `MinerBond / 1_000` (1 BTAI) and `100 *` that unit.
        #[pallet::constant]
        type MinerBond: Get<BalanceOf<Self>>;

        /// Mandatory validator bond after bootstrap (`10 * BTAI` on v2).
        #[pallet::constant]
        type ValidatorBond: Get<BalanceOf<Self>>;

        /// Mandatory block-producer bond (`500 * BTAI` on v2.2).
        #[pallet::constant]
        type BlockProducerBond: Get<BalanceOf<Self>>;

        /// Liveness slash applied to a full-session idle producer (`5 * BTAI`).
        #[pallet::constant]
        type ProducerLivenessSlash: Get<BalanceOf<Self>>;

        /// Minimum eligible producers required to leave the single fallback authority.
        #[pallet::constant]
        type MinMultiAuthorityQuorum: Get<u32>;

        /// Maximum producers selected for one 50-block session.
        #[pallet::constant]
        type MaxActiveBlockProducers: Get<u32>;

        /// Maximum registered block producers.
        #[pallet::constant]
        type MaxRegisteredBlockProducers: Get<u32>;

        /// Sessions a producer bond remains locked after unregistration.
        #[pallet::constant]
        type ProducerUnbondingSessions: Get<u32>;

        /// Blocks a producer bond remains locked after unregistration.
        #[pallet::constant]
        type ProducerUnbondingBlocks: Get<BlockNumberFor<Self>>;

        /// Eligible producers required to stay in multi-authority mode after activation.
        #[pallet::constant]
        type MultiAuthorityExitQuorum: Get<u32>;

        /// Smooth-halving period measured in rounds.
        #[pallet::constant]
        type HalvingIntervalRounds: Get<u64>;

        /// Maximum active miner slots (`4,096` on v2).
        #[pallet::constant]
        type MaxMinerSlots: Get<u32>;

        /// Alias of [`Config::MaxMinerSlots`] exposed for clients that query `MaxActiveMiners`.
        #[pallet::constant]
        type MaxActiveMiners: Get<u32>;

        /// DAA interval measured in rounds.
        #[pallet::constant]
        type DaaIntervalRounds: Get<u64>;

        /// Minimum cosine similarity in parts-per-million.
        #[pallet::constant]
        type SimilarityThresholdPpm: Get<u32>;

        /// Miner share of the round reward, in percent.
        #[pallet::constant]
        type MinerRewardPercent: Get<u32>;

        /// Validator share of the round reward, in percent.
        #[pallet::constant]
        type ValidatorRewardPercent: Get<u32>;

        /// Founder share of the round reward, in percent.
        #[pallet::constant]
        type FounderRewardPercent: Get<u32>;

        /// Share of a slashed bond paid to a successful reporter, in percent.
        #[pallet::constant]
        type ReporterSharePercent: Get<u32>;

        /// Maximum IPFS CID length in bytes.
        #[pallet::constant]
        type MaxCidLen: Get<u32>;

        /// Maximum gradient sketch length.
        #[pallet::constant]
        type MaxGradientLen: Get<u32>;

        /// Maximum coinbase outputs unlocked in a single block.
        #[pallet::constant]
        type MaxUnlocksPerBlock: Get<u32>;

        /// Starting DAA difficulty, expressed as required training iterations.
        #[pallet::constant]
        type InitialDifficulty: Get<u64>;

        /// Target number of verified miners per round used by the DAA.
        #[pallet::constant]
        type DaaTargetCompletions: Get<u32>;

        /// Maximum feeless proof transactions per account in one block.
        #[pallet::constant]
        type MaxFreeProofsPerAccountPerBlock: Get<u32>;

        /// Maximum feeless proof transactions in one block.
        #[pallet::constant]
        type MaxFreeProofsPerBlock: Get<u32>;

        /// Maximum zero-balance miner accounts opened for Fair Launch.
        #[pallet::constant]
        type MaxOpenedMinerAccounts: Get<u32>;

        /// Maximum training rounds that a paid task may request.
        #[pallet::constant]
        type MaxTaskEpochs: Get<u32>;

        /// Maximum Aura/GRANDPA authorities selected at session rotation.
        #[pallet::constant]
        type MaxSessionValidators: Get<u32>;

        /// Session-key ownership check used when building the block-producer set.
        type SessionKeyOwner: SessionKeyOwner<Self::AccountId>;

        /// Live Aura/GRANDPA snapshot and session seeding used by the v2.2 migration.
        type ConsensusBridge: ConsensusBridge<Self::AccountId>;

        /// Weight information for extrinsics.
        type WeightInfo: WeightInfo;
    }

    /// Current AI round index.
    #[pallet::storage]
    pub type CurrentRound<T> = StorageValue<_, u64, ValueQuery>;

    /// Block at which the current round started.
    #[pallet::storage]
    pub type RoundStartBlock<T: Config> = StorageValue<_, BlockNumberFor<T>, ValueQuery>;

    /// Deterministic seed derived from the parent hash at round start.
    #[pallet::storage]
    pub type RoundSeed<T: Config> = StorageValue<_, T::Hash, ValueQuery>;

    /// Required training iterations for the current difficulty.
    #[pallet::storage]
    pub type Difficulty<T> = StorageValue<_, u64, ValueQuery>;

    /// Cumulative confirmed useful work of the chain.
    #[pallet::storage]
    pub type CumulativeUsefulWork<T> = StorageValue<_, u128, ValueQuery>;

    /// Whether the mandatory miner bond is currently enforced.
    #[pallet::storage]
    pub type BondRequired<T> = StorageValue<_, bool, ValueQuery>;

    /// Next paid-task identifier. Task `0` is reserved for the fallback task.
    #[pallet::storage]
    pub type NextTaskId<T> = StorageValue<_, u64, ValueQuery>;

    /// Number of currently active paid tasks.
    #[pallet::storage]
    pub type ActivePaidTasks<T> = StorageValue<_, u32, ValueQuery>;

    /// Task assigned to the current round.
    #[pallet::storage]
    pub type CurrentTaskId<T> = StorageValue<_, u64, ValueQuery>;

    /// Whether the fallback public task is assigned.
    #[pallet::storage]
    pub type FallbackActive<T> = StorageValue<_, bool, ValueQuery>;

    /// Number of registered miners.
    #[pallet::storage]
    pub type MinerCount<T> = StorageValue<_, u32, ValueQuery>;

    /// Active miner count mirrored from `MinerCount` / `Miners` for client queries.
    #[pallet::storage]
    pub type ActiveMiners<T> = StorageValue<_, u32, ValueQuery>;

    /// Completions accumulated in the current DAA window.
    #[pallet::storage]
    pub type DaaCompletions<T> = StorageValue<_, u32, ValueQuery>;

    /// Registered miners.
    #[pallet::storage]
    pub type Miners<T: Config> =
        StorageMap<_, Blake2_128Concat, T::AccountId, MinerInfo<BalanceOf<T>>, OptionQuery>;

    /// Registered validators.
    #[pallet::storage]
    pub type Validators<T: Config> =
        StorageMap<_, Blake2_128Concat, T::AccountId, ValidatorInfo<BalanceOf<T>>, OptionQuery>;

    /// Rounds whose historical Commit/Reveal/Work maps have been pruned.
    #[pallet::storage]
    pub type RoundPruned<T> = StorageMap<_, Twox64Concat, u64, bool, ValueQuery>;

    /// Published AI tasks.
    #[pallet::storage]
    pub type Tasks<T: Config> = StorageMap<
        _,
        Blake2_128Concat,
        u64,
        TaskInfo<T::AccountId, BalanceOf<T>, T::MaxCidLen>,
        OptionQuery,
    >;

    /// Commit records keyed by `(round, miner)`.
    #[pallet::storage]
    pub type Commits<T: Config> = StorageDoubleMap<
        _,
        Twox64Concat,
        u64,
        Blake2_128Concat,
        T::AccountId,
        CommitRecord<T::Hash, BlockNumberFor<T>>,
        OptionQuery,
    >;

    /// Reveal records keyed by `(round, miner)`.
    #[pallet::storage]
    pub type Reveals<T: Config> = StorageDoubleMap<
        _,
        Twox64Concat,
        u64,
        Blake2_128Concat,
        T::AccountId,
        RevealOf<T>,
        OptionQuery,
    >;

    /// Confirmed work keyed by `(round, miner)`.
    #[pallet::storage]
    pub type MinerWork<T: Config> =
        StorageDoubleMap<_, Twox64Concat, u64, Blake2_128Concat, T::AccountId, u128, ValueQuery>;

    /// Successful verification count keyed by `(round, validator)`.
    #[pallet::storage]
    pub type ValidatorWork<T: Config> =
        StorageDoubleMap<_, Twox64Concat, u64, Blake2_128Concat, T::AccountId, u32, ValueQuery>;

    /// Validator that accepted a proof, keyed by `(round, miner)`.
    #[pallet::storage]
    pub type ProofApprover<T: Config> = StorageDoubleMap<
        _,
        Twox64Concat,
        u64,
        Blake2_128Concat,
        T::AccountId,
        T::AccountId,
        OptionQuery,
    >;

    /// Immature coinbase locked on an account.
    #[pallet::storage]
    pub type ImmatureBalance<T: Config> =
        StorageMap<_, Blake2_128Concat, T::AccountId, BalanceOf<T>, ValueQuery>;

    /// Coinbase outputs that unlock at a given block.
    #[pallet::storage]
    pub type PendingUnlocks<T: Config> = StorageMap<
        _,
        Twox64Concat,
        BlockNumberFor<T>,
        BoundedVec<ImmatureOutput<T::AccountId, BalanceOf<T>>, T::MaxUnlocksPerBlock>,
        ValueQuery,
    >;

    /// Honeypot challenge for the current round.
    #[pallet::storage]
    pub type Canary<T: Config> = StorageValue<_, CanaryOf<T>, OptionQuery>;

    /// Validators that already answered the canary, keyed by `(round, validator)`.
    #[pallet::storage]
    pub type CanaryVotes<T: Config> =
        StorageDoubleMap<_, Twox64Concat, u64, Blake2_128Concat, T::AccountId, bool, ValueQuery>;

    /// Validators slashed for accepting a canary or a fraudulent proof.
    #[pallet::storage]
    pub type SlashedValidators<T: Config> =
        StorageMap<_, Blake2_128Concat, T::AccountId, bool, ValueQuery>;

    /// Block at which a round was settled.
    #[pallet::storage]
    pub type RoundSettledAt<T: Config> =
        StorageMap<_, Twox64Concat, u64, BlockNumberFor<T>, OptionQuery>;

    /// Fraud reports already processed, keyed by `(round, miner)`.
    #[pallet::storage]
    pub type FraudReported<T: Config> =
        StorageDoubleMap<_, Twox64Concat, u64, Blake2_128Concat, T::AccountId, bool, ValueQuery>;

    /// Best verified model CID published for a round.
    #[pallet::storage]
    pub type BestModelCid<T: Config> = StorageMap<_, Twox64Concat, u64, Cid<T>, OptionQuery>;

    /// Block number of the current feeless-proof rate-limit window.
    #[pallet::storage]
    pub type RateLimitBlock<T: Config> = StorageValue<_, BlockNumberFor<T>, ValueQuery>;

    /// Feeless proof transactions accepted in the current block.
    #[pallet::storage]
    pub type FreeProofsInBlock<T> = StorageValue<_, u32, ValueQuery>;

    /// Feeless proof transactions accepted from an account in the current window.
    #[pallet::storage]
    pub type FreeProofsByAccount<T: Config> =
        StorageMap<_, Blake2_128Concat, T::AccountId, (BlockNumberFor<T>, u32), ValueQuery>;

    /// Zero-balance accounts opened so Fair Launch miners can submit proofs.
    #[pallet::storage]
    pub type OpenedMinerAccounts<T: Config> =
        StorageMap<_, Blake2_128Concat, T::AccountId, bool, ValueQuery>;

    /// Number of Fair Launch accounts currently opened.
    #[pallet::storage]
    pub type OpenedMinerAccountCount<T> = StorageValue<_, u32, ValueQuery>;

    /// Immutable Satoshi-style genesis timestamp proof.
    ///
    /// Written once in genesis and never mutated by any extrinsic.
    #[pallet::storage]
    pub type GenesisMessage<T: Config> =
        StorageValue<_, BoundedVec<u8, ConstU32<MAX_GENESIS_MESSAGE_LEN>>, ValueQuery>;

    /// Genesis Aura/GRANDPA authority accounts used only if the live set would be empty.
    #[pallet::storage]
    pub type GenesisAuthorities<T: Config> =
        StorageValue<_, BoundedVec<T::AccountId, T::MaxSessionValidators>, ValueQuery>;

    /// Validators jailed for equivocation or deliberately invalid proof approval.
    /// Ordinary PC downtime never inserts an account here.
    #[pallet::storage]
    pub type JailedValidators<T: Config> =
        StorageMap<_, Blake2_128Concat, T::AccountId, bool, ValueQuery>;

    /// Block producers selected for the current session.
    #[pallet::storage]
    pub type ActiveSessionValidators<T: Config> =
        StorageValue<_, BoundedVec<T::AccountId, T::MaxSessionValidators>, ValueQuery>;

    /// Consecutive rounds a miner has gone without submitting `reveal_proof`.
    #[pallet::storage]
    pub type MinerIdleRounds<T: Config> =
        StorageMap<_, Blake2_128Concat, T::AccountId, u32, ValueQuery>;

    /// Validators that rejected a reveal, keyed by `(round, miner)`.
    #[pallet::storage]
    pub type ProofRejectors<T: Config> = StorageDoubleMap<
        _,
        Twox64Concat,
        u64,
        Blake2_128Concat,
        T::AccountId,
        BoundedVec<T::AccountId, ConstU32<MAX_PROOF_VOTES>>,
        ValueQuery,
    >;

    /// Pending fraud claims keyed by `(round, miner)`.
    #[pallet::storage]
    pub type PendingFraud<T: Config> = StorageDoubleMap<
        _,
        Twox64Concat,
        u64,
        Blake2_128Concat,
        T::AccountId,
        FraudClaim<T::AccountId, T::MaxGradientLen>,
        OptionQuery,
    >;

    /// Validators that confirmed a pending fraud claim, keyed by `(round, miner)`.
    #[pallet::storage]
    pub type FraudConfirmers<T: Config> = StorageDoubleMap<
        _,
        Twox64Concat,
        u64,
        Blake2_128Concat,
        T::AccountId,
        BoundedVec<T::AccountId, ConstU32<MAX_PROOF_VOTES>>,
        ValueQuery,
    >;

    /// Live Aura/GRANDPA authority retained while fewer than 4 producers are eligible.
    #[pallet::storage]
    pub type FallbackAuthority<T: Config> =
        StorageValue<_, FallbackAuthorityRecord<T::AccountId>, OptionQuery>;

    /// O(1) entropy mixed from verified proofs and consumed at session rotation.
    #[pallet::storage]
    pub type RoundProofEntropy<T: Config> = StorageValue<_, T::Hash, ValueQuery>;

    /// Registered block producers keyed by controller account.
    #[pallet::storage]
    pub type BlockProducers<T: Config> = StorageMap<
        _,
        Blake2_128Concat,
        T::AccountId,
        BlockProducerInfo<BalanceOf<T>>,
        OptionQuery,
    >;

    /// Number of currently registered block producers.
    #[pallet::storage]
    pub type BlockProducerCount<T> = StorageValue<_, u32, ValueQuery>;

    /// Producers selected for the current session.
    #[pallet::storage]
    pub type ActiveSessionProducers<T: Config> = StorageValue<
        _,
        BoundedVec<T::AccountId, T::MaxActiveBlockProducers>,
        ValueQuery,
    >;

    /// Producer plan chosen in `new_session` and applied in `start_session`.
    #[pallet::storage]
    pub type PendingSessionProducers<T: Config> = StorageValue<
        _,
        BoundedVec<T::AccountId, T::MaxActiveBlockProducers>,
        ValueQuery,
    >;

    /// Producers that were active at the start of the current session.
    #[pallet::storage]
    pub type SessionStartProducers<T: Config> = StorageValue<
        _,
        BoundedVec<T::AccountId, T::MaxActiveBlockProducers>,
        ValueQuery,
    >;

    /// Whether the current session started with a multi-authority set (`>= 4`).
    #[pallet::storage]
    pub type SessionStartedMultiAuthority<T> = StorageValue<_, bool, ValueQuery>;

    /// Blocks authored by each producer in the current session.
    #[pallet::storage]
    pub type SessionBlocksAuthored<T: Config> =
        StorageMap<_, Blake2_128Concat, T::AccountId, u32, ValueQuery>;

    /// Authors of blocks in the current AI round, in authorship order.
    #[pallet::storage]
    pub type RoundAuthors<T: Config> =
        StorageValue<_, BoundedVec<T::AccountId, ConstU32<64>>, ValueQuery>;

    /// Unbonding producer bonds keyed by account: `(bond, unlock_block)`.
    #[pallet::storage]
    pub type ProducerUnbonding<T: Config> = StorageMap<
        _,
        Blake2_128Concat,
        T::AccountId,
        (BalanceOf<T>, BlockNumberFor<T>),
        OptionQuery,
    >;

    /// Number of currently eligible block producers in the dense session index.
    #[pallet::storage]
    pub type EligibleProducerCount<T> = StorageValue<_, u32, ValueQuery>;

    /// Dense eligible-producer index: slot -> account.
    #[pallet::storage]
    pub type EligibleProducerAt<T: Config> =
        StorageMap<_, Twox64Concat, u32, T::AccountId, OptionQuery>;

    /// Reverse eligible-producer index: account -> slot.
    #[pallet::storage]
    pub type EligibleProducerIndex<T: Config> =
        StorageMap<_, Blake2_128Concat, T::AccountId, u32, OptionQuery>;

    /// Whether the live session plan is currently in multi-authority mode.
    #[pallet::storage]
    pub type MultiAuthorityActive<T> = StorageValue<_, bool, ValueQuery>;

    /// Producers chilled for missing a full multi-authority session.
    #[pallet::storage]
    pub type ChilledProducers<T: Config> =
        StorageMap<_, Blake2_128Concat, T::AccountId, bool, ValueQuery>;

    #[pallet::genesis_config]
    pub struct GenesisConfig<T: Config> {
        /// Launch headline inscribed as the genesis timestamp proof.
        #[serde(default)]
        pub genesis_message: BoundedVec<u8, ConstU32<MAX_GENESIS_MESSAGE_LEN>>,
        /// Initial registered validators. Empty on Fair Launch until operators register.
        #[serde(default)]
        pub validators: Vec<T::AccountId>,
        /// Genesis authority fallback retained only when the live validator set would be empty.
        #[serde(default)]
        pub genesis_authorities: Vec<T::AccountId>,
        #[serde(skip)]
        pub _config: core::marker::PhantomData<T>,
    }

    impl<T: Config> Default for GenesisConfig<T> {
        fn default() -> Self {
            Self {
                genesis_message: Pallet::<T>::default_genesis_message(),
                validators: Vec::new(),
                genesis_authorities: Vec::new(),
                _config: core::marker::PhantomData,
            }
        }
    }

    #[pallet::genesis_build]
    impl<T: Config> BuildGenesisConfig for GenesisConfig<T> {
        fn build(&self) {
            let message = if self.genesis_message.is_empty() {
                Pallet::<T>::default_genesis_message()
            } else {
                self.genesis_message.clone()
            };
            GenesisMessage::<T>::put(message);
            Difficulty::<T>::put(T::InitialDifficulty::get());
            NextTaskId::<T>::put(1);
            CurrentRound::<T>::put(0);
            RoundStartBlock::<T>::put(BlockNumberFor::<T>::zero());
            BondRequired::<T>::put(false);
            RoundSeed::<T>::put(Pallet::<T>::genesis_round_seed());
            Pallet::<T>::install_fallback_task();
            Pallet::<T>::assign_round_task();
            Pallet::<T>::install_canary();

            let mut authorities = self.genesis_authorities.clone();
            if authorities.is_empty() {
                authorities = self.validators.clone();
            }
            GenesisAuthorities::<T>::put(
                BoundedVec::<T::AccountId, T::MaxSessionValidators>::truncate_from(
                    authorities.clone(),
                ),
            );
            if let Some(account) = authorities.first().cloned() {
                let mut aura = [0u8; 32];
                let encoded = account.encode();
                let len = encoded.len().min(32);
                aura[..len].copy_from_slice(&encoded[..len]);
                FallbackAuthority::<T>::put(FallbackAuthorityRecord {
                    account,
                    aura,
                    grandpa: [0u8; 32],
                });
            }

            for who in self.validators.iter().chain(self.genesis_authorities.iter()) {
                if Validators::<T>::contains_key(who) {
                    continue;
                }
                Validators::<T>::insert(
                    who,
                    ValidatorInfo {
                        bonded: BalanceOf::<T>::zero(),
                        active: true,
                    },
                );
            }
        }
    }

    #[pallet::event]
    #[pallet::generate_deposit(pub(super) fn deposit_event)]
    pub enum Event<T: Config> {
        /// A miner registered a VRAM tier.
        MinerRegistered { miner: T::AccountId, tier: VramTier },
        /// A validator registered and, after bootstrap, posted `ValidatorBond`.
        ValidatorRegistered { validator: T::AccountId },
        /// A miner posted the mandatory bond.
        MinerBonded {
            miner: T::AccountId,
            amount: BalanceOf<T>,
        },
        /// A miner left the active set.
        MinerUnregistered { miner: T::AccountId },
        /// A paid AI task was published and its bounty was escrowed.
        TaskSubmitted {
            task_id: u64,
            owner: T::AccountId,
            tier: VramTier,
            bounty: BalanceOf<T>,
            epochs: u32,
        },
        /// A paid AI task was closed.
        TaskClosed { task_id: u64 },
        /// Escrowed bounty was paid to a winning miner.
        TaskBountyPaid {
            task_id: u64,
            miner: T::AccountId,
            amount: BalanceOf<T>,
        },
        /// Unused escrowed bounty was returned to the task owner.
        TaskBountyRefunded {
            task_id: u64,
            owner: T::AccountId,
            amount: BalanceOf<T>,
        },
        /// The fallback public task was assigned.
        FallbackTaskActivated { round: u64 },
        /// A miner committed a proof hash.
        ProofCommitted { round: u64, miner: T::AccountId },
        /// A miner revealed a training proof.
        ProofRevealed {
            round: u64,
            miner: T::AccountId,
            work: u128,
        },
        /// A validator accepted a proof.
        ProofVerified {
            round: u64,
            miner: T::AccountId,
            validator: T::AccountId,
            similarity_ppm: u32,
        },
        /// A proof was rejected and the miner was slashed.
        ProofRejected {
            round: u64,
            miner: T::AccountId,
            validator: T::AccountId,
        },
        /// A miner bond was burned for cheating.
        MinerSlashed {
            miner: T::AccountId,
            amount: BalanceOf<T>,
        },
        /// A round was settled and rewards were minted.
        RoundSettled {
            round: u64,
            miner_reward: BalanceOf<T>,
            validator_reward: BalanceOf<T>,
            founder_reward: BalanceOf<T>,
            rewarded_miners: u32,
            best_model_cid: Cid<T>,
        },
        /// Difficulty was adjusted.
        DifficultyAdjusted { round: u64, old: u64, new: u64 },
        /// Coinbase matured and became spendable.
        CoinbaseMatured {
            who: T::AccountId,
            amount: BalanceOf<T>,
        },
        /// Bond enforcement started after bootstrap.
        BondRequirementActivated { block: BlockNumberFor<T> },
        /// A honeypot/canary challenge was installed for the round.
        CanaryInstalled { round: u64 },
        /// A validator correctly rejected the canary.
        CanaryRejected { round: u64, validator: T::AccountId },
        /// A lazy validator accepted the canary and was slashed.
        CanaryAccepted {
            round: u64,
            validator: T::AccountId,
            slashed: BalanceOf<T>,
        },
        /// A validator was slashed.
        ValidatorSlashed {
            validator: T::AccountId,
            amount: BalanceOf<T>,
        },
        /// A reporter successfully challenged a fraudulent proof.
        FraudReported {
            round: u64,
            miner: T::AccountId,
            reporter: T::AccountId,
            reporter_reward: BalanceOf<T>,
            burned: BalanceOf<T>,
        },
        /// A reporter challenged a valid proof and was slashed.
        FalseFraudReport {
            round: u64,
            miner: T::AccountId,
            reporter: T::AccountId,
        },
        /// Best new model of the round is available at this IPFS CID.
        BestModelPublished {
            round: u64,
            miner: T::AccountId,
            model_cid: Cid<T>,
            work: u128,
        },
        /// A zero-balance Fair Launch account was opened.
        MinerAccountOpened { who: T::AccountId },
        /// A validator was jailed and removed from block production.
        ValidatorJailed {
            validator: T::AccountId,
            reason: JailReason,
        },
        /// The session validator set was rebuilt from protocol-compliant operators.
        SessionValidatorsUpdated {
            session: u32,
            validators: u32,
            used_genesis_fallback: bool,
        },
        /// A validator left the validator set and recovered the stored bond.
        ValidatorUnregistered { validator: T::AccountId },
        /// An idle miner was evicted after 10 rounds without `reveal_proof`.
        MinerEvicted {
            miner: T::AccountId,
            unreserved: BalanceOf<T>,
        },
        /// Excess reserved bond was returned during the v2 migration.
        ExcessBondRefunded {
            who: T::AccountId,
            amount: BalanceOf<T>,
        },
        /// A validator rejected a reveal; slashing waits for the quorum.
        ProofRejectRecorded {
            round: u64,
            miner: T::AccountId,
            validator: T::AccountId,
            reject_count: u32,
        },
        /// A fraud claim was opened and now waits for validator confirmation.
        FraudClaimOpened {
            round: u64,
            miner: T::AccountId,
            reporter: T::AccountId,
        },
        /// A validator confirmed a pending fraud claim.
        FraudClaimConfirmed {
            round: u64,
            miner: T::AccountId,
            validator: T::AccountId,
            confirm_count: u32,
        },
        /// A node registered as a block producer and posted `BlockProducerBond`.
        BlockProducerRegistered { producer: T::AccountId },
        /// A block producer left future session selection and started unbonding.
        BlockProducerUnregistered { producer: T::AccountId },
        /// A block producer recovered the unlocked bond after the cooldown.
        BlockProducerBondWithdrawn {
            producer: T::AccountId,
            amount: BalanceOf<T>,
        },
        /// A full-session idle producer was chilled and slashed.
        BlockProducerChilled {
            producer: T::AccountId,
            slashed: BalanceOf<T>,
        },
        /// The live Aura/GRANDPA fallback authority was captured.
        FallbackAuthorityCaptured { producer: T::AccountId },
        /// Round maintenance and author rewards were paid from the 1% allocation.
        RoundAuthorRewardsPaid {
            round: u64,
            author_reward: BalanceOf<T>,
            maintenance_reward: BalanceOf<T>,
            authors: u32,
        },
    }

    /// Why a validator was jailed.
    #[derive(
        Clone, Copy, Encode, Decode, DecodeWithMemTracking, Eq, PartialEq, Debug, TypeInfo, MaxEncodedLen,
    )]
    pub enum JailReason {
        /// Signed conflicting Aura or GRANDPA messages.
        Equivocation,
        /// Accepted a honeypot/canary proof.
        CanaryFailure,
        /// Historical downtime jail. v2.2.2 no longer emits this reason.
        LivenessFailure,
    }

    #[pallet::error]
    pub enum Error<T> {
        /// Caller is not a registered miner.
        NotMiner,
        /// Miner is already registered.
        AlreadyMiner,
        /// Caller is not a registered validator.
        NotValidator,
        /// Validator is already registered.
        AlreadyValidator,
        /// Validator cannot verify their own miner proof.
        SelfVerification,
        /// Miner still has an open commitment, unverified reveal, or immature reward.
        MinerBusy,
        /// Attested gradient sketch is empty or unusable.
        InvalidGradient,
        /// All 4,096 miner slots are occupied.
        MinerSlotsFull,
        /// Mandatory bond is missing.
        BondRequired,
        /// Miner already posted the bond.
        AlreadyBonded,
        /// Account cannot cover the miner bond.
        InsufficientBond,
        /// CID is empty or longer than the configured maximum.
        InvalidCid,
        /// Task does not exist or is inactive.
        UnknownTask,
        /// Caller does not own the task.
        NotTaskOwner,
        /// Fallback can only be activated when no paid tasks are open.
        PaidTasksAvailable,
        /// Miner already committed in this round.
        AlreadyCommitted,
        /// Reveal submitted without a matching commit.
        NoCommit,
        /// Reveal must wait until the block after the commit.
        RevealTooEarly,
        /// Reveal payload does not match the commitment.
        InvalidReveal,
        /// Miner already revealed in this round.
        AlreadyRevealed,
        /// Training iterations are below the current difficulty.
        InsufficientWork,
        /// Loss did not improve.
        LossNotImproved,
        /// Gradient sketch is empty.
        EmptyGradient,
        /// Miner VRAM tier is below the task requirement.
        TierTooLow,
        /// Reveal is missing or already verified.
        CannotVerify,
        /// Similarity score is above the 1_000_000 ppm scale.
        InvalidSimilarity,
        /// Fraud report is not justified.
        NoFraud,
        /// Arithmetic overflow.
        Overflow,
        /// Feeless proof rate limit exceeded for this account or block.
        ProofRateLimited,
        /// No active canary challenge in this round.
        NoCanary,
        /// Validator already answered the canary in this round.
        CanaryAlreadyVoted,
        /// Validator was previously slashed.
        ValidatorSlashed,
        /// Fraud can only be reported during coinbase maturity.
        FraudWindowClosed,
        /// Fair Launch account cap reached.
        OpenedAccountsFull,
        /// Account is already usable.
        AccountAlreadyOpen,
        /// Paid tasks require at least `1 * BTAI` per requested round.
        InvalidBounty,
        /// Epoch count is zero or above `MaxTaskEpochs`.
        InvalidEpochs,
        /// Account cannot cover the task bounty.
        InsufficientBounty,
        /// Validator is jailed and cannot produce blocks or verify proofs.
        ValidatorJailed,
        /// Gradient sketch length is not exactly `MaxGradientLen`.
        InvalidGradientLen,
        /// Validator already voted on this reveal or fraud claim.
        AlreadyVoted,
        /// Fraud claim is missing or not awaiting confirmation.
        NoPendingFraud,
        /// Caller is already a registered block producer.
        AlreadyBlockProducer,
        /// Caller is not a registered block producer.
        NotBlockProducer,
        /// Aura/GRANDPA session keys are missing.
        MissingSessionKeys,
        /// Block producer registry is full.
        BlockProducerSlotsFull,
        /// Producer bond is still inside the two-session unbonding cooldown.
        UnbondingNotReady,
        /// Producer is still in the active session authority set.
        ProducerStillActive,
        /// No unbonding producer bond is available to withdraw.
        NoUnbondingBond,
        /// Caller is chilled and must unregister before registering again.
        ProducerChilled,
    }

    #[pallet::hooks]
    impl<T: Config> Hooks<BlockNumberFor<T>> for Pallet<T> {
        fn on_initialize(n: BlockNumberFor<T>) -> Weight {
            // Safety net: live-compat WASM keeps specVersion 106, so the v2.1/v2.2
            // migrations also run on the first blocks after the override is applied.
            let mut weight = T::WeightInfo::on_initialize();
            if Pallet::<T>::on_chain_storage_version() < STORAGE_VERSION {
                weight = weight.saturating_add(Self::migrate_v22());
            }
            Self::unlock_matured(n);
            Self::maybe_activate_bond(n);
            Self::reset_rate_limit_if_needed(n);
            Self::prune_expired_rounds(n);

            let blocks_per_round = T::BlocksPerRound::get();
            if !n.is_zero() && (n % blocks_per_round).is_zero() {
                Self::finalize_round();
                Self::start_next_round(n);
                weight = weight.saturating_add(Self::session_planning_weight());
            }

            weight
        }

        fn on_runtime_upgrade() -> Weight {
            Self::migrate_v22()
        }
    }

    #[pallet::call]
    impl<T: Config> Pallet<T> {
        /// Open a zero-balance account so a Fair Launch miner can submit signed proofs.
        ///
        /// This call is unsigned. The account receives a sufficient reference and can then
        /// send feeless `commit_proof` / `reveal_proof` transactions.
        #[pallet::call_index(10)]
        #[pallet::weight((T::WeightInfo::open_miner_account(), Pays::No))]
        pub fn open_miner_account(origin: OriginFor<T>, who: T::AccountId) -> DispatchResult {
            ensure_none(origin)?;
            ensure!(
                OpenedMinerAccountCount::<T>::get() < T::MaxOpenedMinerAccounts::get(),
                Error::<T>::OpenedAccountsFull
            );
            ensure!(
                !OpenedMinerAccounts::<T>::get(&who),
                Error::<T>::AccountAlreadyOpen
            );

            let account = frame_system::Account::<T>::get(&who);
            if account.providers.is_zero() && account.sufficients.is_zero() {
                let _ = frame_system::Pallet::<T>::inc_sufficients(&who);
            }

            OpenedMinerAccounts::<T>::insert(&who, true);
            OpenedMinerAccountCount::<T>::mutate(|c| *c = c.saturating_add(1));
            Self::deposit_event(Event::MinerAccountOpened { who });
            Ok(())
        }

        /// Register as a GPU miner for a VRAM tier.
        ///
        /// After bootstrap the staged `MinerBond` for the current active-miner count
        /// is reserved immediately and stored on the miner record. Successful calls
        /// pay the normal transaction fee (`Pays::Yes`).
        #[pallet::call_index(0)]
        #[pallet::weight(T::WeightInfo::register_miner())]
        pub fn register_miner(origin: OriginFor<T>, tier: VramTier) -> DispatchResult {
            let who = ensure_signed(origin)?;
            ensure!(!Miners::<T>::contains_key(&who), Error::<T>::AlreadyMiner);
            ensure!(
                MinerCount::<T>::get() < T::MaxMinerSlots::get(),
                Error::<T>::MinerSlotsFull
            );

            let mut bonded = BalanceOf::<T>::zero();
            if BondRequired::<T>::get() {
                bonded = Self::reserve_bond(&who)?;
            }

            Miners::<T>::insert(
                &who,
                MinerInfo {
                    tier,
                    bonded,
                    active: true,
                },
            );
            MinerIdleRounds::<T>::insert(&who, 0);
            Self::increment_active_miners();
            Self::deposit_event(Event::MinerRegistered { miner: who, tier });
            Ok(())
        }

        /// Post the mandatory miner bond after bootstrap.
        #[pallet::call_index(1)]
        #[pallet::weight(T::WeightInfo::post_miner_bond())]
        pub fn post_miner_bond(origin: OriginFor<T>) -> DispatchResult {
            let who = ensure_signed(origin)?;
            let mut amount = BalanceOf::<T>::zero();
            Miners::<T>::try_mutate(&who, |maybe| -> DispatchResult {
                let miner = maybe.as_mut().ok_or(Error::<T>::NotMiner)?;
                ensure!(miner.bonded.is_zero(), Error::<T>::AlreadyBonded);
                miner.bonded = Self::reserve_bond(&who)?;
                amount = miner.bonded;
                Ok(())
            })?;
            Self::deposit_event(Event::MinerBonded {
                miner: who,
                amount,
            });
            Ok(())
        }

        /// Register as a proof validator.
        ///
        /// After bootstrap the mandatory `ValidatorBond` is reserved immediately.
        /// Only registered validators may call `verify_proof` or `verify_canary`.
        /// During the initial `BootstrapBlocks` Fair Launch window, successful calls
        /// are feeless (`Pays::No`) so a validator with 0 BTAI can join. Failed calls
        /// still pay the normal transaction fee.
        #[pallet::call_index(12)]
        #[pallet::weight((T::WeightInfo::register_validator(), Pays::No))]
        pub fn register_validator(origin: OriginFor<T>) -> DispatchResultWithPostInfo {
            Self::do_register_validator(origin).map_err(Self::pays_fee_on_error)?;
            Ok(Self::bootstrap_validator_pays().into())
        }

        /// Leave the miner set and recover any remaining bond.
        #[pallet::call_index(2)]
        #[pallet::weight(T::WeightInfo::unregister_miner())]
        pub fn unregister_miner(origin: OriginFor<T>) -> DispatchResult {
            let who = ensure_signed(origin)?;
            ensure!(Miners::<T>::contains_key(&who), Error::<T>::NotMiner);
            ensure!(
                !Self::miner_has_open_obligations(&who),
                Error::<T>::MinerBusy
            );

            let miner = Miners::<T>::take(&who).ok_or(Error::<T>::NotMiner)?;
            Self::unreserve_stored_bond(&who, miner.bonded);
            MinerIdleRounds::<T>::remove(&who);
            if miner.active {
                Self::decrement_active_miners();
            }
            Self::deposit_event(Event::MinerUnregistered { miner: who });
            Ok(())
        }

        /// Publish a paid AI task identified by IPFS CIDs, a VRAM tier, bounty and epoch count.
        ///
        /// The `bounty` is reserved from the submitter immediately. Each completed epoch pays a
        /// share of the remaining escrow to that round's winning miners. Unused funds are refunded
        /// when the task is cancelled or finishes without winners.
        #[pallet::call_index(3)]
        #[pallet::weight(T::WeightInfo::submit_task())]
        pub fn submit_task(
            origin: OriginFor<T>,
            model_cid: Cid<T>,
            data_cid: Cid<T>,
            tier: VramTier,
            bounty: BalanceOf<T>,
            epochs: u32,
        ) -> DispatchResult {
            let who = ensure_signed(origin)?;
            ensure!(
                !model_cid.is_empty() && !data_cid.is_empty(),
                Error::<T>::InvalidCid
            );
            ensure!(
                Self::cid_is_safe(&model_cid) && Self::cid_is_safe(&data_cid),
                Error::<T>::InvalidCid
            );
            ensure!(!bounty.is_zero(), Error::<T>::InvalidBounty);
            ensure!(
                epochs > 0 && epochs <= T::MaxTaskEpochs::get(),
                Error::<T>::InvalidEpochs
            );
            let min_bounty = Self::one_btai()
                .saturating_mul(BalanceOf::<T>::unique_saturated_from(epochs as u128));
            ensure!(bounty >= min_bounty, Error::<T>::InvalidBounty);

            T::Currency::reserve(&who, bounty).map_err(|_| Error::<T>::InsufficientBounty)?;

            let task_id = NextTaskId::<T>::get();
            let next = task_id.checked_add(1).ok_or(Error::<T>::Overflow)?;
            NextTaskId::<T>::put(next);

            Tasks::<T>::insert(
                task_id,
                TaskInfo {
                    owner: Some(who.clone()),
                    model_cid,
                    data_cid,
                    tier,
                    paid: true,
                    active: true,
                    bounty,
                    remaining_bounty: bounty,
                    epochs,
                    remaining_epochs: epochs,
                },
            );
            ActivePaidTasks::<T>::mutate(|c| *c = c.saturating_add(1));
            Self::deposit_event(Event::TaskSubmitted {
                task_id,
                owner: who,
                tier,
                bounty,
                epochs,
            });
            Ok(())
        }

        /// Close a paid task owned by the caller and refund any unused escrowed bounty.
        #[pallet::call_index(4)]
        #[pallet::weight(T::WeightInfo::close_task())]
        pub fn close_task(origin: OriginFor<T>, task_id: u64) -> DispatchResult {
            let who = ensure_signed(origin)?;
            Tasks::<T>::try_mutate(task_id, |maybe| -> DispatchResult {
                let task = maybe.as_mut().ok_or(Error::<T>::UnknownTask)?;
                ensure!(task.paid && task.active, Error::<T>::UnknownTask);
                ensure!(task.owner.as_ref() == Some(&who), Error::<T>::NotTaskOwner);
                task.active = false;
                Self::refund_remaining_bounty(task_id, task);
                Ok(())
            })?;
            ActivePaidTasks::<T>::mutate(|c| *c = c.saturating_sub(1));
            Self::deposit_event(Event::TaskClosed { task_id });
            Ok(())
        }

        /// Assign the built-in public fallback task when no paid tasks are open.
        #[pallet::call_index(5)]
        #[pallet::weight(T::WeightInfo::activate_fallback_task())]
        pub fn activate_fallback_task(origin: OriginFor<T>) -> DispatchResult {
            ensure_signed(origin)?;
            ensure!(
                ActivePaidTasks::<T>::get() == 0,
                Error::<T>::PaidTasksAvailable
            );
            Self::install_fallback_task();
            Self::deposit_event(Event::FallbackTaskActivated {
                round: CurrentRound::<T>::get(),
            });
            Ok(())
        }

        /// Commit a hash of the training proof. The payload is revealed in a later block.
        ///
        /// Successful calls are feeless (`Pays::No`) so miners with 0 BTAI can participate.
        /// Failed calls still pay the normal transaction fee.
        /// Per-account and per-block rate limits stop spam.
        #[pallet::call_index(6)]
        #[pallet::weight((T::WeightInfo::commit_proof(), Pays::No))]
        pub fn commit_proof(
            origin: OriginFor<T>,
            commitment: T::Hash,
        ) -> DispatchResultWithPostInfo {
            Self::do_commit_proof(origin, commitment).map_err(Self::pays_fee_on_error)?;
            Ok(Pays::No.into())
        }

        /// Reveal Merkle root, loss values, gradient sketch, iteration count and model CID.
        ///
        /// Successful calls are feeless (`Pays::No`) so miners with 0 BTAI can participate.
        /// Failed calls still pay the normal transaction fee.
        #[pallet::call_index(7)]
        #[pallet::weight((T::WeightInfo::reveal_proof(), Pays::No))]
        pub fn reveal_proof(
            origin: OriginFor<T>,
            merkle_root: T::Hash,
            loss_before: u64,
            loss_after: u64,
            gradient: Gradient<T>,
            iterations: u64,
            nonce: u64,
            model_cid: Cid<T>,
        ) -> DispatchResultWithPostInfo {
            Self::do_reveal_proof(
                origin,
                merkle_root,
                loss_before,
                loss_after,
                gradient,
                iterations,
                nonce,
                model_cid,
            )
            .map_err(Self::pays_fee_on_error)?;
            Ok(Pays::No.into())
        }

        /// Validator verification of a revealed proof using on-chain gradient cosine similarity.
        ///
        /// The caller must be a registered validator and must not be the miner. Similarity is
        /// recomputed from the stored miner `gradient` and the validator's attested sketch.
        /// The proof is accepted when the score is at least the configured threshold (0.995)
        /// and the reported loss decreased.
        /// During the initial `BootstrapBlocks` Fair Launch window, successful calls
        /// are feeless (`Pays::No`) so a validator with 0 BTAI can verify the first rounds.
        /// Failed calls still pay the normal transaction fee.
        #[pallet::call_index(8)]
        #[pallet::weight((T::WeightInfo::verify_proof(), Pays::No))]
        pub fn verify_proof(
            origin: OriginFor<T>,
            miner: T::AccountId,
            gradient: Gradient<T>,
        ) -> DispatchResultWithPostInfo {
            Self::do_verify_proof(origin, miner, gradient).map_err(Self::pays_fee_on_error)?;
            Ok(Self::bootstrap_validator_pays().into())
        }

        /// Report a fraudulent proof during the 100-block coinbase maturity window.
        ///
        /// Only an already-verified proof may be challenged. A reporter sketch that merely
        /// differs from the stored miner sketch is not enough to slash. The claim is stored
        /// until an independent validator quorum confirms the reporter's recomputed gradient
        /// against the miner's reveal. If the reporter attests the honest miner sketch, the
        /// false reporter is slashed immediately.
        #[pallet::call_index(9)]
        #[pallet::weight(T::WeightInfo::report_fraud())]
        pub fn report_fraud(
            origin: OriginFor<T>,
            round: u64,
            miner: T::AccountId,
            gradient: Gradient<T>,
        ) -> DispatchResult {
            let reporter = ensure_signed(origin)?;
            Self::ensure_exact_gradient(&gradient)?;
            ensure!(
                Self::fraud_window_open(round),
                Error::<T>::FraudWindowClosed
            );
            ensure!(!FraudReported::<T>::get(round, &miner), Error::<T>::NoFraud);
            ensure!(
                !PendingFraud::<T>::contains_key(round, &miner),
                Error::<T>::NoFraud
            );

            let reveal = Reveals::<T>::get(round, &miner).ok_or(Error::<T>::NoFraud)?;
            ensure!(reveal.verified && reveal.valid, Error::<T>::NoFraud);
            Self::ensure_exact_gradient(&reveal.gradient)?;

            let similarity_ppm = Self::cosine_similarity_ppm(&reveal.gradient, &gradient);
            let loss_ok = reveal.loss_after < reveal.loss_before;
            let looks_valid = similarity_ppm >= T::SimilarityThresholdPpm::get() && loss_ok;
            if looks_valid {
                FraudReported::<T>::insert(round, &miner, true);
                Self::slash_false_reporter(&reporter);
                Self::deposit_event(Event::FalseFraudReport {
                    round,
                    miner,
                    reporter,
                });
                return Ok(());
            }

            PendingFraud::<T>::insert(
                round,
                &miner,
                FraudClaim {
                    reporter: reporter.clone(),
                    gradient,
                },
            );
            Self::deposit_event(Event::FraudClaimOpened {
                round,
                miner,
                reporter,
            });
            Ok(())
        }

        /// Answer the round honeypot/canary. Honest validators must reject the invalid proof.
        ///
        /// The validator submits an attested gradient sketch. If that sketch matches the canary
        /// payload above the similarity threshold, the lazy validator is slashed.
        /// During the initial `BootstrapBlocks` Fair Launch window, successful calls
        /// are feeless (`Pays::No`) so a validator with 0 BTAI can answer the first canaries.
        /// Failed calls still pay the normal transaction fee.
        #[pallet::call_index(11)]
        #[pallet::weight((T::WeightInfo::verify_canary(), Pays::No))]
        pub fn verify_canary(
            origin: OriginFor<T>,
            gradient: Gradient<T>,
        ) -> DispatchResultWithPostInfo {
            Self::do_verify_canary(origin, gradient).map_err(Self::pays_fee_on_error)?;
            Ok(Self::bootstrap_validator_pays().into())
        }

        /// Leave the validator set and recover the exact stored `ValidatorBond`.
        ///
        /// Miner registration is left untouched. Successful calls pay the normal
        /// transaction fee (`Pays::Yes`).
        #[pallet::call_index(13)]
        #[pallet::weight(T::WeightInfo::unregister_validator())]
        pub fn unregister_validator(origin: OriginFor<T>) -> DispatchResult {
            let who = ensure_signed(origin)?;
            let validator = Validators::<T>::take(&who).ok_or(Error::<T>::NotValidator)?;
            Self::unreserve_stored_bond(&who, validator.bonded);
            Self::deposit_event(Event::ValidatorUnregistered { validator: who });
            Ok(())
        }

        /// Register as an Aura/GRANDPA block producer and reserve `BlockProducerBond`.
        ///
        /// Requires verified `Session` keys (`Aura` + `GRANDPA`) already installed
        /// through `session.setKeys`. Isolated from GPU miner and proof-validator bonds.
        #[pallet::call_index(14)]
        #[pallet::weight(T::WeightInfo::register_block_producer())]
        pub fn register_block_producer(origin: OriginFor<T>) -> DispatchResult {
            let who = ensure_signed(origin)?;
            ensure!(
                !BlockProducers::<T>::contains_key(&who),
                Error::<T>::AlreadyBlockProducer
            );
            ensure!(
                !ProducerUnbonding::<T>::contains_key(&who),
                Error::<T>::UnbondingNotReady
            );
            ensure!(
                BlockProducerCount::<T>::get() < T::MaxRegisteredBlockProducers::get(),
                Error::<T>::BlockProducerSlotsFull
            );
            ensure!(
                T::SessionKeyOwner::has_session_keys(&who),
                Error::<T>::MissingSessionKeys
            );

            ensure!(
                !ChilledProducers::<T>::get(&who) && !JailedValidators::<T>::get(&who),
                Error::<T>::ProducerChilled
            );

            let bond = T::BlockProducerBond::get();
            T::Currency::reserve(&who, bond).map_err(|_| Error::<T>::InsufficientBond)?;
            BlockProducers::<T>::insert(
                &who,
                BlockProducerInfo {
                    bonded: bond,
                    active: true,
                },
            );
            ChilledProducers::<T>::remove(&who);
            BlockProducerCount::<T>::mutate(|c| *c = c.saturating_add(1));
            Self::insert_eligible_producer(&who);
            Self::deposit_event(Event::BlockProducerRegistered { producer: who });
            Ok(())
        }

        /// Leave future session selection immediately and start the two-session unbonding lock.
        #[pallet::call_index(15)]
        #[pallet::weight(T::WeightInfo::unregister_block_producer())]
        pub fn unregister_block_producer(origin: OriginFor<T>) -> DispatchResult {
            let who = ensure_signed(origin)?;
            let producer = BlockProducers::<T>::take(&who).ok_or(Error::<T>::NotBlockProducer)?;
            BlockProducerCount::<T>::mutate(|c| *c = c.saturating_sub(1));
            Self::remove_eligible_producer(&who);
            ChilledProducers::<T>::remove(&who);
            let unlock_at = frame_system::Pallet::<T>::block_number()
                .saturating_add(T::ProducerUnbondingBlocks::get());
            ProducerUnbonding::<T>::insert(&who, (producer.bonded, unlock_at));
            Self::deposit_event(Event::BlockProducerUnregistered { producer: who });
            Ok(())
        }

        /// Unlock the producer bond after two full sessions and after leaving the active set.
        #[pallet::call_index(16)]
        #[pallet::weight(T::WeightInfo::withdraw_block_producer_bond())]
        pub fn withdraw_block_producer_bond(origin: OriginFor<T>) -> DispatchResult {
            let who = ensure_signed(origin)?;
            let (bond, unlock_at) =
                ProducerUnbonding::<T>::get(&who).ok_or(Error::<T>::NoUnbondingBond)?;
            ensure!(
                frame_system::Pallet::<T>::block_number() >= unlock_at,
                Error::<T>::UnbondingNotReady
            );
            ensure!(
                !ActiveSessionProducers::<T>::get().iter().any(|p| p == &who),
                Error::<T>::ProducerStillActive
            );
            ProducerUnbonding::<T>::remove(&who);
            let unlocked = Self::unreserve_stored_bond(&who, bond);
            Self::deposit_event(Event::BlockProducerBondWithdrawn {
                producer: who,
                amount: unlocked,
            });
            Ok(())
        }
    }

    #[pallet::validate_unsigned]
    #[allow(deprecated)]
    impl<T: Config> ValidateUnsigned for Pallet<T> {
        type Call = Call<T>;

        fn validate_unsigned(_source: TransactionSource, call: &Self::Call) -> TransactionValidity {
            match call {
                Call::open_miner_account { who } => {
                    if OpenedMinerAccounts::<T>::get(who) {
                        return InvalidTransaction::Stale.into();
                    }
                    if OpenedMinerAccountCount::<T>::get() >= T::MaxOpenedMinerAccounts::get() {
                        return InvalidTransaction::ExhaustsResources.into();
                    }
                    Ok(ValidTransaction {
                        priority: 100,
                        requires: Vec::new(),
                        provides: {
                            let mut tags = Vec::new();
                            tags.push(("bitai-open", who).encode());
                            tags
                        },
                        longevity: 64,
                        propagate: true,
                    })
                }
                _ => InvalidTransaction::Call.into(),
            }
        }

        fn pre_dispatch(call: &Self::Call) -> Result<(), TransactionValidityError> {
            match call {
                Call::open_miner_account { who } => {
                    if OpenedMinerAccounts::<T>::get(who) {
                        return Err(InvalidTransaction::Stale.into());
                    }
                    Ok(())
                }
                _ => Err(InvalidTransaction::Call.into()),
            }
        }
    }

    impl<T: Config> Pallet<T> {
        /// Smooth emission: reward interpolates linearly toward the next halving.
        pub fn round_reward(round: u64) -> BalanceOf<T> {
            let initial = T::InitialRoundReward::get();
            let interval = T::HalvingIntervalRounds::get().max(1);
            let halvings = round / interval;
            if halvings >= 64 {
                return BalanceOf::<T>::zero();
            }

            let base = initial >> (halvings as u32);
            let remainder = round % interval;
            let half = base >> 1;
            let decay_span = base.saturating_sub(half);
            let decay = decay_span.saturating_mul(BalanceOf::<T>::unique_saturated_from(remainder))
                / BalanceOf::<T>::unique_saturated_from(interval);
            base.saturating_sub(decay)
        }

        pub fn proof_commitment(
            who: &T::AccountId,
            round: u64,
            merkle_root: &T::Hash,
            loss_before: u64,
            loss_after: u64,
            gradient: &Gradient<T>,
            iterations: u64,
            nonce: u64,
            model_cid: &Cid<T>,
        ) -> T::Hash {
            T::Hashing::hash_of(&(
                who,
                round,
                merkle_root,
                loss_before,
                loss_after,
                gradient,
                iterations,
                nonce,
                model_cid,
                RoundSeed::<T>::get(),
            ))
        }

        /// Objective work score from on-chain difficulty and the miner's registered GPU tier.
        /// Self-reported loss and iteration counts cannot inflate this value.
        fn score_work(tier: VramTier) -> u128 {
            let difficulty = Difficulty::<T>::get().max(1) as u128;
            difficulty.saturating_mul(tier.work_multiplier() as u128)
        }

        fn ensure_exact_gradient(gradient: &Gradient<T>) -> DispatchResult {
            ensure!(!gradient.is_empty(), Error::<T>::EmptyGradient);
            ensure!(
                gradient.len() as u32 == T::MaxGradientLen::get(),
                Error::<T>::InvalidGradientLen
            );
            Ok(())
        }

        fn ensure_miner_ready(
            who: &T::AccountId,
        ) -> Result<MinerInfo<BalanceOf<T>>, DispatchError> {
            let miner = Miners::<T>::get(who).ok_or(Error::<T>::NotMiner)?;
            ensure!(miner.active, Error::<T>::NotMiner);
            if BondRequired::<T>::get() {
                ensure!(!miner.bonded.is_zero(), Error::<T>::BondRequired);
            }
            Ok(miner)
        }

        fn ensure_validator_ready(
            who: &T::AccountId,
        ) -> Result<ValidatorInfo<BalanceOf<T>>, DispatchError> {
            ensure!(
                !SlashedValidators::<T>::get(who),
                Error::<T>::ValidatorSlashed
            );
            ensure!(
                !JailedValidators::<T>::get(who),
                Error::<T>::ValidatorJailed
            );
            let mut validator = Validators::<T>::get(who).ok_or(Error::<T>::NotValidator)?;
            if !validator.active {
                // Downtime never unregisters a proof validator. Reactivate leftover
                // v2.2.1 liveness records so the operator can resume immediately.
                validator.active = true;
                Validators::<T>::insert(who, validator.clone());
            }
            if BondRequired::<T>::get() && validator.bonded.is_zero() {
                validator.bonded = Self::reserve_validator_bond(who)?;
                Validators::<T>::insert(who, validator.clone());
            }
            Ok(validator)
        }

        /// 1 BTAI, derived from the configured top-tier `MinerBond` of 1,000 BTAI.
        pub fn one_btai() -> BalanceOf<T> {
            T::MinerBond::get() / BalanceOf::<T>::unique_saturated_from(1_000u128)
        }

        /// Staged miner bond for the current active miner count.
        ///
        /// - `0–99` miners: `1 * BTAI`
        /// - `100–2,047` miners: `100 * BTAI`
        /// - `2,048–4,095` miners: `1,000 * BTAI`
        pub fn current_miner_bond() -> BalanceOf<T> {
            let active = MinerCount::<T>::get();
            let unit = Self::one_btai();
            if active < MINER_BOND_TIER_MID_MINERS {
                unit
            } else if active < MINER_BOND_TIER_HIGH_MINERS {
                unit.saturating_mul(BalanceOf::<T>::unique_saturated_from(100u128))
            } else {
                T::MinerBond::get()
            }
        }

        fn reserve_bond(who: &T::AccountId) -> Result<BalanceOf<T>, DispatchError> {
            let bond = Self::current_miner_bond();
            T::Currency::reserve(who, bond).map_err(|_| Error::<T>::InsufficientBond)?;
            Ok(bond)
        }

        /// Unreserve a previously stored bond. Never panics: leftover reserve is ignored.
        fn unreserve_stored_bond(who: &T::AccountId, amount: BalanceOf<T>) -> BalanceOf<T> {
            if amount.is_zero() {
                return BalanceOf::<T>::zero();
            }
            let leftover = T::Currency::unreserve(who, amount);
            amount.saturating_sub(leftover)
        }

        fn reserve_validator_bond(who: &T::AccountId) -> Result<BalanceOf<T>, DispatchError> {
            let bond = T::ValidatorBond::get();
            T::Currency::reserve(who, bond).map_err(|_| Error::<T>::InsufficientBond)?;
            Ok(bond)
        }

        fn pays_fee_on_error(error: DispatchError) -> DispatchErrorWithPostInfo {
            DispatchErrorWithPostInfo {
                post_info: PostDispatchInfo {
                    actual_weight: None,
                    pays_fee: Pays::Yes,
                },
                error,
            }
        }

        /// Fair Launch bootstrap lasts for the first `BootstrapBlocks` (10,000 on Mainnet).
        fn in_fair_launch_bootstrap() -> bool {
            frame_system::Pallet::<T>::block_number() < T::BootstrapBlocks::get()
        }

        /// Validator bootstrap calls are feeless only while Fair Launch is still open.
        fn bootstrap_validator_pays() -> Pays {
            if Self::in_fair_launch_bootstrap() {
                Pays::No
            } else {
                Pays::Yes
            }
        }

        fn do_register_validator(origin: OriginFor<T>) -> DispatchResult {
            let who = ensure_signed(origin)?;
            ensure!(
                !Validators::<T>::contains_key(&who),
                Error::<T>::AlreadyValidator
            );
            ensure!(
                !SlashedValidators::<T>::get(&who),
                Error::<T>::ValidatorSlashed
            );
            ensure!(
                !JailedValidators::<T>::get(&who),
                Error::<T>::ValidatorJailed
            );

            let mut bonded = BalanceOf::<T>::zero();
            if BondRequired::<T>::get() {
                bonded = Self::reserve_validator_bond(&who)?;
            }

            Validators::<T>::insert(
                &who,
                ValidatorInfo {
                    bonded,
                    active: true,
                },
            );
            Self::deposit_event(Event::ValidatorRegistered { validator: who });
            Ok(())
        }

        fn do_verify_proof(
            origin: OriginFor<T>,
            miner: T::AccountId,
            gradient: Gradient<T>,
        ) -> DispatchResult {
            let validator = ensure_signed(origin)?;
            Self::ensure_validator_ready(&validator)?;
            ensure!(validator != miner, Error::<T>::SelfVerification);
            Self::ensure_exact_gradient(&gradient)?;

            let current = CurrentRound::<T>::get();
            let oldest = current.saturating_sub(8);
            for fraud_round in oldest..=current {
                if !Self::fraud_window_open(fraud_round) {
                    continue;
                }
                if let Some(reveal) = Reveals::<T>::get(fraud_round, &miner) {
                    if reveal.verified
                        && reveal.valid
                        && PendingFraud::<T>::contains_key(fraud_round, &miner)
                    {
                        return Self::confirm_fraud_claim(
                            fraud_round,
                            miner,
                            validator,
                            gradient,
                        );
                    }
                }
            }

            let round = current;
            Reveals::<T>::try_mutate(round, &miner, |maybe| -> DispatchResult {
                let reveal = maybe.as_mut().ok_or(Error::<T>::CannotVerify)?;
                ensure!(!reveal.verified, Error::<T>::CannotVerify);
                Self::ensure_exact_gradient(&reveal.gradient)?;

                let mut rejectors = ProofRejectors::<T>::get(round, &miner);
                ensure!(
                    !rejectors.iter().any(|who| who == &validator),
                    Error::<T>::AlreadyVoted
                );

                let similarity_ppm = Self::cosine_similarity_ppm(&reveal.gradient, &gradient);
                let loss_ok = reveal.loss_after < reveal.loss_before;
                let similar = similarity_ppm >= T::SimilarityThresholdPpm::get();

                if loss_ok && similar {
                    reveal.verified = true;
                    reveal.valid = true;
                    MinerWork::<T>::insert(round, &miner, reveal.work);
                    ValidatorWork::<T>::mutate(round, &validator, |c| *c = c.saturating_add(1));
                    CumulativeUsefulWork::<T>::mutate(|w| *w = w.saturating_add(reveal.work));
                    ProofApprover::<T>::insert(round, &miner, validator.clone());
                    Self::mix_round_proof_entropy(&reveal.merkle_root);
                    Self::deposit_event(Event::ProofVerified {
                        round,
                        miner: miner.clone(),
                        validator: validator.clone(),
                        similarity_ppm,
                    });
                    return Ok(());
                }

                rejectors
                    .try_push(validator.clone())
                    .map_err(|_| Error::<T>::Overflow)?;
                let reject_count = rejectors.len() as u32;
                ProofRejectors::<T>::insert(round, &miner, rejectors);
                Self::deposit_event(Event::ProofRejectRecorded {
                    round,
                    miner: miner.clone(),
                    validator: validator.clone(),
                    reject_count,
                });

                if reject_count >= PROOF_REJECT_QUORUM {
                    reveal.verified = true;
                    reveal.valid = false;
                    Self::slash_miner(&miner, None);
                    Self::deposit_event(Event::ProofRejected {
                        round,
                        miner: miner.clone(),
                        validator,
                    });
                }
                Ok(())
            })
        }

        fn confirm_fraud_claim(
            round: u64,
            miner: T::AccountId,
            validator: T::AccountId,
            gradient: Gradient<T>,
        ) -> DispatchResult {
            ensure!(
                Self::fraud_window_open(round),
                Error::<T>::FraudWindowClosed
            );
            let claim = PendingFraud::<T>::get(round, &miner).ok_or(Error::<T>::NoPendingFraud)?;
            ensure!(validator != claim.reporter, Error::<T>::SelfVerification);
            let reveal = Reveals::<T>::get(round, &miner).ok_or(Error::<T>::NoFraud)?;
            ensure!(reveal.verified && reveal.valid, Error::<T>::NoFraud);
            Self::ensure_exact_gradient(&claim.gradient)?;
            Self::ensure_exact_gradient(&reveal.gradient)?;

            let matches_reporter =
                Self::cosine_similarity_ppm(&claim.gradient, &gradient)
                    >= T::SimilarityThresholdPpm::get();
            let matches_miner = Self::cosine_similarity_ppm(&reveal.gradient, &gradient)
                >= T::SimilarityThresholdPpm::get();
            ensure!(matches_reporter && !matches_miner, Error::<T>::NoFraud);

            let mut confirmers = FraudConfirmers::<T>::get(round, &miner);
            ensure!(
                !confirmers.iter().any(|who| who == &validator),
                Error::<T>::AlreadyVoted
            );
            confirmers
                .try_push(validator.clone())
                .map_err(|_| Error::<T>::Overflow)?;
            let confirm_count = confirmers.len() as u32;
            FraudConfirmers::<T>::insert(round, &miner, confirmers);
            ValidatorWork::<T>::mutate(round, &validator, |c| *c = c.saturating_add(1));
            Self::deposit_event(Event::FraudClaimConfirmed {
                round,
                miner: miner.clone(),
                validator,
                confirm_count,
            });

            if confirm_count < FRAUD_CONFIRM_QUORUM {
                return Ok(());
            }

            Self::finalize_fraud_slash(round, miner, claim.reporter)
        }

        fn finalize_fraud_slash(
            round: u64,
            miner: T::AccountId,
            reporter: T::AccountId,
        ) -> DispatchResult {
            Reveals::<T>::try_mutate(round, &miner, |maybe| -> DispatchResult {
                let reveal = maybe.as_mut().ok_or(Error::<T>::NoFraud)?;
                reveal.valid = false;
                Ok(())
            })?;
            MinerWork::<T>::remove(round, &miner);
            PendingFraud::<T>::remove(round, &miner);
            FraudReported::<T>::insert(round, &miner, true);

            if let Some(approver) = ProofApprover::<T>::take(round, &miner) {
                Self::slash_validator(&approver);
            }

            let (reporter_reward, burned) = Self::slash_miner(&miner, Some(&reporter));
            Self::deposit_event(Event::FraudReported {
                round,
                miner,
                reporter,
                reporter_reward,
                burned,
            });
            Ok(())
        }

        fn do_verify_canary(origin: OriginFor<T>, gradient: Gradient<T>) -> DispatchResult {
            let validator = ensure_signed(origin)?;
            Self::ensure_validator_ready(&validator)?;
            Self::ensure_exact_gradient(&gradient)?;

            let canary = Canary::<T>::get().ok_or(Error::<T>::NoCanary)?;
            ensure!(canary.active, Error::<T>::NoCanary);
            Self::ensure_exact_gradient(&canary.gradient)?;

            let round = CurrentRound::<T>::get();
            ensure!(
                !CanaryVotes::<T>::get(round, &validator),
                Error::<T>::CanaryAlreadyVoted
            );
            CanaryVotes::<T>::insert(round, &validator, true);

            let similarity_ppm = Self::cosine_similarity_ppm(&canary.gradient, &gradient);
            let accepted = similarity_ppm >= T::SimilarityThresholdPpm::get();
            if accepted {
                let slashed = Self::slash_validator(&validator);
                Self::deposit_event(Event::CanaryAccepted {
                    round,
                    validator,
                    slashed,
                });
            } else {
                ValidatorWork::<T>::mutate(round, &validator, |c| *c = c.saturating_add(1));
                Self::deposit_event(Event::CanaryRejected { round, validator });
            }
            Ok(())
        }

        fn do_commit_proof(origin: OriginFor<T>, commitment: T::Hash) -> DispatchResult {
            let who = ensure_signed(origin)?;
            Self::ensure_miner_ready(&who)?;
            Self::consume_free_proof_slot(&who)?;

            let round = CurrentRound::<T>::get();
            ensure!(
                !Commits::<T>::contains_key(round, &who),
                Error::<T>::AlreadyCommitted
            );

            let now = frame_system::Pallet::<T>::block_number();
            Commits::<T>::insert(
                round,
                &who,
                CommitRecord {
                    commitment,
                    block: now,
                },
            );
            Self::deposit_event(Event::ProofCommitted { round, miner: who });
            Ok(())
        }

        fn do_reveal_proof(
            origin: OriginFor<T>,
            merkle_root: T::Hash,
            loss_before: u64,
            loss_after: u64,
            gradient: Gradient<T>,
            iterations: u64,
            nonce: u64,
            model_cid: Cid<T>,
        ) -> DispatchResult {
            let who = ensure_signed(origin)?;
            let miner = Self::ensure_miner_ready(&who)?;
            Self::consume_free_proof_slot(&who)?;

            let round = CurrentRound::<T>::get();
            ensure!(
                !Reveals::<T>::contains_key(round, &who),
                Error::<T>::AlreadyRevealed
            );

            let commit = Commits::<T>::get(round, &who).ok_or(Error::<T>::NoCommit)?;
            let now = frame_system::Pallet::<T>::block_number();
            ensure!(now > commit.block, Error::<T>::RevealTooEarly);

            Self::ensure_exact_gradient(&gradient)?;
            ensure!(loss_after < loss_before, Error::<T>::LossNotImproved);
            ensure!(
                iterations >= Difficulty::<T>::get(),
                Error::<T>::InsufficientWork
            );
            ensure!(!model_cid.is_empty(), Error::<T>::InvalidCid);

            let expected = Self::proof_commitment(
                &who,
                round,
                &merkle_root,
                loss_before,
                loss_after,
                &gradient,
                iterations,
                nonce,
                &model_cid,
            );
            ensure!(expected == commit.commitment, Error::<T>::InvalidReveal);

            let task = Tasks::<T>::get(CurrentTaskId::<T>::get()).ok_or(Error::<T>::UnknownTask)?;
            ensure!(
                miner.tier.work_multiplier() >= task.tier.work_multiplier(),
                Error::<T>::TierTooLow
            );

            let work = Self::score_work(miner.tier);
            Reveals::<T>::insert(
                round,
                &who,
                RevealRecord {
                    merkle_root,
                    loss_before,
                    loss_after,
                    gradient,
                    iterations,
                    work,
                    verified: false,
                    valid: false,
                    model_cid,
                },
            );
            MinerIdleRounds::<T>::insert(&who, 0);
            Self::deposit_event(Event::ProofRevealed {
                round,
                miner: who,
                work,
            });
            Ok(())
        }

        fn miner_has_open_obligations(who: &T::AccountId) -> bool {
            if !ImmatureBalance::<T>::get(who).is_zero() {
                return true;
            }
            let round = CurrentRound::<T>::get();
            if Commits::<T>::contains_key(round, who) {
                return true;
            }
            if let Some(reveal) = Reveals::<T>::get(round, who) {
                if !reveal.verified {
                    return true;
                }
            }
            false
        }

        /// Integer cosine similarity in parts-per-million, clamped to `[0, 1_000_000]`.
        /// Both sketches must be exactly `MaxGradientLen`; short or mismatched vectors score 0.
        pub fn cosine_similarity_ppm(left: &[i32], right: &[i32]) -> u32 {
            let expected = T::MaxGradientLen::get() as usize;
            if left.len() != expected || right.len() != expected {
                return 0;
            }
            let n = left.len();
            let mut dot: i128 = 0;
            let mut norm_l: u128 = 0;
            let mut norm_r: u128 = 0;
            for i in 0..n {
                let a = left[i] as i128;
                let b = right[i] as i128;
                dot = dot.saturating_add(a.saturating_mul(b));
                norm_l = norm_l.saturating_add((a.saturating_mul(a)) as u128);
                norm_r = norm_r.saturating_add((b.saturating_mul(b)) as u128);
            }
            if norm_l == 0 || norm_r == 0 {
                return if left[..n] == right[..n] {
                    SIMILARITY_SCALE
                } else {
                    0
                };
            }
            if dot <= 0 {
                return 0;
            }
            let denom = Self::isqrt_u128(norm_l).saturating_mul(Self::isqrt_u128(norm_r));
            if denom == 0 {
                return 0;
            }
            let ppm = (dot as u128).saturating_mul(SIMILARITY_SCALE as u128) / denom;
            ppm.min(SIMILARITY_SCALE as u128) as u32
        }

        fn isqrt_u128(n: u128) -> u128 {
            if n < 2 {
                return n;
            }
            let mut x0 = n / 2;
            let mut x1 = (x0 + n / x0) / 2;
            while x1 < x0 {
                x0 = x1;
                x1 = (x0 + n / x0) / 2;
            }
            x0
        }

        fn genesis_round_seed() -> T::Hash {
            let parent = frame_system::Pallet::<T>::parent_hash();
            let state = frame_system::Pallet::<T>::block_hash(BlockNumberFor::<T>::zero());
            T::Hashing::hash_of(&(b"bitai-genesis-round-seed".as_slice(), parent, state))
        }

        /// Default NYT genesis timestamp proof used when genesis omits a custom message.
        pub fn default_genesis_message() -> BoundedVec<u8, ConstU32<MAX_GENESIS_MESSAGE_LEN>> {
            BoundedVec::truncate_from(DEFAULT_GENESIS_MESSAGE.to_vec())
        }

        fn consume_free_proof_slot(who: &T::AccountId) -> DispatchResult {
            let now = frame_system::Pallet::<T>::block_number();
            Self::reset_rate_limit_if_needed(now);

            let (seen_block, mut used) = FreeProofsByAccount::<T>::get(who);
            if seen_block != now {
                used = 0;
            }
            ensure!(
                used < T::MaxFreeProofsPerAccountPerBlock::get(),
                Error::<T>::ProofRateLimited
            );
            let in_block = FreeProofsInBlock::<T>::get();
            ensure!(
                in_block < T::MaxFreeProofsPerBlock::get(),
                Error::<T>::ProofRateLimited
            );

            FreeProofsByAccount::<T>::insert(who, (now, used.saturating_add(1)));
            FreeProofsInBlock::<T>::put(in_block.saturating_add(1));
            Ok(())
        }

        fn reset_rate_limit_if_needed(n: BlockNumberFor<T>) {
            if RateLimitBlock::<T>::get() != n {
                RateLimitBlock::<T>::put(n);
                FreeProofsInBlock::<T>::put(0);
            }
        }

        fn fraud_window_open(round: u64) -> bool {
            let now = frame_system::Pallet::<T>::block_number();
            if let Some(settled) = RoundSettledAt::<T>::get(round) {
                now >= settled && now <= settled.saturating_add(T::CoinbaseMaturity::get())
            } else {
                false
            }
        }

        /// Slash a miner. When `reporter` is set, 50% of the seized amount is paid to the
        /// reporter and the rest is burned. Otherwise the whole amount is burned.
        fn slash_miner(
            who: &T::AccountId,
            reporter: Option<&T::AccountId>,
        ) -> (BalanceOf<T>, BalanceOf<T>) {
            let mut seized = BalanceOf::<T>::zero();
            if let Some(mut miner) = Miners::<T>::get(who) {
                let amount = miner.bonded;
                if !amount.is_zero() {
                    let (imbalance, _) = T::Currency::slash_reserved(who, amount);
                    seized = seized.saturating_add(imbalance.peek());
                    Self::distribute_slash(imbalance, reporter);
                    miner.bonded = BalanceOf::<T>::zero();
                    Self::deposit_event(Event::MinerSlashed {
                        miner: who.clone(),
                        amount,
                    });
                }
                if miner.active {
                    miner.active = false;
                    Self::decrement_active_miners();
                }
                Miners::<T>::insert(who, miner);
            }

            let immature = ImmatureBalance::<T>::get(who);
            if !immature.is_zero() {
                let (imbalance, _) = T::Currency::slash(who, immature);
                seized = seized.saturating_add(imbalance.peek());
                Self::distribute_slash(imbalance, reporter);
                ImmatureBalance::<T>::insert(who, BalanceOf::<T>::zero());
                T::Currency::remove_lock(COINBASE_LOCK_ID, who);
            }

            Self::split_slash_amounts(seized, reporter.is_some())
        }

        fn slash_validator(who: &T::AccountId) -> BalanceOf<T> {
            Self::slash_and_jail(who, JailReason::CanaryFailure)
        }

        /// Slash a validator bond, jail the operator, and drop them from the next session.
        pub fn slash_and_jail(who: &T::AccountId, reason: JailReason) -> BalanceOf<T> {
            SlashedValidators::<T>::insert(who, true);
            JailedValidators::<T>::insert(who, true);
            let round = CurrentRound::<T>::get();
            ValidatorWork::<T>::remove(round, who);

            let mut slashed = BalanceOf::<T>::zero();
            if let Some(mut validator) = Validators::<T>::get(who) {
                let reserved = validator.bonded;
                if !reserved.is_zero() {
                    let (imbalance, _) = T::Currency::slash_reserved(who, reserved);
                    slashed = slashed.saturating_add(imbalance.peek());
                    drop(imbalance);
                    validator.bonded = BalanceOf::<T>::zero();
                }
                validator.active = false;
                Validators::<T>::insert(who, validator);
            }

            if slashed.is_zero() {
                let bond = T::ValidatorBond::get();
                let free = T::Currency::free_balance(who);
                let amount = bond.min(free);
                if !amount.is_zero() {
                    let (imbalance, _) = T::Currency::slash(who, amount);
                    slashed = imbalance.peek();
                    drop(imbalance);
                }
            }
            Self::deposit_event(Event::ValidatorSlashed {
                validator: who.clone(),
                amount: slashed,
            });
            Self::deposit_event(Event::ValidatorJailed {
                validator: who.clone(),
                reason,
            });
            slashed
        }

        /// Slash and jail a validator caught signing conflicting blocks or votes.
        /// Also chills and slashes a matching block-producer bond so the offender
        /// cannot re-enter Aura/GRANDPA rotation at the next session.
        pub fn slash_equivocating_validator(who: &T::AccountId) -> BalanceOf<T> {
            let validator_slash = Self::slash_and_jail(who, JailReason::Equivocation);
            validator_slash.saturating_add(Self::slash_equivocating_producer(who))
        }

        /// Build the permissionless session producer set.
        ///
        /// Fewer than `MinMultiAuthorityQuorum` eligible producers keep the single
        /// fallback authority. Four to twenty activate every eligible producer.
        /// More than twenty sample twenty via a deterministic partial Fisher-Yates shuffle.
        /// After multi-authority mode starts, the set stays multi until eligible
        /// producers drop below `MultiAuthorityExitQuorum`.
        /// The authority set is never emptied.
        pub fn session_validators() -> Vec<T::AccountId> {
            Self::plan_session_producers(
                T::ConsensusBridge::current_session_index().saturating_add(1),
                RoundProofEntropy::<T>::get(),
            )
        }

        /// Declared upper bound for reading the dense eligible-producer index.
        pub fn session_planning_weight() -> Weight {
            T::WeightInfo::session_planning(T::MaxRegisteredBlockProducers::get())
        }

        fn should_use_multi_authority(eligible_len: u32) -> bool {
            if MultiAuthorityActive::<T>::get() || SessionStartedMultiAuthority::<T>::get() {
                eligible_len >= T::MultiAuthorityExitQuorum::get()
            } else {
                eligible_len >= T::MinMultiAuthorityQuorum::get()
            }
        }

        fn plan_session_producers(session: u32, entropy: T::Hash) -> Vec<T::AccountId> {
            let eligible = Self::eligible_block_producers();
            let planned = if !Self::should_use_multi_authority(eligible.len() as u32) {
                Self::fallback_authority_account()
                    .map(|account| vec![account])
                    .unwrap_or_default()
            } else {
                Self::select_active_producers(eligible, session, entropy)
            };
            Self::ensure_non_empty_authority_set(planned)
        }

        fn slash_false_reporter(who: &T::AccountId) {
            if Validators::<T>::contains_key(who) {
                Self::slash_validator(who);
                return;
            }
            let bond = T::ValidatorBond::get();
            let free = T::Currency::free_balance(who);
            let amount = bond.min(free);
            if !amount.is_zero() {
                let (imbalance, _) = T::Currency::slash(who, amount);
                drop(imbalance);
            }
        }

        fn distribute_slash(
            imbalance: <T::Currency as Currency<T::AccountId>>::NegativeImbalance,
            reporter: Option<&T::AccountId>,
        ) {
            if let Some(reporter) = reporter {
                let total = imbalance.peek();
                let share = T::ReporterSharePercent::get().min(100);
                let reporter_cut = total
                    .saturating_mul(BalanceOf::<T>::unique_saturated_from(share as u128))
                    / BalanceOf::<T>::unique_saturated_from(100u128);
                let (to_reporter, to_burn) = imbalance.split(reporter_cut);
                T::Currency::resolve_creating(reporter, to_reporter);
                drop(to_burn);
            } else {
                drop(imbalance);
            }
        }

        fn split_slash_amounts(
            seized: BalanceOf<T>,
            has_reporter: bool,
        ) -> (BalanceOf<T>, BalanceOf<T>) {
            if !has_reporter || seized.is_zero() {
                return (BalanceOf::<T>::zero(), seized);
            }
            let share = T::ReporterSharePercent::get().min(100);
            let reporter_cut = seized
                .saturating_mul(BalanceOf::<T>::unique_saturated_from(share as u128))
                / BalanceOf::<T>::unique_saturated_from(100u128);
            (reporter_cut, seized.saturating_sub(reporter_cut))
        }

        fn cid_from_bytes(bytes: &[u8]) -> Cid<T> {
            Cid::<T>::truncate_from(bytes.to_vec())
        }

        fn cid_is_safe(cid: &Cid<T>) -> bool {
            let bytes = cid.as_slice();
            if bytes.windows(4).any(|w| w.eq_ignore_ascii_case(b".pkl")) {
                return false;
            }
            if bytes.windows(7).any(|w| w.eq_ignore_ascii_case(b".pickle")) {
                return false;
            }
            if bytes
                .windows(11)
                .any(|w| w.eq_ignore_ascii_case(b"javascript:"))
            {
                return false;
            }
            true
        }

        fn install_fallback_task() {
            if Tasks::<T>::contains_key(0) {
                return;
            }
            Tasks::<T>::insert(
                0,
                TaskInfo {
                    owner: None,
                    model_cid: Self::cid_from_bytes(
                        b"bafybeigdyrzt5sfp7udm7hu76uh7y26nf3efuylqabf3oclgtqy55fbzdi",
                    ),
                    data_cid: Self::cid_from_bytes(
                        b"bafybeihdwdcefgh4dqkjv67uzcmw7ojee6xedzdetojuzjevtenxquvyku",
                    ),
                    tier: VramTier::Tier1,
                    paid: false,
                    active: true,
                    bounty: BalanceOf::<T>::zero(),
                    remaining_bounty: BalanceOf::<T>::zero(),
                    epochs: 0,
                    remaining_epochs: 0,
                },
            );
        }

        fn assign_round_task() {
            if ActivePaidTasks::<T>::get() == 0 {
                Self::install_fallback_task();
                CurrentTaskId::<T>::put(0);
                FallbackActive::<T>::put(true);
            } else {
                FallbackActive::<T>::put(false);
                let mut chosen = 0u64;
                for (id, task) in Tasks::<T>::iter() {
                    if task.paid && task.active {
                        chosen = id;
                        break;
                    }
                }
                CurrentTaskId::<T>::put(chosen);
            }
        }

        fn install_canary() {
            let seed = RoundSeed::<T>::get();
            let hashed = T::Hashing::hash_of(&(b"bitai-canary", seed, CurrentRound::<T>::get()));
            let bytes = hashed.as_ref();
            let loss_before = 1_000u64.saturating_add(bytes.first().copied().unwrap_or(1) as u64);
            // Invalid honeypot: reported loss does not improve.
            let loss_after =
                loss_before.saturating_add(1 + bytes.get(1).copied().unwrap_or(1) as u64);
            let mut gradient = Vec::new();
            let lanes = T::MaxGradientLen::get();
            for i in 0..lanes {
                let lane = T::Hashing::hash_of(&(b"bitai-canary-lane".as_slice(), hashed, i));
                let lane_bytes = lane.as_ref();
                let raw = i32::from_le_bytes([
                    lane_bytes.first().copied().unwrap_or(0),
                    lane_bytes.get(1).copied().unwrap_or(0),
                    lane_bytes.get(2).copied().unwrap_or(0),
                    lane_bytes.get(3).copied().unwrap_or(0),
                ]);
                gradient.push(raw);
            }
            let gradient = Gradient::<T>::truncate_from(gradient);
            Canary::<T>::put(CanaryChallenge {
                merkle_root: hashed,
                loss_before,
                loss_after,
                gradient,
                active: true,
            });
            Self::deposit_event(Event::CanaryInstalled {
                round: CurrentRound::<T>::get(),
            });
        }

        fn maybe_activate_bond(n: BlockNumberFor<T>) {
            if !BondRequired::<T>::get() && n >= T::BootstrapBlocks::get() {
                BondRequired::<T>::put(true);
                Self::deposit_event(Event::BondRequirementActivated { block: n });
            }
        }

        fn start_next_round(n: BlockNumberFor<T>) {
            let finished = CurrentRound::<T>::get();
            let next = finished.saturating_add(1);
            CurrentRound::<T>::put(next);
            RoundStartBlock::<T>::put(n);
            RoundSeed::<T>::put(frame_system::Pallet::<T>::parent_hash());
            Self::assign_round_task();
            Self::install_canary();
            if FallbackActive::<T>::get() {
                Self::deposit_event(Event::FallbackTaskActivated { round: next });
            }

            let interval = T::DaaIntervalRounds::get().max(1);
            if next.is_multiple_of(interval) {
                Self::adjust_difficulty(next);
            }
        }

        fn prune_round(round: u64) {
            if RoundPruned::<T>::get(round) {
                return;
            }
            let _ = Commits::<T>::clear_prefix(round, u32::MAX, None);
            let _ = Reveals::<T>::clear_prefix(round, u32::MAX, None);
            let _ = MinerWork::<T>::clear_prefix(round, u32::MAX, None);
            let _ = ValidatorWork::<T>::clear_prefix(round, u32::MAX, None);
            let _ = ProofApprover::<T>::clear_prefix(round, u32::MAX, None);
            let _ = CanaryVotes::<T>::clear_prefix(round, u32::MAX, None);
            let _ = FraudReported::<T>::clear_prefix(round, u32::MAX, None);
            let _ = ProofRejectors::<T>::clear_prefix(round, u32::MAX, None);
            let _ = PendingFraud::<T>::clear_prefix(round, u32::MAX, None);
            let _ = FraudConfirmers::<T>::clear_prefix(round, u32::MAX, None);
            RoundPruned::<T>::insert(round, true);
        }

        fn prune_expired_rounds(n: BlockNumberFor<T>) {
            let current = CurrentRound::<T>::get();
            let start = current.saturating_sub(8);
            for round in start..current {
                if RoundPruned::<T>::get(round) {
                    continue;
                }
                if let Some(settled) = RoundSettledAt::<T>::get(round) {
                    if n > settled.saturating_add(T::CoinbaseMaturity::get()) {
                        Self::prune_round(round);
                    }
                }
            }
        }

        fn finalize_round() {
            let round = CurrentRound::<T>::get();
            if RoundSettledAt::<T>::contains_key(round) {
                return;
            }
            let now = frame_system::Pallet::<T>::block_number();
            RoundSettledAt::<T>::insert(round, now);
            Self::note_round_activity_and_evict_idle(round);

            let mut miners: Vec<(T::AccountId, u128)> =
                MinerWork::<T>::iter_prefix(round).collect();
            miners.sort_by_key(|item| core::cmp::Reverse(item.1));

            let max_slots = T::MaxMinerSlots::get() as usize;
            if miners.len() > max_slots {
                miners.truncate(max_slots);
            }

            let completions = miners.len() as u32;
            DaaCompletions::<T>::mutate(|c| *c = c.saturating_add(completions));

            let (best_miner, best_work, best_cid) = Self::best_model_of_round(round, &miners);
            if let (Some(miner), Some(cid)) = (best_miner.clone(), best_cid.clone()) {
                BestModelCid::<T>::insert(round, cid.clone());
                Self::deposit_event(Event::BestModelPublished {
                    round,
                    miner,
                    model_cid: cid,
                    work: best_work,
                });
            }

            let published_cid = best_cid.unwrap_or_default();

            Self::settle_paid_task(&miners);

            if miners.is_empty() {
                Self::deposit_event(Event::RoundSettled {
                    round,
                    miner_reward: BalanceOf::<T>::zero(),
                    validator_reward: BalanceOf::<T>::zero(),
                    founder_reward: BalanceOf::<T>::zero(),
                    rewarded_miners: 0,
                    best_model_cid: published_cid,
                });
                return;
            }

            let total_reward = Self::capped_reward(Self::round_reward(round));
            if total_reward.is_zero() {
                Self::deposit_event(Event::RoundSettled {
                    round,
                    miner_reward: BalanceOf::<T>::zero(),
                    validator_reward: BalanceOf::<T>::zero(),
                    founder_reward: BalanceOf::<T>::zero(),
                    rewarded_miners: 0,
                    best_model_cid: published_cid,
                });
                return;
            }

            let miner_pool = Self::percent(total_reward, T::MinerRewardPercent::get());
            let validator_pool = Self::percent(total_reward, T::ValidatorRewardPercent::get());
            let founder_pool = Self::percent(total_reward, T::FounderRewardPercent::get());

            let total_work: u128 = miners.iter().map(|(_, w)| *w).sum();
            if total_work > 0 {
                for (miner, work) in miners.iter() {
                    let share = Self::proportion(miner_pool, *work, total_work);
                    Self::mint_immature(miner, share);
                }
            }

            let canary_active = Canary::<T>::get().map(|c| c.active).unwrap_or(false);
            let validators: Vec<(T::AccountId, u32)> =
                ValidatorWork::<T>::iter_prefix(round).collect();
            let honest: Vec<(T::AccountId, u32)> = validators
                .into_iter()
                .filter(|(who, _)| {
                    !SlashedValidators::<T>::get(who)
                        && Validators::<T>::get(who).map(|v| v.active).unwrap_or(false)
                        && (!canary_active || CanaryVotes::<T>::get(round, who))
                })
                .collect();
            let total_validations: u32 = honest.iter().map(|(_, c)| *c).sum();
            if total_validations > 0 {
                for (validator, count) in honest.iter() {
                    let share =
                        Self::proportion(validator_pool, *count as u128, total_validations as u128);
                    Self::mint_immature(validator, share);
                }
            }

            let (author_pool, maintenance_pool) = Self::split_maintenance_reward(founder_pool);
            Self::pay_round_authors(round, author_pool);
            Self::mint_immature(&T::FounderAccount::get(), maintenance_pool);

            Self::deposit_event(Event::RoundSettled {
                round,
                miner_reward: miner_pool,
                validator_reward: validator_pool,
                founder_reward: founder_pool,
                rewarded_miners: completions,
                best_model_cid: published_cid,
            });
        }

        fn best_model_of_round(
            round: u64,
            miners: &[(T::AccountId, u128)],
        ) -> (Option<T::AccountId>, u128, Option<Cid<T>>) {
            let Some((miner, work)) = miners.first() else {
                return (None, 0, None);
            };
            let cid = Reveals::<T>::get(round, miner).map(|r| r.model_cid);
            (Some(miner.clone()), *work, cid)
        }

        fn adjust_difficulty(round: u64) {
            let old = Difficulty::<T>::get().max(1);
            let actual = DaaCompletions::<T>::get().max(1) as u64;
            let target = (T::DaaTargetCompletions::get() as u64)
                .saturating_mul(T::DaaIntervalRounds::get().max(1))
                .max(1);

            // Bitcoin-style clamp: difficulty cannot move more than 4x in one window.
            let mut new = old.saturating_mul(actual) / target;
            let max = old.saturating_mul(4);
            let min = (old / 4).max(1);
            if new > max {
                new = max;
            }
            if new < min {
                new = min;
            }

            Difficulty::<T>::put(new);
            DaaCompletions::<T>::put(0);
            Self::deposit_event(Event::DifficultyAdjusted { round, old, new });
        }

        fn capped_reward(requested: BalanceOf<T>) -> BalanceOf<T> {
            let issuance = T::Currency::total_issuance();
            let remaining = T::MaxSupply::get().saturating_sub(issuance);
            requested.min(remaining)
        }

        fn mint_immature(who: &T::AccountId, amount: BalanceOf<T>) {
            if amount.is_zero() {
                return;
            }
            let mintable = Self::capped_reward(amount);
            if mintable.is_zero() {
                return;
            }

            let _ = T::Currency::deposit_creating(who, mintable);
            ImmatureBalance::<T>::mutate(who, |locked| {
                *locked = locked.saturating_add(mintable);
                T::Currency::set_lock(
                    COINBASE_LOCK_ID,
                    who,
                    *locked,
                    WithdrawReasons::TRANSFER | WithdrawReasons::RESERVE,
                );
            });

            let unlock_at = frame_system::Pallet::<T>::block_number()
                .saturating_add(T::CoinbaseMaturity::get());
            PendingUnlocks::<T>::mutate(unlock_at, |outputs| {
                if outputs
                    .try_push(ImmatureOutput {
                        who: who.clone(),
                        amount: mintable,
                    })
                    .is_err()
                {
                    let later = unlock_at.saturating_add(1u32.unique_saturated_into());
                    PendingUnlocks::<T>::mutate(later, |next| {
                        let _ = next.try_push(ImmatureOutput {
                            who: who.clone(),
                            amount: mintable,
                        });
                    });
                }
            });
        }

        fn unlock_matured(n: BlockNumberFor<T>) {
            let outputs = PendingUnlocks::<T>::take(n);
            for output in outputs {
                ImmatureBalance::<T>::mutate(&output.who, |locked| {
                    *locked = locked.saturating_sub(output.amount);
                    if locked.is_zero() {
                        T::Currency::remove_lock(COINBASE_LOCK_ID, &output.who);
                    } else {
                        T::Currency::set_lock(
                            COINBASE_LOCK_ID,
                            &output.who,
                            *locked,
                            WithdrawReasons::TRANSFER | WithdrawReasons::RESERVE,
                        );
                    }
                });
                Self::deposit_event(Event::CoinbaseMatured {
                    who: output.who,
                    amount: output.amount,
                });
            }
        }

        fn percent(amount: BalanceOf<T>, pct: u32) -> BalanceOf<T> {
            amount.saturating_mul(BalanceOf::<T>::unique_saturated_from(pct as u128))
                / BalanceOf::<T>::unique_saturated_from(100u128)
        }

        fn proportion(amount: BalanceOf<T>, part: u128, total: u128) -> BalanceOf<T> {
            if total == 0 {
                return BalanceOf::<T>::zero();
            }
            let amount_u: u128 = amount.saturated_into();
            let share = amount_u.saturating_mul(part) / total;
            BalanceOf::<T>::unique_saturated_from(share)
        }

        fn refund_remaining_bounty(
            task_id: u64,
            task: &mut TaskInfo<T::AccountId, BalanceOf<T>, T::MaxCidLen>,
        ) {
            let Some(owner) = task.owner.clone() else {
                return;
            };
            if task.remaining_bounty.is_zero() {
                return;
            }
            let amount = task.remaining_bounty;
            let leftover = T::Currency::unreserve(&owner, amount);
            let refunded = amount.saturating_sub(leftover);
            task.remaining_bounty = leftover;
            if !refunded.is_zero() {
                Self::deposit_event(Event::TaskBountyRefunded {
                    task_id,
                    owner,
                    amount: refunded,
                });
            }
        }

        fn ensure_account_exists(who: &T::AccountId) {
            let account = frame_system::Account::<T>::get(who);
            if account.providers.is_zero() && account.sufficients.is_zero() {
                let _ = frame_system::Pallet::<T>::inc_sufficients(who);
            }
        }

        fn pay_from_escrow(
            owner: &T::AccountId,
            miner: &T::AccountId,
            amount: BalanceOf<T>,
        ) -> BalanceOf<T> {
            if amount.is_zero() {
                return BalanceOf::<T>::zero();
            }
            let leftover = T::Currency::unreserve(owner, amount);
            let unlocked = amount.saturating_sub(leftover);
            if unlocked.is_zero() {
                return BalanceOf::<T>::zero();
            }
            Self::ensure_account_exists(miner);
            if T::Currency::transfer(owner, miner, unlocked, ExistenceRequirement::AllowDeath)
                .is_err()
            {
                let _ = T::Currency::reserve(owner, unlocked);
                return BalanceOf::<T>::zero();
            }
            unlocked
        }

        fn distribute_bounty(
            task_id: u64,
            owner: &T::AccountId,
            payout: BalanceOf<T>,
            miners: &[(T::AccountId, u128)],
        ) -> BalanceOf<T> {
            let total_work: u128 = miners.iter().map(|(_, work)| *work).sum();
            if payout.is_zero() || miners.is_empty() || total_work == 0 {
                return BalanceOf::<T>::zero();
            }

            let mut paid = BalanceOf::<T>::zero();
            let mut remaining = payout;
            for (index, (miner, work)) in miners.iter().enumerate() {
                let share = if index + 1 == miners.len() {
                    remaining
                } else {
                    Self::proportion(payout, *work, total_work).min(remaining)
                };
                let sent = Self::pay_from_escrow(owner, miner, share);
                if !sent.is_zero() {
                    Self::deposit_event(Event::TaskBountyPaid {
                        task_id,
                        miner: miner.clone(),
                        amount: sent,
                    });
                }
                paid = paid.saturating_add(sent);
                remaining = remaining.saturating_sub(sent);
            }
            paid
        }

        /// Reset idle counters for miners that revealed this round, then evict
        /// anyone with 10 consecutive rounds and no `reveal_proof`.
        fn note_round_activity_and_evict_idle(round: u64) {
            let miners: Vec<T::AccountId> = Miners::<T>::iter_keys().collect();
            for who in miners {
                let Some(miner) = Miners::<T>::get(&who) else {
                    continue;
                };
                if !miner.active {
                    continue;
                }
                if Reveals::<T>::contains_key(round, &who) {
                    MinerIdleRounds::<T>::insert(&who, 0);
                    continue;
                }
                let idle = MinerIdleRounds::<T>::get(&who).saturating_add(1);
                if idle >= INACTIVITY_EVICTION_ROUNDS {
                    Self::evict_idle_miner(&who);
                } else {
                    MinerIdleRounds::<T>::insert(&who, idle);
                }
            }
        }

        fn evict_idle_miner(who: &T::AccountId) {
            let Some(miner) = Miners::<T>::take(who) else {
                return;
            };
            let unreserved = Self::unreserve_stored_bond(who, miner.bonded);
            MinerIdleRounds::<T>::remove(who);
            if miner.active {
                Self::decrement_active_miners();
            }
            Self::deposit_event(Event::MinerEvicted {
                miner: who.clone(),
                unreserved,
            });
            Self::deposit_event(Event::MinerUnregistered { miner: who.clone() });
        }

        fn increment_active_miners() {
            MinerCount::<T>::mutate(|c| *c = c.saturating_add(1));
            ActiveMiners::<T>::put(MinerCount::<T>::get());
        }

        fn decrement_active_miners() {
            MinerCount::<T>::mutate(|c| *c = c.saturating_sub(1));
            ActiveMiners::<T>::put(MinerCount::<T>::get());
        }

        /// Rebuild `MinerCount` and `ActiveMiners` from active `Miners` records.
        pub fn sync_active_miner_counts() -> u32 {
            let active = Miners::<T>::iter()
                .filter(|(_, miner)| miner.active)
                .count() as u32;
            MinerCount::<T>::put(active);
            ActiveMiners::<T>::put(active);
            active
        }

        /// Idempotent v2.2 / v2.2.1 / v2.2.2 migration: v2.1 bond refunds, fallback
        /// capture, eligible-producer index rebuild, 100-block unbonding rewrite,
        /// and a one-time clear of downtime `JailedValidators`.
        pub fn migrate_v22() -> Weight {
            let mut weight = Self::migrate_v2_refund_excess_bonds();
            weight = weight.saturating_add(Self::migrate_v22_fallback_authority());
            weight = weight.saturating_add(Self::migrate_v221_indexes_and_unbonding());
            weight = weight.saturating_add(Self::migrate_v222_clear_jailed_validators());
            if Pallet::<T>::on_chain_storage_version() < STORAGE_VERSION
                && JailedValidators::<T>::iter_keys().next().is_none()
            {
                STORAGE_VERSION.put::<Pallet<T>>();
                weight = weight.saturating_add(T::DbWeight::get().reads_writes(1, 1));
            }
            weight
        }

        /// Clear every `JailedValidators` entry and restore non-slashed proof
        /// validators so a PC that went offline can resume immediately.
        /// Bounded by `MAX_JAIL_MIGRATION_BATCH` so the pass stays inside block weight.
        pub fn migrate_v222_clear_jailed_validators() -> Weight {
            if Pallet::<T>::on_chain_storage_version() >= STORAGE_VERSION {
                return T::DbWeight::get().reads(1);
            }

            let limit = MAX_JAIL_MIGRATION_BATCH as usize;
            let jailed: Vec<T::AccountId> = JailedValidators::<T>::iter_keys().take(limit).collect();
            let mut reads = 2u64;
            let mut writes = 0u64;
            for who in jailed.iter() {
                reads = reads.saturating_add(3);
                if !SlashedValidators::<T>::get(who) {
                    if let Some(mut validator) = Validators::<T>::get(who) {
                        if !validator.active {
                            validator.active = true;
                            Validators::<T>::insert(who, validator);
                            writes = writes.saturating_add(1);
                        }
                    }
                }
                JailedValidators::<T>::remove(who);
                writes = writes.saturating_add(1);
            }
            T::DbWeight::get().reads_writes(reads, writes)
        }

        /// Capture live Aura/GRANDPA keys and seed empty `pallet_session` storage.
        /// Recapture when the stored GRANDPA key is still the genesis placeholder.
        pub fn migrate_v22_fallback_authority() -> Weight {
            if let Some(existing) = FallbackAuthority::<T>::get() {
                let placeholder = existing.grandpa == [0u8; 32]
                    || !T::SessionKeyOwner::has_session_keys(&existing.account);
                if !placeholder {
                    let resolved = Self::resolve_fallback_account(&existing);
                    if resolved != existing.account {
                        FallbackAuthority::<T>::put(FallbackAuthorityRecord {
                            account: resolved.clone(),
                            aura: existing.aura,
                            grandpa: existing.grandpa,
                        });
                        Self::deposit_event(Event::FallbackAuthorityCaptured { producer: resolved });
                        return T::DbWeight::get().reads_writes(2, 1);
                    }
                    return T::DbWeight::get().reads(1);
                }
            }

            if let Some((account, aura, grandpa)) = T::ConsensusBridge::snapshot_live_authorities() {
                FallbackAuthority::<T>::put(FallbackAuthorityRecord {
                    account: account.clone(),
                    aura,
                    grandpa,
                });
                let session_index = T::ConsensusBridge::current_session_index();
                T::ConsensusBridge::seed_session_if_empty(&account, aura, grandpa, session_index);
                if ActiveSessionProducers::<T>::get().is_empty() {
                    let bounded =
                        BoundedVec::<T::AccountId, T::MaxActiveBlockProducers>::truncate_from(vec![
                            account.clone(),
                        ]);
                    ActiveSessionProducers::<T>::put(bounded.clone());
                    SessionStartProducers::<T>::put(bounded);
                    SessionStartedMultiAuthority::<T>::put(false);
                }
                Self::deposit_event(Event::FallbackAuthorityCaptured { producer: account });
                return T::DbWeight::get().reads_writes(4, 6);
            }

            if FallbackAuthority::<T>::get().is_some() {
                return T::DbWeight::get().reads(2);
            }

            if let Some(account) = GenesisAuthorities::<T>::get().into_iter().next() {
                let mut aura = [0u8; 32];
                let encoded = account.encode();
                let len = encoded.len().min(32);
                aura[..len].copy_from_slice(&encoded[..len]);
                FallbackAuthority::<T>::put(FallbackAuthorityRecord {
                    account: account.clone(),
                    aura,
                    grandpa: [0u8; 32],
                });
                Self::deposit_event(Event::FallbackAuthorityCaptured { producer: account });
                return T::DbWeight::get().reads_writes(2, 1);
            }

            T::DbWeight::get().reads(2)
        }

        fn migrate_v221_indexes_and_unbonding() -> Weight {
            if Pallet::<T>::on_chain_storage_version() >= STORAGE_VERSION_V221 {
                return T::DbWeight::get().reads(1);
            }
            Self::rebuild_eligible_producer_index();
            let now = frame_system::Pallet::<T>::block_number();
            let unlock_at = now.saturating_add(T::ProducerUnbondingBlocks::get());
            let keys: Vec<T::AccountId> = ProducerUnbonding::<T>::iter_keys().collect();
            let mut writes = 1u64;
            for who in keys {
                writes = writes.saturating_add(1);
                let hashed = ProducerUnbonding::<T>::hashed_key_for(&who);
                let Some(raw) = frame_support::storage::unhashed::get_raw(&hashed) else {
                    continue;
                };
                let Some((bond, unlock)) = Self::decode_producer_unbonding(&raw) else {
                    continue;
                };
                // Session-index leftovers from v2.2 decode as small block numbers.
                // Rewrite every in-flight lock to a full 100-block window, and
                // always persist the new `(Balance, BlockNumber)` encoding.
                let rewritten = if unlock < unlock_at { unlock_at } else { unlock };
                if raw != (bond, rewritten).encode() {
                    ProducerUnbonding::<T>::insert(&who, (bond, rewritten));
                }
            }
            T::DbWeight::get().reads_writes(
                writes.saturating_add(T::MaxRegisteredBlockProducers::get() as u64),
                writes.saturating_add(T::MaxRegisteredBlockProducers::get() as u64),
            )
        }

        /// Idempotent v2.1 migration: refund excess miner/validator bonds and bump storage.
        pub fn migrate_v2_refund_excess_bonds() -> Weight {
            let on_chain = Pallet::<T>::on_chain_storage_version();
            if on_chain >= StorageVersion::new(4) {
                return T::DbWeight::get().reads(1);
            }

            Self::sync_active_miner_counts();
            let miner_target = Self::current_miner_bond();
            let miners: Vec<(T::AccountId, MinerInfo<BalanceOf<T>>)> =
                Miners::<T>::iter().collect();
            let mut writes = 1u64;
            for (who, mut miner) in miners {
                writes = writes.saturating_add(1);
                if miner.bonded > miner_target {
                    let new_bonded =
                        Self::refund_excess_bond(&who, miner.bonded, miner_target);
                    if new_bonded != miner.bonded {
                        miner.bonded = new_bonded;
                        Miners::<T>::insert(&who, miner);
                        writes = writes.saturating_add(1);
                    }
                } else if !miner.bonded.is_zero() {
                    let reserved = T::Currency::reserved_balance(&who);
                    if miner.bonded > reserved {
                        miner.bonded = reserved;
                        Miners::<T>::insert(&who, miner);
                        writes = writes.saturating_add(1);
                    }
                }
            }

            let validator_target = T::ValidatorBond::get();
            let validators: Vec<(T::AccountId, ValidatorInfo<BalanceOf<T>>)> =
                Validators::<T>::iter().collect();
            for (who, mut validator) in validators {
                writes = writes.saturating_add(1);
                if validator.bonded > validator_target {
                    let new_bonded =
                        Self::refund_excess_bond(&who, validator.bonded, validator_target);
                    if new_bonded != validator.bonded {
                        validator.bonded = new_bonded;
                        Validators::<T>::insert(&who, validator);
                        writes = writes.saturating_add(1);
                    }
                } else if !validator.bonded.is_zero() {
                    let reserved = T::Currency::reserved_balance(&who);
                    if validator.bonded > reserved {
                        validator.bonded = reserved;
                        Validators::<T>::insert(&who, validator);
                        writes = writes.saturating_add(1);
                    }
                }
            }

            Self::sync_active_miner_counts();
            if let Some(canary) = Canary::<T>::get() {
                if canary.gradient.len() as u32 != T::MaxGradientLen::get() {
                    Self::install_canary();
                    writes = writes.saturating_add(1);
                }
            }
            StorageVersion::new(4).put::<Pallet<T>>();
            T::DbWeight::get().reads_writes(writes.saturating_add(3), writes.saturating_add(3))
        }

        /// Unreserve `stored - target` without panicking on partial or zero reserves.
        fn refund_excess_bond(
            who: &T::AccountId,
            stored: BalanceOf<T>,
            target: BalanceOf<T>,
        ) -> BalanceOf<T> {
            if stored <= target {
                let reserved = T::Currency::reserved_balance(who);
                return stored.min(reserved);
            }
            let excess = stored.saturating_sub(target);
            let refunded = Self::unreserve_stored_bond(who, excess);
            let mut new_bonded = stored.saturating_sub(refunded);
            let reserved = T::Currency::reserved_balance(who);
            if new_bonded > reserved {
                new_bonded = reserved;
            }
            if !refunded.is_zero() {
                Self::deposit_event(Event::ExcessBondRefunded {
                    who: who.clone(),
                    amount: refunded,
                });
            }
            new_bonded
        }

        fn settle_paid_task(miners: &[(T::AccountId, u128)]) {
            let task_id = CurrentTaskId::<T>::get();
            if task_id == 0 {
                return;
            }

            let mut closed = false;
            Tasks::<T>::mutate(task_id, |maybe| {
                let Some(task) = maybe.as_mut() else {
                    return;
                };
                if !task.paid || !task.active {
                    return;
                }
                let Some(owner) = task.owner.clone() else {
                    return;
                };

                if !miners.is_empty()
                    && !task.remaining_bounty.is_zero()
                    && task.remaining_epochs > 0
                {
                    let epochs_left = task.remaining_epochs.max(1);
                    let payout = if epochs_left == 1 {
                        task.remaining_bounty
                    } else {
                        task.remaining_bounty
                            / BalanceOf::<T>::unique_saturated_from(epochs_left as u128)
                    };
                    let paid = Self::distribute_bounty(task_id, &owner, payout, miners);
                    task.remaining_bounty = task.remaining_bounty.saturating_sub(paid);
                }

                task.remaining_epochs = task.remaining_epochs.saturating_sub(1);
                if task.remaining_epochs == 0 {
                    Self::refund_remaining_bounty(task_id, task);
                    task.active = false;
                    closed = true;
                }
            });

            if closed {
                ActivePaidTasks::<T>::mutate(|c| *c = c.saturating_sub(1));
                Self::deposit_event(Event::TaskClosed { task_id });
            }
        }
    }

    impl<T: Config> Pallet<T> {
        fn planned_session_validators(session: u32) -> Option<Vec<T::AccountId>> {
            let entropy = RoundProofEntropy::<T>::take();
            let validators = Self::plan_session_producers(session, entropy);
            let used_genesis_fallback = {
                let eligible = Self::eligible_block_producers();
                !Self::should_use_multi_authority(eligible.len() as u32) && !validators.is_empty()
            };
            MultiAuthorityActive::<T>::put(Self::should_use_multi_authority(
                Self::eligible_block_producers().len() as u32,
            ));
            Self::deposit_event(Event::SessionValidatorsUpdated {
                session,
                validators: validators.len() as u32,
                used_genesis_fallback,
            });
            // Never return `Some([])`. An empty plan would let `pallet_session` queue zero
            // Aura/GRANDPA keys and stall block production. `None` keeps the current set.
            if validators.is_empty() {
                None
            } else {
                PendingSessionProducers::<T>::put(
                    BoundedVec::<T::AccountId, T::MaxActiveBlockProducers>::truncate_from(
                        validators.clone(),
                    ),
                );
                Some(validators)
            }
        }

        /// Mix a verified proof hash into the O(1) round entropy accumulator.
        pub fn mix_round_proof_entropy(proof_hash: &T::Hash) {
            let current = RoundProofEntropy::<T>::get();
            let next = T::Hashing::hash_of(&(current, proof_hash));
            RoundProofEntropy::<T>::put(next);
        }

        /// Record the author of the current block for session liveness and round rewards.
        pub fn note_block_author(author: T::AccountId) {
            SessionBlocksAuthored::<T>::mutate(&author, |c| *c = c.saturating_add(1));
            RoundAuthors::<T>::mutate(|authors| {
                let _ = authors.try_push(author);
            });
        }

        fn split_maintenance_reward(
            founder_pool: BalanceOf<T>,
        ) -> (BalanceOf<T>, BalanceOf<T>) {
            let maintenance = founder_pool
                / BalanceOf::<T>::unique_saturated_from(2u128);
            let authors = founder_pool.saturating_sub(maintenance);
            (authors, maintenance)
        }

        fn pay_round_authors(round: u64, author_pool: BalanceOf<T>) {
            let authors = RoundAuthors::<T>::take();
            if author_pool.is_zero() {
                Self::deposit_event(Event::RoundAuthorRewardsPaid {
                    round,
                    author_reward: BalanceOf::<T>::zero(),
                    maintenance_reward: BalanceOf::<T>::zero(),
                    authors: 0,
                });
                return;
            }
            if authors.is_empty() {
                Self::mint_immature(&T::FounderAccount::get(), author_pool);
                Self::deposit_event(Event::RoundAuthorRewardsPaid {
                    round,
                    author_reward: author_pool,
                    maintenance_reward: BalanceOf::<T>::zero(),
                    authors: 0,
                });
                return;
            }
            let share = author_pool
                / BalanceOf::<T>::unique_saturated_from(authors.len() as u128);
            let mut paid = BalanceOf::<T>::zero();
            for (index, author) in authors.iter().enumerate() {
                let amount = if index + 1 == authors.len() {
                    author_pool.saturating_sub(paid)
                } else {
                    share
                };
                Self::mint_immature(author, amount);
                paid = paid.saturating_add(amount);
            }
            Self::deposit_event(Event::RoundAuthorRewardsPaid {
                round,
                author_reward: author_pool,
                maintenance_reward: BalanceOf::<T>::zero(),
                authors: authors.len() as u32,
            });
        }

        fn decode_producer_unbonding(
            raw: &[u8],
        ) -> Option<(BalanceOf<T>, BlockNumberFor<T>)> {
            let mut input = raw;
            if let Ok(value) = <(BalanceOf<T>, BlockNumberFor<T>)>::decode(&mut input) {
                if input.is_empty() {
                    return Some(value);
                }
            }
            let mut input = raw;
            if let Ok((bond, _session)) = <(BalanceOf<T>, u32)>::decode(&mut input) {
                if input.is_empty() {
                    let unlock = frame_system::Pallet::<T>::block_number()
                        .saturating_add(T::ProducerUnbondingBlocks::get());
                    return Some((bond, unlock));
                }
            }
            None
        }

        fn producer_holds_required_bond(info: &BlockProducerInfo<BalanceOf<T>>) -> bool {
            info.active && info.bonded >= T::BlockProducerBond::get()
        }

        fn is_producer_eligible(who: &T::AccountId, info: &BlockProducerInfo<BalanceOf<T>>) -> bool {
            Self::producer_holds_required_bond(info)
                && !ChilledProducers::<T>::get(who)
                && !JailedValidators::<T>::get(who)
                && !SlashedValidators::<T>::get(who)
                && !ProducerUnbonding::<T>::contains_key(who)
                && T::SessionKeyOwner::has_session_keys(who)
        }

        fn insert_eligible_producer(who: &T::AccountId) {
            if EligibleProducerIndex::<T>::contains_key(who) {
                return;
            }
            let Some(info) = BlockProducers::<T>::get(who) else {
                return;
            };
            if !Self::is_producer_eligible(who, &info) {
                return;
            }
            let index = EligibleProducerCount::<T>::get();
            if index >= T::MaxRegisteredBlockProducers::get() {
                return;
            }
            EligibleProducerAt::<T>::insert(index, who);
            EligibleProducerIndex::<T>::insert(who, index);
            EligibleProducerCount::<T>::put(index.saturating_add(1));
        }

        fn remove_eligible_producer(who: &T::AccountId) {
            let Some(index) = EligibleProducerIndex::<T>::take(who) else {
                return;
            };
            EligibleProducerAt::<T>::remove(index);
            let last = EligibleProducerCount::<T>::get().saturating_sub(1);
            if index != last {
                if let Some(moved) = EligibleProducerAt::<T>::take(last) {
                    EligibleProducerAt::<T>::insert(index, &moved);
                    EligibleProducerIndex::<T>::insert(&moved, index);
                }
            }
            EligibleProducerCount::<T>::put(last);
        }

        /// Rebuild the dense eligible-producer index from `BlockProducers`.
        pub fn rebuild_eligible_producer_index() -> u32 {
            let _ = EligibleProducerAt::<T>::clear(u32::MAX, None);
            let _ = EligibleProducerIndex::<T>::clear(u32::MAX, None);
            EligibleProducerCount::<T>::put(0);
            let mut producers: Vec<T::AccountId> = BlockProducers::<T>::iter()
                .filter(|(who, info)| Self::is_producer_eligible(who, info))
                .map(|(who, _)| who)
                .collect();
            producers.sort();
            producers.dedup();
            for who in producers.iter() {
                Self::insert_eligible_producer(who);
            }
            EligibleProducerCount::<T>::get()
        }

        /// O(1) lookup of an eligible producer by dense slot.
        pub fn eligible_producer_at(index: u32) -> Option<T::AccountId> {
            EligibleProducerAt::<T>::get(index)
        }

        /// Eligible registered producers, sorted for deterministic sampling.
        /// Reads the dense index (`O(n)` with `n <= MaxRegisteredBlockProducers`)
        /// and never walks unrelated maps.
        pub fn eligible_block_producers() -> Vec<T::AccountId> {
            if EligibleProducerCount::<T>::get() == 0 && BlockProducerCount::<T>::get() > 0 {
                let _ = Self::rebuild_eligible_producer_index();
            }
            let count = EligibleProducerCount::<T>::get();
            let mut producers = Vec::with_capacity(count as usize);
            for index in 0..count {
                if let Some(who) = EligibleProducerAt::<T>::get(index) {
                    if let Some(info) = BlockProducers::<T>::get(&who) {
                        if Self::is_producer_eligible(&who, &info) {
                            producers.push(who);
                        }
                    }
                }
            }
            producers.sort();
            producers.dedup();
            producers
        }

        fn resolve_fallback_account(record: &FallbackAuthorityRecord<T::AccountId>) -> T::AccountId {
            if T::SessionKeyOwner::has_session_keys(&record.account) {
                return record.account.clone();
            }
            T::ConsensusBridge::account_for_aura_key(record.aura)
                .unwrap_or_else(|| record.account.clone())
        }

        fn fallback_authority_account() -> Option<T::AccountId> {
            if let Some(record) = FallbackAuthority::<T>::get() {
                return Some(Self::resolve_fallback_account(&record));
            }
            GenesisAuthorities::<T>::get().into_iter().next().or_else(|| {
                ActiveSessionProducers::<T>::get().into_iter().next()
            }).or_else(|| ActiveSessionValidators::<T>::get().into_iter().next())
        }

        fn ensure_non_empty_authority_set(planned: Vec<T::AccountId>) -> Vec<T::AccountId> {
            if !planned.is_empty() {
                return planned;
            }
            Self::fallback_authority_account()
                .map(|account| vec![account])
                .unwrap_or_default()
        }

        fn historical_seed_hash() -> T::Hash {
            let now = frame_system::Pallet::<T>::block_number();
            let lookback = BlockNumberFor::<T>::from(SESSION_SEED_LOOKBACK);
            let historical = now.saturating_sub(lookback);
            frame_system::Pallet::<T>::block_hash(historical)
        }

        fn shuffle_seed(session: u32, entropy: T::Hash) -> T::Hash {
            // Mix a historical hash from earlier in the session so the last-block
            // author cannot grind `parent_hash`. Session keys stay Aura + GRANDPA.
            let historical = Self::historical_seed_hash();
            T::Hashing::hash_of(&(historical, session, entropy))
        }

        fn next_u64(seed: &T::Hash, nonce: &mut u64) -> u64 {
            *nonce = nonce.saturating_add(1);
            let hash = T::Hashing::hash_of(&(seed, *nonce));
            let bytes = hash.as_ref();
            let mut raw = [0u8; 8];
            let len = bytes.len().min(8);
            raw[..len].copy_from_slice(&bytes[..len]);
            u64::from_le_bytes(raw)
        }

        /// Deterministic O(20) partial Fisher-Yates sample of active producers.
        pub fn select_active_producers(
            mut candidates: Vec<T::AccountId>,
            session: u32,
            entropy: T::Hash,
        ) -> Vec<T::AccountId> {
            candidates.sort();
            candidates.dedup();
            let max = T::MaxActiveBlockProducers::get() as usize;
            if candidates.len() <= max {
                return candidates;
            }
            let seed = Self::shuffle_seed(session, entropy);
            let mut nonce = 0u64;
            let n = candidates.len();
            for i in 0..max {
                let span = n.saturating_sub(i);
                if span == 0 {
                    break;
                }
                let offset = (Self::next_u64(&seed, &mut nonce) as usize) % span;
                candidates.swap(i, i.saturating_add(offset));
            }
            candidates.truncate(max);
            candidates
        }

        fn slash_producer_liveness(who: &T::AccountId) {
            Self::chill_and_slash_producer(who, T::ProducerLivenessSlash::get());
        }

        fn slash_equivocating_producer(who: &T::AccountId) -> BalanceOf<T> {
            let bond = BlockProducers::<T>::get(who)
                .map(|producer| producer.bonded)
                .unwrap_or_else(BalanceOf::<T>::zero);
            if bond.is_zero() && !BlockProducers::<T>::contains_key(who) {
                return BalanceOf::<T>::zero();
            }
            Self::chill_and_slash_producer(who, bond)
        }

        fn chill_and_slash_producer(who: &T::AccountId, slash_amount: BalanceOf<T>) -> BalanceOf<T> {
            ChilledProducers::<T>::insert(who, true);
            Self::remove_eligible_producer(who);
            let mut slashed = BalanceOf::<T>::zero();
            if let Some(mut producer) = BlockProducers::<T>::get(who) {
                producer.active = false;
                let slash_amount = slash_amount.min(producer.bonded);
                if !slash_amount.is_zero() {
                    let (imbalance, _) = T::Currency::slash_reserved(who, slash_amount);
                    slashed = imbalance.peek();
                    drop(imbalance);
                    producer.bonded = producer.bonded.saturating_sub(slashed);
                }
                BlockProducers::<T>::insert(who, producer);
            }
            Self::deposit_event(Event::BlockProducerChilled {
                producer: who.clone(),
                slashed,
            });
            slashed
        }

        fn enforce_producer_liveness() {
            if !SessionStartedMultiAuthority::<T>::get() {
                return;
            }
            let start = SessionStartProducers::<T>::get();
            if (start.len() as u32) < T::MinMultiAuthorityQuorum::get() {
                return;
            }
            for who in start.into_iter() {
                if SessionBlocksAuthored::<T>::get(&who) == 0 {
                    Self::slash_producer_liveness(&who);
                }
            }
        }
    }

    impl<T: Config> pallet_session::SessionManager<T::AccountId> for Pallet<T> {
        fn new_session(new_index: sp_staking::SessionIndex) -> Option<Vec<T::AccountId>> {
            Self::planned_session_validators(new_index)
        }

        fn new_session_genesis(new_index: sp_staking::SessionIndex) -> Option<Vec<T::AccountId>> {
            Self::planned_session_validators(new_index)
        }

        fn start_session(_start_index: sp_staking::SessionIndex) {
            let pending = PendingSessionProducers::<T>::take().into_inner();
            let producers = if pending.is_empty() {
                Self::session_validators()
            } else {
                pending
            };
            if producers.is_empty() {
                return;
            }
            let multi = Self::should_use_multi_authority(
                Self::eligible_block_producers().len() as u32,
            ) && (producers.len() as u32) >= T::MultiAuthorityExitQuorum::get();
            let bounded =
                BoundedVec::<T::AccountId, T::MaxActiveBlockProducers>::truncate_from(producers);
            ActiveSessionProducers::<T>::put(bounded.clone());
            SessionStartProducers::<T>::put(bounded.clone());
            SessionStartedMultiAuthority::<T>::put(multi);
            MultiAuthorityActive::<T>::put(multi);
            ActiveSessionValidators::<T>::put(
                BoundedVec::<T::AccountId, T::MaxSessionValidators>::truncate_from(
                    bounded.into_inner(),
                ),
            );
            let _ = SessionBlocksAuthored::<T>::clear(u32::MAX, None);
        }

        fn end_session(_end_index: sp_staking::SessionIndex) {
            Self::enforce_producer_liveness();
        }
    }

    impl<T: Config> pallet_session::historical::SessionManager<T::AccountId, ()> for Pallet<T> {
        fn new_session(new_index: sp_staking::SessionIndex) -> Option<Vec<(T::AccountId, ())>> {
            <Self as pallet_session::SessionManager<T::AccountId>>::new_session(new_index)
                .map(|vals| vals.into_iter().map(|v| (v, ())).collect())
        }

        fn new_session_genesis(
            new_index: sp_staking::SessionIndex,
        ) -> Option<Vec<(T::AccountId, ())>> {
            <Self as pallet_session::SessionManager<T::AccountId>>::new_session_genesis(new_index)
                .map(|vals| vals.into_iter().map(|v| (v, ())).collect())
        }

        fn start_session(start_index: sp_staking::SessionIndex) {
            <Self as pallet_session::SessionManager<T::AccountId>>::start_session(start_index)
        }

        fn end_session(end_index: sp_staking::SessionIndex) {
            <Self as pallet_session::SessionManager<T::AccountId>>::end_session(end_index)
        }
    }
}
