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

pub use pallet::JailReason;
pub use pallet::*;

#[cfg(test)]
mod mock;

#[cfg(test)]
mod tests;

#[cfg(feature = "runtime-benchmarks")]
mod benchmarking;
pub mod weights;
pub use weights::*;

pub mod types;
pub use types::*;

mod math;
mod rounds;
mod session;

use alloc::vec::Vec;
use codec::{Decode, DecodeWithMemTracking, Encode, MaxEncodedLen};
use frame_support::traits::{
    Currency, GetStorageVersion, LockIdentifier, LockableCurrency, ReservableCurrency,
    StorageVersion,
};
use scale_info::TypeInfo;
use sp_runtime::{
    traits::{Saturating, UniqueSaturatedFrom, Zero},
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
    fn seed_session_if_empty(
        account: &AccountId,
        aura: [u8; 32],
        grandpa: [u8; 32],
        session_index: u32,
    );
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

#[frame_support::pallet]
pub mod pallet {
    use super::*;
    use frame_support::{
        dispatch::{DispatchErrorWithPostInfo, DispatchResultWithPostInfo, PostDispatchInfo},
        pallet_prelude::*,
    };
    use frame_system::pallet_prelude::*;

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
    pub type BlockProducers<T: Config> =
        StorageMap<_, Blake2_128Concat, T::AccountId, BlockProducerInfo<BalanceOf<T>>, OptionQuery>;

    /// Number of currently registered block producers.
    #[pallet::storage]
    pub type BlockProducerCount<T> = StorageValue<_, u32, ValueQuery>;

    /// Producers selected for the current session.
    #[pallet::storage]
    pub type ActiveSessionProducers<T: Config> =
        StorageValue<_, BoundedVec<T::AccountId, T::MaxActiveBlockProducers>, ValueQuery>;

    /// Producer plan chosen in `new_session` and applied in `start_session`.
    #[pallet::storage]
    pub type PendingSessionProducers<T: Config> =
        StorageValue<_, BoundedVec<T::AccountId, T::MaxActiveBlockProducers>, ValueQuery>;

    /// Producers that were active at the start of the current session.
    #[pallet::storage]
    pub type SessionStartProducers<T: Config> =
        StorageValue<_, BoundedVec<T::AccountId, T::MaxActiveBlockProducers>, ValueQuery>;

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

            for who in self
                .validators
                .iter()
                .chain(self.genesis_authorities.iter())
            {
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
            Self::deposit_event(Event::MinerBonded { miner: who, amount });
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
    }
}
