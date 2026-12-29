// This is free and unencumbered software released into the public domain.
//
// Anyone is free to copy, modify, publish, use, compile, sell, or
// distribute this software, either in source code form or as a compiled
// binary, for any purpose, commercial or non-commercial, and by any
// means.
//
// In jurisdictions that recognize copyright laws, the author or authors
// of this software dedicate any and all copyright interest in the
// software to the public domain. We make this dedication for the benefit
// of the public at large and to the detriment of our heirs and
// successors. We intend this dedication to be an overt act of
// relinquishment in perpetuity of all present and future rights to this
// software under copyright law.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
// EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
// MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
// IN NO EVENT SHALL THE AUTHORS BE LIABLE FOR ANY CLAIM, DAMAGES OR
// OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
// ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
// OTHER DEALINGS IN THE SOFTWARE.
//
// For more information, please refer to <http://unlicense.org>

// Substrate and Polkadot dependencies
use frame_support::{
    derive_impl,
    dispatch::DispatchClass,
    parameter_types,
    traits::{ConstBool, ConstU128, ConstU32, ConstU64, ConstU8},
    weights::{constants::RocksDbWeight, IdentityFee},
};
use frame_system::limits::{BlockLength, BlockWeights};
use pallet_transaction_payment::{ConstFeeMultiplier, FungibleAdapter, Multiplier};
use sp_consensus_aura::sr25519::AuthorityId as AuraId;
use sp_runtime::traits::One;
use sp_version::RuntimeVersion;

use alloc::vec;

// Local module imports
use super::{
    AccountId, Aura, Balance, Balances, BitaiPouw, Block, BlockNumber, Hash, Nonce, PalletInfo,
    Runtime, RuntimeCall, RuntimeEvent, RuntimeFreezeReason, RuntimeHoldReason, RuntimeOrigin,
    RuntimeTask, Historical, Offences, Session, SessionKeys, System, UncheckedExtrinsic,
    EXISTENTIAL_DEPOSIT, FOUNDER_ACCOUNT, Grandpa, MAXIMUM_BLOCK_WEIGHT, MAX_BLOCK_LENGTH,
    SLOT_DURATION, VERSION,
};
use sp_runtime::{
    traits::{Convert, OpaqueKeys},
    Perbill,
};

const NORMAL_DISPATCH_RATIO: Perbill = Perbill::from_percent(75);

parameter_types! {
    pub const BlockHashCount: BlockNumber = 2400;
    pub const Version: RuntimeVersion = VERSION;

    /// Conservative `MaximumBlockWeight`: 2 seconds of compute on a 12 second block.
    pub RuntimeBlockWeights: BlockWeights = BlockWeights::with_sensible_defaults(
        MAXIMUM_BLOCK_WEIGHT,
        NORMAL_DISPATCH_RATIO,
    );
    pub RuntimeBlockLength: BlockLength = BlockLength::builder()
        .max_length(MAX_BLOCK_LENGTH)
        .modify_max_length_for_class(DispatchClass::Normal, |m| *m = NORMAL_DISPATCH_RATIO * *m)
        .build();
    pub const SS58Prefix: u8 = 42;
}

/// All migrations of the runtime, aside from the ones declared in the pallets.
///
/// This can be a tuple of types, each implementing `OnRuntimeUpgrade`.
#[allow(unused_parens)]
type SingleBlockMigrations = ();

/// The default types are being injected by [`derive_impl`](`frame_support::derive_impl`) from
/// [`SoloChainDefaultConfig`](`struct@frame_system::config_preludes::SolochainDefaultConfig`),
/// but overridden as needed.
#[derive_impl(frame_system::config_preludes::SolochainDefaultConfig)]
impl frame_system::Config for Runtime {
    /// The block type for the runtime.
    type Block = Block;
    /// Block & extrinsics weights: base values and limits.
    type BlockWeights = RuntimeBlockWeights;
    /// The maximum length of a block (in bytes).
    type BlockLength = RuntimeBlockLength;
    /// The identifier used to distinguish between accounts.
    type AccountId = AccountId;
    /// The type for storing how many extrinsics an account has signed.
    type Nonce = Nonce;
    /// The type for hashing blocks and tries.
    type Hash = Hash;
    /// Maximum number of block number to block hash mappings to keep (oldest pruned first).
    type BlockHashCount = BlockHashCount;
    /// The weight of database operations that the runtime can invoke.
    type DbWeight = RocksDbWeight;
    /// Version of the runtime.
    type Version = Version;
    /// The data to be stored in an account.
    type AccountData = pallet_balances::AccountData<Balance>;
    /// This is used as an identifier of the chain. 42 is the generic substrate prefix.
    type SS58Prefix = SS58Prefix;
    type MaxConsumers = frame_support::traits::ConstU32<16>;
    type SingleBlockMigrations = SingleBlockMigrations;
}

impl pallet_aura::Config for Runtime {
    type AuthorityId = AuraId;
    type DisabledValidators = ();
    type MaxAuthorities = ConstU32<32>;
    type AllowMultipleBlocksPerSlot = ConstBool<false>;
    type SlotDuration = pallet_aura::MinimumPeriodTimesTwo<Runtime>;
}

parameter_types! {
    pub const MaxSetIdSessionEntries: u64 = 1_000;
    pub const ReportLongevity: u64 = 1_000;
}

impl pallet_grandpa::Config for Runtime {
    type RuntimeEvent = RuntimeEvent;

    type WeightInfo = ();
    type MaxAuthorities = ConstU32<32>;
    type MaxNominators = ConstU32<0>;
    type MaxSetIdSessionEntries = MaxSetIdSessionEntries;

    type KeyOwnerProof = sp_session::MembershipProof;
    type EquivocationReportSystem = pallet_grandpa::EquivocationReportSystem<
        Self,
        Offences,
        Historical,
        ReportLongevity,
    >;
}

parameter_types! {
    pub const SessionPeriod: BlockNumber = super::BLOCKS_PER_ROUND;
    pub const SessionOffset: BlockNumber = 0;
}

/// Maps every validator account to a unit identification for historical session proofs.
pub struct UnitIdentification;
impl Convert<AccountId, Option<()>> for UnitIdentification {
    fn convert(_validator: AccountId) -> Option<()> {
        Some(())
    }
}

/// Local session-key lookup used by `BitaiPouw` when planning the next validator set.
pub struct RuntimeSessionKeys;
impl pallet_bitai_pouw::SessionKeyOwner<AccountId> for RuntimeSessionKeys {
    fn has_session_keys(who: &AccountId) -> bool {
        pallet_session::Pallet::<Runtime>::load_keys(who).is_some()
    }
}

/// Snapshot live Aura/GRANDPA keys and seed empty session storage during the v2.2 upgrade.
pub struct RuntimeConsensusBridge;
impl pallet_bitai_pouw::ConsensusBridge<AccountId> for RuntimeConsensusBridge {
    fn snapshot_live_authorities() -> Option<(AccountId, [u8; 32], [u8; 32])> {
        let aura = pallet_aura::Authorities::<Runtime>::get();
        let grandpa = Grandpa::grandpa_authorities();
        if aura.is_empty() || grandpa.is_empty() || aura.len() != grandpa.len() {
            return None;
        }
        let mut aura_raw = [0u8; 32];
        aura_raw.copy_from_slice(aura[0].as_ref());
        let mut grandpa_raw = [0u8; 32];
        grandpa_raw.copy_from_slice(grandpa[0].0.as_ref());
        let account = Self::account_for_aura_key(aura_raw).unwrap_or_else(|| AccountId::from(aura_raw));
        Some((account, aura_raw, grandpa_raw))
    }

    fn account_for_aura_key(aura: [u8; 32]) -> Option<AccountId> {
        pallet_session::KeyOwner::<Runtime>::get((
            sp_core::crypto::KeyTypeId(*b"aura"),
            aura.to_vec(),
        ))
    }

    fn seed_session_if_empty(
        account: &AccountId,
        aura: [u8; 32],
        grandpa: [u8; 32],
        session_index: u32,
    ) {
        if !pallet_session::Validators::<Runtime>::get().is_empty() {
            return;
        }
        let keys = SessionKeys {
            aura: sp_consensus_aura::sr25519::AuthorityId::from(sp_core::sr25519::Public::from_raw(
                aura,
            )),
            grandpa: sp_consensus_grandpa::AuthorityId::from(sp_core::ed25519::Public::from_raw(
                grandpa,
            )),
        };
        pallet_session::NextKeys::<Runtime>::insert(account, keys.clone());
        for key_type in SessionKeys::key_ids() {
            pallet_session::KeyOwner::<Runtime>::insert(
                (*key_type, keys.get_raw(*key_type).to_vec()),
                account,
            );
        }
        pallet_session::Validators::<Runtime>::put(vec![account.clone()]);
        pallet_session::QueuedKeys::<Runtime>::put(vec![(account.clone(), keys)]);
        pallet_session::CurrentIndex::<Runtime>::put(session_index);
    }

    fn current_session_index() -> u32 {
        Session::current_index()
    }
}

/// Record each authored block for producer liveness and the 0.5% author reward.
pub struct AuthorTracker;
impl pallet_authorship::EventHandler<AccountId, BlockNumber> for AuthorTracker {
    fn note_author(author: AccountId) {
        BitaiPouw::note_block_author(author);
    }
}

impl pallet_authorship::Config for Runtime {
    type FindAuthor = pallet_session::FindAccountFromAuthorIndex<Self, Aura>;
    type EventHandler = AuthorTracker;
}

impl pallet_session::Config for Runtime {
    type RuntimeEvent = RuntimeEvent;
    type ValidatorId = AccountId;
    type ValidatorIdOf = sp_runtime::traits::ConvertInto;
    type ShouldEndSession = pallet_session::PeriodicSessions<SessionPeriod, SessionOffset>;
    type NextSessionRotation = pallet_session::PeriodicSessions<SessionPeriod, SessionOffset>;
    type SessionManager = pallet_session::historical::NoteHistoricalRoot<Self, BitaiPouw>;
    type SessionHandler = <SessionKeys as OpaqueKeys>::KeyTypeIdProviders;
    type Keys = SessionKeys;
    type DisablingStrategy = ();
    type WeightInfo = pallet_session::weights::SubstrateWeight<Runtime>;
    type Currency = Balances;
    type KeyDeposit = ();
}

impl pallet_session::historical::Config for Runtime {
    type RuntimeEvent = RuntimeEvent;
    type FullIdentification = ();
    type FullIdentificationOf = UnitIdentification;
}

impl pallet_offences::Config for Runtime {
    type RuntimeEvent = RuntimeEvent;
    type IdentificationTuple = pallet_session::historical::IdentificationTuple<Self>;
    type OnOffenceHandler = BitaiOffenceHandler;
}

/// Local offence handler that slashes and jails equivocating validators.
pub struct BitaiOffenceHandler;
impl sp_staking::offence::OnOffenceHandler<
    AccountId,
    pallet_session::historical::IdentificationTuple<Runtime>,
    frame_support::weights::Weight,
> for BitaiOffenceHandler
{
    fn on_offence(
        offenders: &[sp_staking::offence::OffenceDetails<
            AccountId,
            pallet_session::historical::IdentificationTuple<Runtime>,
        >],
        _slash_fraction: &[Perbill],
        _session: sp_staking::SessionIndex,
    ) -> frame_support::weights::Weight {
        for offender in offenders {
            pallet_bitai_pouw::Pallet::<Runtime>::slash_equivocating_validator(&offender.offender.0);
        }
        frame_support::weights::Weight::zero()
    }
}

impl<LocalCall> frame_system::offchain::CreateTransactionBase<LocalCall> for Runtime
where
    RuntimeCall: From<LocalCall>,
{
    type Extrinsic = UncheckedExtrinsic;
    type RuntimeCall = RuntimeCall;
}

impl<LocalCall> frame_system::offchain::CreateBare<LocalCall> for Runtime
where
    RuntimeCall: From<LocalCall>,
{
    fn create_bare(call: Self::RuntimeCall) -> Self::Extrinsic {
        UncheckedExtrinsic::new_bare(call)
    }
}

impl pallet_timestamp::Config for Runtime {
    /// A timestamp: milliseconds since the unix epoch.
    type Moment = u64;
    type OnTimestampSet = Aura;
    type MinimumPeriod = ConstU64<{ SLOT_DURATION / 2 }>;
    type WeightInfo = ();
}

impl pallet_balances::Config for Runtime {
    type MaxLocks = ConstU32<50>;
    type MaxReserves = ();
    type ReserveIdentifier = [u8; 8];
    /// The type for recording an account's balance.
    type Balance = Balance;
    /// The ubiquitous event type.
    type RuntimeEvent = RuntimeEvent;
    type DustRemoval = ();
    type ExistentialDeposit = ConstU128<EXISTENTIAL_DEPOSIT>;
    type AccountStore = System;
    type WeightInfo = pallet_balances::weights::SubstrateWeight<Runtime>;
    type RuntimeHoldReason = RuntimeHoldReason;
    type RuntimeFreezeReason = RuntimeFreezeReason;
    type DoneSlashHandler = ();
}

parameter_types! {
    pub FeeMultiplier: Multiplier = Multiplier::one();
}

impl pallet_transaction_payment::Config for Runtime {
    type RuntimeEvent = RuntimeEvent;
    type OnChargeTransaction = FungibleAdapter<Balances, ()>;
    type OperationalFeeMultiplier = ConstU8<5>;
    type WeightToFee = IdentityFee<Balance>;
    type LengthToFee = IdentityFee<Balance>;
    type FeeMultiplierUpdate = ConstFeeMultiplier<FeeMultiplier>;
    type WeightInfo = pallet_transaction_payment::weights::SubstrateWeight<Runtime>;
}

impl pallet_sudo::Config for Runtime {
    type RuntimeEvent = RuntimeEvent;
    type RuntimeCall = RuntimeCall;
    type WeightInfo = pallet_sudo::weights::SubstrateWeight<Runtime>;
}

parameter_types! {
    pub const MinerBondAmount: Balance = 1_000 * super::UNIT;
    pub const ValidatorBondAmount: Balance = 10 * super::UNIT;
    pub const BlockProducerBondAmount: Balance = 500 * super::UNIT;
    pub const ProducerLivenessSlashAmount: Balance = 5 * super::UNIT;
    pub const InitialDifficulty: u64 = 1_000;
    pub const HalvingIntervalRounds: u64 = 210_000;
    pub const MaxMinerSlots: u32 = super::MAX_ACTIVE_MINERS;
    pub const MaxActiveMiners: u32 = super::MAX_ACTIVE_MINERS;
    pub const DaaIntervalRounds: u64 = 20;
    pub const SimilarityThresholdPpm: u32 = 995_000;
    pub const CoinbaseMaturity: BlockNumber = 100;
    pub const BootstrapBlocks: BlockNumber = 10_000;
    pub const DaaTargetCompletions: u32 = 16;
    pub const ReporterSharePercent: u32 = 50;
    pub const MaxFreeProofsPerAccountPerBlock: u32 = 2;
    pub const MaxFreeProofsPerBlock: u32 = 2_048;
    pub const MaxOpenedMinerAccounts: u32 = 4_096;
    pub const MaxTaskEpochs: u32 = 50;
    pub FounderAccount: AccountId = FOUNDER_ACCOUNT;
}

/// Configure the bitAI Proof of Useful Work pallet.
impl pallet_bitai_pouw::Config for Runtime {
    type RuntimeEvent = RuntimeEvent;
    type Currency = Balances;
    type FounderAccount = FounderAccount;
    type MaxSupply = frame_support::traits::ConstU128<{ super::MAX_SUPPLY }>;
    type InitialRoundReward = frame_support::traits::ConstU128<{ super::INITIAL_ROUND_REWARD }>;
    type BlocksPerRound = frame_support::traits::ConstU32<{ super::BLOCKS_PER_ROUND }>;
    type CoinbaseMaturity = CoinbaseMaturity;
    type BootstrapBlocks = BootstrapBlocks;
    type MinerBond = MinerBondAmount;
    type ValidatorBond = ValidatorBondAmount;
    type BlockProducerBond = BlockProducerBondAmount;
    type ProducerLivenessSlash = ProducerLivenessSlashAmount;
    type MinMultiAuthorityQuorum = ConstU32<4>;
    type MaxActiveBlockProducers = ConstU32<20>;
    type MaxRegisteredBlockProducers = ConstU32<4096>;
    type ProducerUnbondingSessions = ConstU32<2>;
    type ProducerUnbondingBlocks = ConstU32<100>;
    type MultiAuthorityExitQuorum = ConstU32<3>;
    type HalvingIntervalRounds = HalvingIntervalRounds;
    type MaxMinerSlots = MaxMinerSlots;
    type MaxActiveMiners = MaxActiveMiners;
    type DaaIntervalRounds = DaaIntervalRounds;
    type SimilarityThresholdPpm = SimilarityThresholdPpm;
    type MinerRewardPercent = frame_support::traits::ConstU32<{ super::MINER_REWARD_PERCENT }>;
    type ValidatorRewardPercent =
        frame_support::traits::ConstU32<{ super::VALIDATOR_REWARD_PERCENT }>;
    type FounderRewardPercent = frame_support::traits::ConstU32<{ super::FOUNDER_REWARD_PERCENT }>;
    type ReporterSharePercent = ReporterSharePercent;
    type MaxCidLen = ConstU32<128>;
    type MaxGradientLen = ConstU32<64>;
    type MaxUnlocksPerBlock = ConstU32<2048>;
    type InitialDifficulty = InitialDifficulty;
    type DaaTargetCompletions = DaaTargetCompletions;
    type MaxFreeProofsPerAccountPerBlock = MaxFreeProofsPerAccountPerBlock;
    type MaxFreeProofsPerBlock = MaxFreeProofsPerBlock;
    type MaxOpenedMinerAccounts = MaxOpenedMinerAccounts;
    type MaxTaskEpochs = MaxTaskEpochs;
    type MaxSessionValidators = ConstU32<32>;
    type SessionKeyOwner = RuntimeSessionKeys;
    type ConsensusBridge = RuntimeConsensusBridge;
    type WeightInfo = pallet_bitai_pouw::weights::SubstrateWeight<Runtime>;
}
