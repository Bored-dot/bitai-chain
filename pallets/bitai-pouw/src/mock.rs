use crate as pallet_bitai_pouw;
use frame_support::{
    derive_impl, parameter_types,
    traits::{ConstU128, ConstU32, ConstU64},
};
use sp_runtime::BuildStorage;
use std::cell::{Cell, RefCell};

thread_local! {
    static MOCK_SESSION_INDEX: Cell<u32> = const { Cell::new(0) };
    static MOCK_MISSING_SESSION_KEYS: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
    static MOCK_LIVE_AUTHORITIES: RefCell<Option<(u64, [u8; 32], [u8; 32])>> =
        const { RefCell::new(None) };
    static MOCK_AURA_OWNER: RefCell<Option<([u8; 32], u64)>> = const { RefCell::new(None) };
}

pub fn set_mock_live_authorities(value: Option<(u64, [u8; 32], [u8; 32])>) {
    MOCK_LIVE_AUTHORITIES.with(|slot| *slot.borrow_mut() = value);
}

pub fn set_mock_aura_owner(aura: [u8; 32], account: u64) {
    MOCK_AURA_OWNER.with(|slot| *slot.borrow_mut() = Some((aura, account)));
}

pub fn set_mock_missing_session_keys(accounts: Vec<u64>) {
    MOCK_MISSING_SESSION_KEYS.with(|slot| *slot.borrow_mut() = accounts);
}

pub struct MockSessionKeyOwner;
impl pallet_bitai_pouw::SessionKeyOwner<u64> for MockSessionKeyOwner {
    fn has_session_keys(who: &u64) -> bool {
        MOCK_MISSING_SESSION_KEYS.with(|slot| !slot.borrow().contains(who))
    }
}

pub fn set_mock_session_index(index: u32) {
    MOCK_SESSION_INDEX.with(|slot| slot.set(index));
}

pub struct MockConsensusBridge;
impl pallet_bitai_pouw::ConsensusBridge<u64> for MockConsensusBridge {
    fn snapshot_live_authorities() -> Option<(u64, [u8; 32], [u8; 32])> {
        if let Some(live) = MOCK_LIVE_AUTHORITIES.with(|slot| slot.borrow().clone()) {
            return Some(live);
        }
        crate::FallbackAuthority::<Test>::get().map(|record| (record.account, record.aura, record.grandpa))
    }
    fn seed_session_if_empty(
        _account: &u64,
        _aura: [u8; 32],
        _grandpa: [u8; 32],
        session_index: u32,
    ) {
        set_mock_session_index(session_index);
    }
    fn current_session_index() -> u32 {
        MOCK_SESSION_INDEX.with(|slot| slot.get())
    }
    fn account_for_aura_key(aura: [u8; 32]) -> Option<u64> {
        if let Some((stored, account)) = MOCK_AURA_OWNER.with(|slot| slot.borrow().clone()) {
            if stored == aura {
                return Some(account);
            }
        }
        crate::FallbackAuthority::<Test>::get().and_then(|record| {
            if record.aura == aura {
                Some(record.account)
            } else {
                None
            }
        })
    }
}

type Block = frame_system::mocking::MockBlock<Test>;

pub const UNIT: u128 = 1_000_000_000_000;
pub const FOUNDER: u64 = 99;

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
    pub struct Test;

    #[runtime::pallet_index(0)]
    pub type System = frame_system::Pallet<Test>;

    #[runtime::pallet_index(1)]
    pub type Balances = pallet_balances::Pallet<Test>;

    #[runtime::pallet_index(2)]
    pub type Pouw = pallet_bitai_pouw::Pallet<Test>;
}

#[derive_impl(frame_system::config_preludes::TestDefaultConfig)]
impl frame_system::Config for Test {
    type Block = Block;
    type AccountData = pallet_balances::AccountData<u128>;
}

#[derive_impl(pallet_balances::config_preludes::TestDefaultConfig)]
impl pallet_balances::Config for Test {
    type Balance = u128;
    type ExistentialDeposit = ConstU128<1>;
    type AccountStore = System;
    type RuntimeHoldReason = RuntimeHoldReason;
    type RuntimeFreezeReason = RuntimeFreezeReason;
}

parameter_types! {
    pub const FounderAccount: u64 = FOUNDER;
    pub const MaxSupply: u128 = 100_000_000 * UNIT;
    pub const InitialRoundReward: u128 = 100 * UNIT;
    pub const MinerBond: u128 = 1_000 * UNIT;
    pub const ValidatorBond: u128 = 10 * UNIT;
    pub const BlockProducerBond: u128 = 500 * UNIT;
    pub const ProducerLivenessSlash: u128 = 5 * UNIT;
    pub const InitialDifficulty: u64 = 100;
}

impl pallet_bitai_pouw::Config for Test {
    type RuntimeEvent = RuntimeEvent;
    type Currency = Balances;
    type FounderAccount = FounderAccount;
    type MaxSupply = MaxSupply;
    type InitialRoundReward = InitialRoundReward;
    type BlocksPerRound = ConstU64<50>;
    type CoinbaseMaturity = ConstU64<100>;
    type BootstrapBlocks = ConstU64<10_000>;
    type MinerBond = MinerBond;
    type ValidatorBond = ValidatorBond;
    type BlockProducerBond = BlockProducerBond;
    type ProducerLivenessSlash = ProducerLivenessSlash;
    type MinMultiAuthorityQuorum = ConstU32<4>;
    type MaxActiveBlockProducers = ConstU32<20>;
    type MaxRegisteredBlockProducers = ConstU32<4096>;
    type ProducerUnbondingSessions = ConstU32<2>;
    type ProducerUnbondingBlocks = ConstU64<100>;
    type MultiAuthorityExitQuorum = ConstU32<3>;
    type HalvingIntervalRounds = ConstU64<210_000>;
    type MaxMinerSlots = ConstU32<4096>;
    type MaxActiveMiners = ConstU32<4096>;
    type DaaIntervalRounds = ConstU64<20>;
    type SimilarityThresholdPpm = ConstU32<995_000>;
    type MinerRewardPercent = ConstU32<84>;
    type ValidatorRewardPercent = ConstU32<15>;
    type FounderRewardPercent = ConstU32<1>;
    type ReporterSharePercent = ConstU32<50>;
    type MaxCidLen = ConstU32<128>;
    type MaxGradientLen = ConstU32<64>;
    type MaxUnlocksPerBlock = ConstU32<2048>;
    type InitialDifficulty = InitialDifficulty;
    type DaaTargetCompletions = ConstU32<8>;
    type MaxFreeProofsPerAccountPerBlock = ConstU32<2>;
    type MaxFreeProofsPerBlock = ConstU32<2048>;
    type MaxOpenedMinerAccounts = ConstU32<4096>;
    type MaxTaskEpochs = ConstU32<50>;
    type MaxSessionValidators = ConstU32<32>;
    type SessionKeyOwner = MockSessionKeyOwner;
    type ConsensusBridge = MockConsensusBridge;
    type WeightInfo = ();
}

pub fn new_test_ext() -> sp_io::TestExternalities {
    let mut storage = frame_system::GenesisConfig::<Test>::default()
        .build_storage()
        .unwrap();
    pallet_balances::GenesisConfig::<Test> {
        balances: vec![(1, 10_000 * UNIT), (2, 10_000 * UNIT), (3, 10_000 * UNIT)],
        ..Default::default()
    }
    .assimilate_storage(&mut storage)
    .unwrap();
    pallet_bitai_pouw::GenesisConfig::<Test>::default()
        .assimilate_storage(&mut storage)
        .unwrap();

    let mut ext = sp_io::TestExternalities::new(storage);
    ext.execute_with(|| {
        System::set_block_number(1);
        set_mock_session_index(0);
        set_mock_missing_session_keys(Vec::new());
        set_mock_live_authorities(None);
        MOCK_AURA_OWNER.with(|slot| *slot.borrow_mut() = None);
    });
    ext
}
