//! Adversarial unit tests for pallet-bitai-pouw.
//!
//! These tests attempt the attack scenarios from the security audit:
//! supply/reward inflation, Sybil/spam, front-running/replay, collusion,
//! bootstrap/DAA edge cases. Production logic is not modified.

use super::*;
use crate::{
    BondRequired, Canary, Commits, CumulativeUsefulWork, CurrentRound, DaaCompletions, Difficulty,
    Error, FreeProofsInBlock, ImmatureBalance, MinerCount, MinerWork, Miners,
    OpenedMinerAccountCount, Reveals, RoundSeed, RoundSettledAt, SlashedValidators, ValidatorWork,
    Validators, VramTier,
};
use frame_support::{
    assert_noop, assert_ok,
    dispatch::{GetDispatchInfo, Pays},
    traits::{ConstU32, Currency, Hooks},
    BoundedVec,
};

const MAX_SUPPLY: u128 = 100_000_000 * UNIT;
const MINER_BOND: u128 = 1 * UNIT;
const VALIDATOR_BOND: u128 = 10 * UNIT;

fn cid(bytes: &[u8]) -> BoundedVec<u8, ConstU32<128>> {
    BoundedVec::try_from(bytes.to_vec()).expect("cid fits")
}

fn gradient() -> BoundedVec<i32, ConstU32<64>> {
    BoundedVec::try_from((0..64).map(|i| (i as i32) + 1).collect::<Vec<_>>()).expect("gradient fits")
}

fn fake_gradient() -> BoundedVec<i32, ConstU32<64>> {
    BoundedVec::try_from((0..64).map(|i| 1_000 - (i as i32) * 7).collect::<Vec<_>>())
        .expect("gradient fits")
}

fn honest_canary_gradient() -> BoundedVec<i32, ConstU32<64>> {
    let canary = Canary::<Test>::get().expect("canary");
    let mut values: Vec<i32> = canary.gradient.iter().map(|v| v.saturating_neg()).collect();
    if values.iter().all(|v| *v == 0) {
        values = (0..64).map(|i| (i as i32) + 1).collect();
    }
    BoundedVec::try_from(values).expect("gradient fits")
}

fn confirm_fraud(miner: u64, reporter_gradient: BoundedVec<i32, ConstU32<64>>) {
    for validator in [4u64, 5u64] {
        fund(validator, 100 * UNIT);
        register_validator(validator);
        assert_ok!(Pouw::verify_proof(
            RuntimeOrigin::signed(validator),
            miner,
            reporter_gradient.clone()
        ));
    }
}

fn register_validator(who: u64) {
    if Validators::<Test>::get(who).is_none() && !SlashedValidators::<Test>::get(who) {
        assert_ok!(Pouw::register_validator(RuntimeOrigin::signed(who)));
    }
}

fn verify_honest(validator: u64, miner: u64) {
    register_validator(validator);
    assert_ok!(Pouw::verify_proof(
        RuntimeOrigin::signed(validator),
        miner,
        gradient()
    ));
}

fn answer_canary_honestly(validator: u64) {
    register_validator(validator);
    assert_ok!(Pouw::verify_canary(
        RuntimeOrigin::signed(validator),
        honest_canary_gradient()
    ));
}

fn model_cid() -> BoundedVec<u8, ConstU32<128>> {
    cid(b"bafy-best-model")
}

fn fund(who: u64, amount: u128) {
    let _ = Balances::deposit_creating(&who, amount);
}

fn commitment_for(
    miner: u64,
    round: u64,
    merkle: &sp_core::H256,
    loss_before: u64,
    loss_after: u64,
    grad: &BoundedVec<i32, ConstU32<64>>,
    iterations: u64,
    nonce: u64,
    model: &BoundedVec<u8, ConstU32<128>>,
) -> sp_core::H256 {
    crate::Pallet::<Test>::proof_commitment(
        &miner,
        round,
        merkle,
        loss_before,
        loss_after,
        grad,
        iterations,
        nonce,
        model,
    )
}

fn register(miner: u64) {
    if Miners::<Test>::get(miner).is_none() {
        assert_ok!(Pouw::register_miner(
            RuntimeOrigin::signed(miner),
            VramTier::Tier1
        ));
    }
}

fn commit_only(miner: u64, nonce: u64) -> sp_core::H256 {
    register(miner);
    let round = CurrentRound::<Test>::get();
    let merkle: sp_core::H256 = [7u8; 32].into();
    let grad = gradient();
    let cid = model_cid();
    let commitment = commitment_for(miner, round, &merkle, 1_000, 800, &grad, 100, nonce, &cid);
    assert_ok!(Pouw::commit_proof(RuntimeOrigin::signed(miner), commitment));
    commitment
}

fn reveal_default(miner: u64, nonce: u64) {
    let merkle: sp_core::H256 = [7u8; 32].into();
    assert_ok!(Pouw::reveal_proof(
        RuntimeOrigin::signed(miner),
        merkle,
        1_000,
        800,
        gradient(),
        100,
        nonce,
        model_cid(),
    ));
}

fn commit_and_reveal(miner: u64) {
    commit_only(miner, 42);
    System::set_block_number(System::block_number().saturating_add(1));
    reveal_default(miner, 42);
}

fn settle_round() {
    let now = System::block_number();
    let next = now.saturating_div(50).saturating_add(1).saturating_mul(50);
    System::set_block_number(next);
    Pouw::on_initialize(next);
}

fn issuance() -> u128 {
    Balances::total_issuance()
}

// ---------------------------------------------------------------------------
// 1. Supply & reward overflow / inflation
// ---------------------------------------------------------------------------

#[test]
fn attack_cannot_mint_above_100m_hard_cap() {
    new_test_ext().execute_with(|| {
        let before = issuance();
        assert!(before < MAX_SUPPLY);
        // Leave only 40 BTAI of headroom, then try to settle a 100 BTAI round.
        let headroom = 40 * UNIT;
        fund(
            50,
            MAX_SUPPLY.saturating_sub(before).saturating_sub(headroom),
        );
        assert_eq!(issuance(), MAX_SUPPLY - headroom);

        commit_and_reveal(1);
        verify_honest(2, 1);
        settle_round();

        assert!(
            issuance() <= MAX_SUPPLY,
            "issuance {} exceeded hard cap {}",
            issuance(),
            MAX_SUPPLY
        );
        assert!(
            issuance() > MAX_SUPPLY - headroom,
            "expected some of the remaining headroom to mint"
        );
    });
}

#[test]
fn attack_hard_cap_when_already_at_max_supply_mints_nothing() {
    new_test_ext().execute_with(|| {
        let before = issuance();
        fund(50, MAX_SUPPLY.saturating_sub(before));
        assert_eq!(issuance(), MAX_SUPPLY);

        commit_and_reveal(1);
        verify_honest(2, 1);
        settle_round();

        assert_eq!(issuance(), MAX_SUPPLY);
        assert_eq!(ImmatureBalance::<Test>::get(1), 0);
    });
}

#[test]
fn attack_reward_split_never_exceeds_round_reward() {
    new_test_ext().execute_with(|| {
        for round in [
            0u64, 1, 2, 17, 1_000, 105_000, 209_999, 210_000, 419_999, 1_000_000,
        ] {
            let reward = crate::Pallet::<Test>::round_reward(round);
            let miner = reward.saturating_mul(84) / 100;
            let validator = reward.saturating_mul(15) / 100;
            let founder = reward.saturating_mul(1) / 100;
            assert!(
                miner.saturating_add(validator).saturating_add(founder) <= reward,
                "round {round}: split {miner}+{validator}+{founder} exceeded reward {reward}"
            );
        }

        let reward0 = crate::Pallet::<Test>::round_reward(0);
        assert_eq!(reward0, 100 * UNIT);
        assert_eq!(reward0.saturating_mul(84) / 100, 84 * UNIT);
        assert_eq!(reward0.saturating_mul(15) / 100, 15 * UNIT);
        assert_eq!(reward0.saturating_mul(1) / 100, 1 * UNIT);
    });
}

#[test]
fn attack_settlement_mints_at_most_the_round_reward() {
    new_test_ext().execute_with(|| {
        let before = issuance();
        commit_and_reveal(1);
        verify_honest(2, 1);
        answer_canary_honestly(2);
        settle_round();

        let minted = issuance().saturating_sub(before);
        assert!(
            minted <= 100 * UNIT,
            "minted {minted} > 100 BTAI round reward"
        );
        assert_eq!(ImmatureBalance::<Test>::get(1), 84 * UNIT);
        assert_eq!(ImmatureBalance::<Test>::get(2), 15 * UNIT);
        assert_eq!(ImmatureBalance::<Test>::get(FOUNDER), 1 * UNIT);
        assert_eq!(minted, 100 * UNIT);
    });
}

#[test]
fn attack_cannot_claim_same_round_reward_twice_via_second_verify() {
    new_test_ext().execute_with(|| {
        commit_and_reveal(1);
        verify_honest(2, 1);
        register_validator(3);
        assert_noop!(
            Pouw::verify_proof(RuntimeOrigin::signed(3), 1, gradient()),
            Error::<Test>::CannotVerify
        );
        settle_round();
        let first = ImmatureBalance::<Test>::get(1);
        assert_eq!(first, 84 * UNIT);

        // A second settlement of a later empty round must not remint round 0 work.
        settle_round();
        assert_eq!(ImmatureBalance::<Test>::get(1), first);
    });
}

#[test]
fn attack_double_on_initialize_does_not_remint_same_round() {
    new_test_ext().execute_with(|| {
        commit_and_reveal(1);
        verify_honest(2, 1);

        System::set_block_number(50);
        Pouw::on_initialize(50);
        let after_first = issuance();
        assert!(after_first > 0);

        // Production executive calls on_initialize once per block. A second call on the
        // same height currently advances to the next round instead of reminting round 0.
        Pouw::on_initialize(50);
        assert_eq!(
            issuance(),
            after_first,
            "second on_initialize reminted rewards; issuance grew from {after_first} to {}",
            issuance()
        );
        assert_eq!(CurrentRound::<Test>::get(), 2);
    });
}

#[test]
fn attack_finalize_round_is_not_idempotent_if_round_index_rewound() {
    new_test_ext().execute_with(|| {
        commit_and_reveal(1);
        verify_honest(2, 1);
        settle_round();
        let after_first = issuance();
        assert!(RoundSettledAt::<Test>::get(0).is_some());
        assert!(RoundSettledAt::<Test>::get(0).is_some());

        // Settlement guard: rewinding CurrentRound must not remint the same round.
        CurrentRound::<Test>::put(0);
        System::set_block_number(100);
        Pouw::on_initialize(100);
        assert_eq!(
            issuance(),
            after_first,
            "rewinding CurrentRound reminted a settled round; finalize_round is not idempotent"
        );
    });
}

#[test]
fn attack_extreme_iterations_and_loss_delta_do_not_panic() {
    new_test_ext().execute_with(|| {
        assert_ok!(Pouw::register_miner(
            RuntimeOrigin::signed(1),
            VramTier::Tier3
        ));
        let merkle: sp_core::H256 = [7u8; 32].into();
        let grad = gradient();
        let cid = model_cid();
        let commitment = commitment_for(1, 0, &merkle, u64::MAX, 0, &grad, u64::MAX, 1, &cid);
        assert_ok!(Pouw::commit_proof(RuntimeOrigin::signed(1), commitment));
        System::set_block_number(2);
        assert_ok!(Pouw::reveal_proof(
            RuntimeOrigin::signed(1),
            merkle,
            u64::MAX,
            0,
            grad,
            u64::MAX,
            1,
            cid,
        ));
        verify_honest(2, 1);
        assert!(CumulativeUsefulWork::<Test>::get() > 0);
        settle_round();
        assert!(issuance() <= MAX_SUPPLY);
    });
}

#[test]
fn attack_rounding_dust_is_not_inflationary() {
    new_test_ext().execute_with(|| {
        // Force a round whose reward is not divisible by 100 after smooth decay.
        CurrentRound::<Test>::put(1);
        let reward = crate::Pallet::<Test>::round_reward(1);
        assert!(reward < 100 * UNIT);
        let miner_pool = reward.saturating_mul(84) / 100;
        let validator_pool = reward.saturating_mul(15) / 100;
        let founder_pool = reward.saturating_mul(1) / 100;
        let dust = reward
            .saturating_sub(miner_pool)
            .saturating_sub(validator_pool)
            .saturating_sub(founder_pool);

        commit_and_reveal(1);
        verify_honest(2, 1);
        answer_canary_honestly(2);
        let before = issuance();
        settle_round();
        let minted = issuance().saturating_sub(before);
        assert!(minted <= reward);
        assert_eq!(minted, miner_pool + validator_pool + founder_pool);
        assert!(dust < 100, "unexpectedly large rounding dust {dust}");
    });
}

// ---------------------------------------------------------------------------
// 2. Sybil & spam (Pays::No)
// ---------------------------------------------------------------------------

#[test]
fn attack_4097th_miner_slot_is_rejected() {
    new_test_ext().execute_with(|| {
        for i in 10..10 + 4096 {
            assert_ok!(Pouw::register_miner(
                RuntimeOrigin::signed(i),
                VramTier::Tier1
            ));
        }
        assert_eq!(MinerCount::<Test>::get(), 4096);
        assert_noop!(
            Pouw::register_miner(RuntimeOrigin::signed(10 + 4096), VramTier::Tier1),
            Error::<Test>::MinerSlotsFull
        );
    });
}

#[test]
fn attack_slashed_miner_still_occupies_uid_slot() {
    new_test_ext().execute_with(|| {
        BondRequired::<Test>::put(true);
        fund(1, MINER_BOND);
        assert_ok!(Pouw::register_miner(
            RuntimeOrigin::signed(1),
            VramTier::Tier1
        ));
        assert_eq!(MinerCount::<Test>::get(), 1);

        commit_and_reveal(1);
        register_validator(2);
        assert_ok!(Pouw::verify_proof(
            RuntimeOrigin::signed(2),
            1,
            fake_gradient()
        ));
        register_validator(3);
        assert_ok!(Pouw::verify_proof(
            RuntimeOrigin::signed(3),
            1,
            fake_gradient()
        ));
        assert!(!Miners::<Test>::get(1).expect("miner").active);
        assert_eq!(
            MinerCount::<Test>::get(),
            0,
            "slashed miner still occupies a UID slot"
        );
    });
}

#[test]
fn attack_open_miner_account_cap_blocks_sybil_flood() {
    new_test_ext().execute_with(|| {
        for i in 100..150 {
            assert_ok!(Pouw::open_miner_account(RuntimeOrigin::none(), i));
        }
        assert_eq!(OpenedMinerAccountCount::<Test>::get(), 50);
        OpenedMinerAccountCount::<Test>::put(4_096);
        assert_noop!(
            Pouw::open_miner_account(RuntimeOrigin::none(), 999),
            Error::<Test>::OpenedAccountsFull
        );
    });
}

#[test]
fn attack_open_miner_account_cannot_be_replayed_for_same_who() {
    new_test_ext().execute_with(|| {
        assert_ok!(Pouw::open_miner_account(RuntimeOrigin::none(), 4));
        assert_noop!(
            Pouw::open_miner_account(RuntimeOrigin::none(), 4),
            Error::<Test>::AccountAlreadyOpen
        );
    });
}

#[test]
fn attack_successful_free_proofs_are_rate_limited_per_block() {
    new_test_ext().execute_with(|| {
        assert_ok!(Pouw::register_miner(
            RuntimeOrigin::signed(1),
            VramTier::Tier1
        ));
        assert_ok!(Pouw::commit_proof(
            RuntimeOrigin::signed(1),
            [1u8; 32].into()
        ));
        assert_eq!(FreeProofsInBlock::<Test>::get(), 1);
        crate::FreeProofsByAccount::<Test>::insert(1, (System::block_number(), 2));
        assert_noop!(
            Pouw::commit_proof(RuntimeOrigin::signed(1), [2u8; 32].into()),
            Error::<Test>::ProofRateLimited
        );
    });
}

#[test]
fn attack_failed_feeless_proofs_roll_back_rate_limit() {
    new_test_ext().execute_with(|| {
        assert_ok!(Pouw::register_miner(
            RuntimeOrigin::signed(1),
            VramTier::Tier1
        ));
        assert_ok!(Pouw::commit_proof(
            RuntimeOrigin::signed(1),
            [1u8; 32].into()
        ));
        assert_eq!(FreeProofsInBlock::<Test>::get(), 1);

        // Failed proof calls must still charge fees so invalid spam is not free.
        for _ in 0..64 {
            let err = Pouw::commit_proof(RuntimeOrigin::signed(1), [2u8; 32].into())
                .expect_err("second commit must fail");
            assert_eq!(err.error, Error::<Test>::AlreadyCommitted.into());
            assert_eq!(err.post_info.pays_fee, Pays::Yes);
        }
    });
}

#[test]
fn attack_unregistered_spam_of_commit_does_not_panic() {
    new_test_ext().execute_with(|| {
        for i in 0..2_000u64 {
            assert_noop!(
                Pouw::commit_proof(RuntimeOrigin::signed(1_000 + i), [3u8; 32].into()),
                Error::<Test>::NotMiner
            );
        }
        assert_eq!(FreeProofsInBlock::<Test>::get(), 0);
    });
}

#[test]
fn attack_block_quota_caps_successful_feeless_proofs() {
    new_test_ext().execute_with(|| {
        crate::RateLimitBlock::<Test>::put(System::block_number());
        FreeProofsInBlock::<Test>::put(2_048);
        assert_ok!(Pouw::register_miner(
            RuntimeOrigin::signed(1),
            VramTier::Tier1
        ));
        assert_noop!(
            Pouw::commit_proof(RuntimeOrigin::signed(1), [1u8; 32].into()),
            Error::<Test>::ProofRateLimited
        );
    });
}

#[test]
fn attack_register_miner_pays_fees_after_bootstrap_flag() {
    new_test_ext().execute_with(|| {
        // v2 charges the normal transaction fee on register_miner to stop zero-fee spam.
        BondRequired::<Test>::put(true);
        fund(8, MINER_BOND + UNIT);
        assert_ok!(Pouw::register_miner(
            RuntimeOrigin::signed(8),
            VramTier::Tier1
        ));
        assert_eq!(Miners::<Test>::get(8).expect("miner").bonded, MINER_BOND);
        let info = crate::Call::<Test>::register_miner {
            tier: VramTier::Tier1,
        }
        .get_dispatch_info();
        assert_eq!(info.pays_fee, Pays::Yes);
    });
}

// ---------------------------------------------------------------------------
// 3. Front-running & replay
// ---------------------------------------------------------------------------

#[test]
fn attack_copied_commitment_hash_cannot_be_revealed_by_another_miner() {
    new_test_ext().execute_with(|| {
        let stolen = commit_only(1, 42);
        assert_ok!(Pouw::register_miner(
            RuntimeOrigin::signed(3),
            VramTier::Tier1
        ));
        assert_ok!(Pouw::commit_proof(RuntimeOrigin::signed(3), stolen));
        System::set_block_number(2);
        assert_noop!(
            Pouw::reveal_proof(
                RuntimeOrigin::signed(3),
                [7u8; 32].into(),
                1_000,
                800,
                gradient(),
                100,
                42,
                model_cid(),
            ),
            Error::<Test>::InvalidReveal
        );
    });
}

#[test]
fn attack_reveal_without_commit_is_rejected() {
    new_test_ext().execute_with(|| {
        assert_ok!(Pouw::register_miner(
            RuntimeOrigin::signed(1),
            VramTier::Tier1
        ));
        System::set_block_number(2);
        assert_noop!(
            Pouw::reveal_proof(
                RuntimeOrigin::signed(1),
                [7u8; 32].into(),
                1_000,
                800,
                gradient(),
                100,
                42,
                model_cid(),
            ),
            Error::<Test>::NoCommit
        );
    });
}

#[test]
fn attack_same_block_reveal_is_rejected() {
    new_test_ext().execute_with(|| {
        commit_only(1, 42);
        assert_noop!(
            Pouw::reveal_proof(
                RuntimeOrigin::signed(1),
                [7u8; 32].into(),
                1_000,
                800,
                gradient(),
                100,
                42,
                model_cid(),
            ),
            Error::<Test>::RevealTooEarly
        );
    });
}

#[test]
fn attack_round0_proof_cannot_be_replayed_in_round1() {
    new_test_ext().execute_with(|| {
        commit_and_reveal(1);
        verify_honest(2, 1);
        settle_round();
        assert_eq!(CurrentRound::<Test>::get(), 1);

        // Replaying the Round 0 payload in Round 1 fails: no commit for the new round.
        System::set_block_number(System::block_number().saturating_add(1));
        assert_noop!(
            Pouw::reveal_proof(
                RuntimeOrigin::signed(1),
                [7u8; 32].into(),
                1_000,
                800,
                gradient(),
                100,
                42,
                model_cid(),
            ),
            Error::<Test>::NoCommit
        );

        // Even if the miner recommits the old hash, RoundSeed/round binding rejects reveal.
        let old_commitment = commitment_for(
            1,
            0,
            &[7u8; 32].into(),
            1_000,
            800,
            &gradient(),
            100,
            42,
            &model_cid(),
        );
        assert_ok!(Pouw::commit_proof(RuntimeOrigin::signed(1), old_commitment));
        System::set_block_number(System::block_number().saturating_add(1));
        assert_noop!(
            Pouw::reveal_proof(
                RuntimeOrigin::signed(1),
                [7u8; 32].into(),
                1_000,
                800,
                gradient(),
                100,
                42,
                model_cid(),
            ),
            Error::<Test>::InvalidReveal
        );
    });
}

#[test]
fn attack_reveal_with_tampered_gradient_or_nonce_is_rejected() {
    new_test_ext().execute_with(|| {
        commit_only(1, 42);
        System::set_block_number(2);
        assert_noop!(
            Pouw::reveal_proof(
                RuntimeOrigin::signed(1),
                [7u8; 32].into(),
                1_000,
                800,
                fake_gradient(),
                100,
                42,
                model_cid(),
            ),
            Error::<Test>::InvalidReveal
        );
        assert_noop!(
            Pouw::reveal_proof(
                RuntimeOrigin::signed(1),
                [7u8; 32].into(),
                1_000,
                800,
                gradient(),
                100,
                43,
                model_cid(),
            ),
            Error::<Test>::InvalidReveal
        );
    });
}

#[test]
fn attack_double_commit_and_double_reveal_are_rejected() {
    new_test_ext().execute_with(|| {
        let c = commit_only(1, 42);
        assert_noop!(
            Pouw::commit_proof(RuntimeOrigin::signed(1), c),
            Error::<Test>::AlreadyCommitted
        );
        System::set_block_number(2);
        reveal_default(1, 42);
        assert_noop!(
            Pouw::reveal_proof(
                RuntimeOrigin::signed(1),
                [7u8; 32].into(),
                1_000,
                800,
                gradient(),
                100,
                42,
                model_cid(),
            ),
            Error::<Test>::AlreadyRevealed
        );
    });
}

#[test]
fn attack_commitment_is_bound_to_round_seed() {
    new_test_ext().execute_with(|| {
        let seed_before = RoundSeed::<Test>::get();
        commit_only(1, 42);
        System::set_block_number(2);
        // Changing the seed after commit invalidates the reveal.
        RoundSeed::<Test>::put(sp_core::H256::from([9u8; 32]));
        assert_ne!(RoundSeed::<Test>::get(), seed_before);
        assert_noop!(
            Pouw::reveal_proof(
                RuntimeOrigin::signed(1),
                [7u8; 32].into(),
                1_000,
                800,
                gradient(),
                100,
                42,
                model_cid(),
            ),
            Error::<Test>::InvalidReveal
        );
    });
}

// ---------------------------------------------------------------------------
// 4. Collusion, lazy validators, whistleblower
// ---------------------------------------------------------------------------

#[test]
fn attack_fake_gradients_accepted_when_validator_lies_about_similarity() {
    new_test_ext().execute_with(|| {
        assert_ok!(Pouw::register_miner(
            RuntimeOrigin::signed(1),
            VramTier::Tier1
        ));
        let merkle: sp_core::H256 = [1u8; 32].into();
        let grad = fake_gradient();
        let cid = model_cid();
        let commitment = commitment_for(1, 0, &merkle, 1_000, 1, &grad, 100, 7, &cid);
        assert_ok!(Pouw::commit_proof(RuntimeOrigin::signed(1), commitment));
        System::set_block_number(2);
        assert_ok!(Pouw::reveal_proof(
            RuntimeOrigin::signed(1),
            merkle,
            1_000,
            1,
            grad,
            100,
            7,
            cid,
        ));

        // Honest validator attests the real training sketch; fake miner gradients are rejected.
        register_validator(2);
        let _ = Pouw::verify_proof(RuntimeOrigin::signed(2), 1, gradient());
        register_validator(3);
        let _ = Pouw::verify_proof(RuntimeOrigin::signed(3), 1, gradient());
        assert!(
            !Reveals::<Test>::get(0, 1).expect("reveal").valid,
            "fake gradients were accepted because similarity_ppm is caller-supplied"
        );
        assert_eq!(MinerWork::<Test>::get(0, 1), 0);
    });
}

#[test]
fn attack_miner_can_self_verify_own_proof() {
    new_test_ext().execute_with(|| {
        commit_and_reveal(1);
        register_validator(1);
        assert!(
            Pouw::verify_proof(RuntimeOrigin::signed(1), 1, gradient()).is_err(),
            "miner was allowed to verify their own proof"
        );
    });
}

#[test]
fn attack_lazy_validator_accepting_canary_is_slashed() {
    new_test_ext().execute_with(|| {
        register_validator(2);
        let canary = Canary::<Test>::get().expect("canary");
        let before = Balances::free_balance(2);
        assert_ok!(Pouw::verify_canary(
            RuntimeOrigin::signed(2),
            canary.gradient
        ));
        assert!(SlashedValidators::<Test>::get(2));
        assert_eq!(Balances::free_balance(2), before - VALIDATOR_BOND);
    });
}

#[test]
fn attack_lazy_validator_can_skip_canary_and_still_earn() {
    new_test_ext().execute_with(|| {
        commit_and_reveal(1);
        // Validator never answers the honeypot, but still verifies a miner proof.
        verify_honest(2, 1);
        settle_round();
        assert_eq!(
            ImmatureBalance::<Test>::get(2),
            0,
            "lazy validator skipped the canary and still received the validator reward"
        );
    });
}

#[test]
fn attack_zero_balance_lazy_validator_is_marked_slashed_but_pays_nothing() {
    new_test_ext().execute_with(|| {
        assert_eq!(Balances::free_balance(4), 0);
        assert_ok!(Pouw::open_miner_account(RuntimeOrigin::none(), 4));
        let canary = Canary::<Test>::get().expect("canary");
        assert!(
            Pouw::verify_canary(RuntimeOrigin::signed(4), canary.gradient).is_err(),
            "unregistered zero-balance account was allowed to answer the canary"
        );
        assert!(!SlashedValidators::<Test>::get(4));
    });
}

#[test]
fn attack_anyone_can_verify_without_validator_bond() {
    new_test_ext().execute_with(|| {
        commit_and_reveal(1);
        fund(7, 1); // existential-level account, no 500 BTAI validator bond
        assert!(
            Pouw::verify_proof(RuntimeOrigin::signed(7), 1, gradient()).is_err(),
            "unbonded account was allowed to verify a proof"
        );
    });
}

#[test]
fn attack_honest_canary_reject_then_fraud_report_during_maturity() {
    new_test_ext().execute_with(|| {
        BondRequired::<Test>::put(true);
        assert_ok!(Pouw::register_miner(
            RuntimeOrigin::signed(1),
            VramTier::Tier1
        ));
        answer_canary_honestly(2);

        let merkle: sp_core::H256 = [7u8; 32].into();
        let grad = fake_gradient();
        let cid = model_cid();
        let commitment = commitment_for(1, 0, &merkle, 1_000, 800, &grad, 100, 42, &cid);
        assert_ok!(Pouw::commit_proof(RuntimeOrigin::signed(1), commitment));
        System::set_block_number(2);
        assert_ok!(Pouw::reveal_proof(
            RuntimeOrigin::signed(1),
            merkle,
            1_000,
            800,
            grad,
            100,
            42,
            cid,
        ));
        register_validator(2);
        assert_ok!(Pouw::verify_proof(
            RuntimeOrigin::signed(2),
            1,
            fake_gradient()
        ));
        settle_round();

        let reporter_before = Balances::free_balance(3);
        let immature = ImmatureBalance::<Test>::get(1);
        assert_ok!(Pouw::report_fraud(
            RuntimeOrigin::signed(3),
            0,
            1,
            gradient()
        ));
        confirm_fraud(1, gradient());
        assert_eq!(
            Balances::free_balance(3),
            reporter_before + (MINER_BOND + immature) / 2
        );
        assert!(SlashedValidators::<Test>::get(2));
        assert!(!Reveals::<Test>::get(0, 1).expect("reveal").valid);
    });
}

#[test]
fn attack_forged_similarity_lets_reporter_slash_honest_miner() {
    new_test_ext().execute_with(|| {
        BondRequired::<Test>::put(true);
        commit_and_reveal(1);
        verify_honest(2, 1);
        assert!(Reveals::<Test>::get(0, 1).expect("reveal").valid);
        settle_round();

        // A reporter who attests the honest sketch cannot slash a valid proof; the false
        // reporter is slashed instead.
        let miner_before = Miners::<Test>::get(1).expect("miner");
        assert_ok!(Pouw::report_fraud(
            RuntimeOrigin::signed(3),
            0,
            1,
            gradient()
        ));
        assert!(Reveals::<Test>::get(0, 1).expect("reveal").valid);
        assert!(Miners::<Test>::get(1).expect("miner").active);
        assert_eq!(
            Miners::<Test>::get(1).expect("miner").bonded,
            miner_before.bonded
        );
        assert!(Balances::free_balance(3) < 10_000 * UNIT);
    });
}

#[test]
fn attack_report_fraud_on_unverified_proof_griefs_miner() {
    new_test_ext().execute_with(|| {
        BondRequired::<Test>::put(true);
        commit_and_reveal(1);
        assert!(!Reveals::<Test>::get(0, 1).expect("reveal").verified);

        let result = Pouw::report_fraud(RuntimeOrigin::signed(3), 0, 1, fake_gradient());
        assert!(
            result.is_err(),
            "unverified honest reveal was slashable before any validator check"
        );
    });
}

#[test]
fn attack_miner_unregister_before_verify_escapes_bond_slash() {
    new_test_ext().execute_with(|| {
        BondRequired::<Test>::put(true);
        commit_and_reveal(1);
        assert_eq!(Miners::<Test>::get(1).expect("miner").bonded, MINER_BOND);

        assert_noop!(
            Pouw::unregister_miner(RuntimeOrigin::signed(1)),
            Error::<Test>::MinerBusy
        );
        assert_eq!(Miners::<Test>::get(1).expect("miner").bonded, MINER_BOND);
        register_validator(2);
        assert_ok!(Pouw::verify_proof(
            RuntimeOrigin::signed(2),
            1,
            fake_gradient()
        ));
        fund(6, 100 * UNIT);
        register_validator(6);
        assert_ok!(Pouw::verify_proof(
            RuntimeOrigin::signed(6),
            1,
            fake_gradient()
        ));
        assert!(!Miners::<Test>::get(1).expect("miner").active);
    });
}

#[test]
fn attack_fraud_window_closes_after_maturity() {
    new_test_ext().execute_with(|| {
        commit_and_reveal(1);
        verify_honest(2, 1);
        settle_round();
        System::set_block_number(151);
        assert_noop!(
            Pouw::report_fraud(RuntimeOrigin::signed(3), 0, 1, fake_gradient()),
            Error::<Test>::FraudWindowClosed
        );
    });
}

#[test]
fn attack_canary_payload_is_always_loss_increasing() {
    new_test_ext().execute_with(|| {
        let canary = Canary::<Test>::get().expect("canary");
        assert!(canary.active);
        assert!(canary.loss_after > canary.loss_before);
    });
}

#[test]
fn attack_tier1_miner_cannot_reveal_tier3_task() {
    new_test_ext().execute_with(|| {
        assert_ok!(Pouw::submit_task(
            RuntimeOrigin::signed(1),
            cid(b"bafy-model"),
            cid(b"bafy-data"),
            VramTier::Tier3,
            10 * UNIT,
            1,
        ));
        settle_round();
        assert_ok!(Pouw::register_miner(
            RuntimeOrigin::signed(3),
            VramTier::Tier1
        ));
        let merkle: sp_core::H256 = [7u8; 32].into();
        let grad = gradient();
        let cid = model_cid();
        let commitment = commitment_for(3, 1, &merkle, 1_000, 800, &grad, 100, 42, &cid);
        assert_ok!(Pouw::commit_proof(RuntimeOrigin::signed(3), commitment));
        System::set_block_number(52);
        assert_noop!(
            Pouw::reveal_proof(
                RuntimeOrigin::signed(3),
                merkle,
                1_000,
                800,
                grad,
                100,
                42,
                cid,
            ),
            Error::<Test>::TierTooLow
        );
    });
}

#[test]
fn attack_miner_self_reports_tier3_without_hardware_attestation() {
    new_test_ext().execute_with(|| {
        assert_ok!(Pouw::submit_task(
            RuntimeOrigin::signed(1),
            cid(b"bafy-model"),
            cid(b"bafy-data"),
            VramTier::Tier3,
            10 * UNIT,
            1,
        ));
        settle_round();
        // Account 3 has no GPU check on-chain; claiming Tier3 is enough.
        assert_ok!(Pouw::register_miner(
            RuntimeOrigin::signed(3),
            VramTier::Tier3
        ));
        let merkle: sp_core::H256 = [7u8; 32].into();
        let grad = gradient();
        let cid = model_cid();
        let commitment = commitment_for(3, 1, &merkle, 1_000, 800, &grad, 100, 42, &cid);
        assert_ok!(Pouw::commit_proof(RuntimeOrigin::signed(3), commitment));
        System::set_block_number(52);
        // On-chain tier is self-reported; a claimed Tier3 account can reveal a Tier3 task.
        // The Python miner refuses tasks above the detected hardware tier.
        assert_ok!(Pouw::reveal_proof(
            RuntimeOrigin::signed(3),
            merkle,
            1_000,
            800,
            grad,
            100,
            42,
            cid,
        ));
    });
}

// ---------------------------------------------------------------------------
// 5. Difficulty, bootstrap, DAA
// ---------------------------------------------------------------------------

#[test]
fn attack_block_9999_still_allows_unbonded_mining() {
    new_test_ext().execute_with(|| {
        System::set_block_number(9_999);
        Pouw::on_initialize(9_999);
        assert!(!BondRequired::<Test>::get());
        assert_ok!(Pouw::register_miner(
            RuntimeOrigin::signed(1),
            VramTier::Tier1
        ));
        assert_eq!(Miners::<Test>::get(1).expect("miner").bonded, 0);
    });
}

#[test]
fn attack_block_10000_activates_mandatory_bond() {
    new_test_ext().execute_with(|| {
        assert_ok!(Pouw::register_miner(
            RuntimeOrigin::signed(1),
            VramTier::Tier1
        ));
        assert!(!BondRequired::<Test>::get());

        System::set_block_number(10_000);
        Pouw::on_initialize(10_000);
        assert!(BondRequired::<Test>::get());

        assert_noop!(
            Pouw::commit_proof(RuntimeOrigin::signed(1), [1u8; 32].into()),
            Error::<Test>::BondRequired
        );

        assert_ok!(Pouw::post_miner_bond(RuntimeOrigin::signed(1)));
        assert_eq!(Miners::<Test>::get(1).expect("miner").bonded, MINER_BOND);
        assert_ok!(Pouw::commit_proof(
            RuntimeOrigin::signed(1),
            [1u8; 32].into()
        ));
    });
}

#[test]
fn attack_unfunded_miner_cannot_post_bond_at_transition() {
    new_test_ext().execute_with(|| {
        assert_ok!(Pouw::open_miner_account(RuntimeOrigin::none(), 4));
        assert_ok!(Pouw::register_miner(
            RuntimeOrigin::signed(4),
            VramTier::Tier1
        ));
        System::set_block_number(10_000);
        Pouw::on_initialize(10_000);
        assert!(BondRequired::<Test>::get());
        assert_noop!(
            Pouw::post_miner_bond(RuntimeOrigin::signed(4)),
            Error::<Test>::InsufficientBond
        );
        assert_noop!(
            Pouw::register_miner(RuntimeOrigin::signed(5), VramTier::Tier1),
            Error::<Test>::InsufficientBond
        );
    });
}

#[test]
fn attack_daa_clamps_extreme_upward_spike_to_4x() {
    new_test_ext().execute_with(|| {
        let old = Difficulty::<Test>::get();
        assert_eq!(old, 100);
        // Target = 8 completions * 20 rounds = 160. Flood the window.
        DaaCompletions::<Test>::put(10_000);
        CurrentRound::<Test>::put(19);
        System::set_block_number(1_000);
        Pouw::on_initialize(1_000);
        assert_eq!(CurrentRound::<Test>::get(), 20);
        assert_eq!(Difficulty::<Test>::get(), old.saturating_mul(4));
    });
}

#[test]
fn attack_daa_clamps_extreme_downward_drop_to_quarter() {
    new_test_ext().execute_with(|| {
        Difficulty::<Test>::put(1_000);
        DaaCompletions::<Test>::put(0);
        CurrentRound::<Test>::put(19);
        System::set_block_number(1_000);
        Pouw::on_initialize(1_000);
        assert_eq!(Difficulty::<Test>::get(), 250);
    });
}

#[test]
fn attack_daa_never_sets_difficulty_below_one() {
    new_test_ext().execute_with(|| {
        Difficulty::<Test>::put(1);
        DaaCompletions::<Test>::put(0);
        CurrentRound::<Test>::put(19);
        System::set_block_number(1_000);
        Pouw::on_initialize(1_000);
        assert_eq!(Difficulty::<Test>::get(), 1);
    });
}

#[test]
fn attack_insufficient_iterations_rejected() {
    new_test_ext().execute_with(|| {
        assert_ok!(Pouw::register_miner(
            RuntimeOrigin::signed(1),
            VramTier::Tier1
        ));
        let merkle: sp_core::H256 = [7u8; 32].into();
        let grad = gradient();
        let cid = model_cid();
        let commitment = commitment_for(1, 0, &merkle, 1_000, 800, &grad, 1, 42, &cid);
        assert_ok!(Pouw::commit_proof(RuntimeOrigin::signed(1), commitment));
        System::set_block_number(2);
        assert_noop!(
            Pouw::reveal_proof(
                RuntimeOrigin::signed(1),
                merkle,
                1_000,
                800,
                grad,
                1,
                42,
                cid,
            ),
            Error::<Test>::InsufficientWork
        );
    });
}

#[test]
fn attack_loss_not_improved_rejected_at_reveal() {
    new_test_ext().execute_with(|| {
        assert_ok!(Pouw::register_miner(
            RuntimeOrigin::signed(1),
            VramTier::Tier1
        ));
        let merkle: sp_core::H256 = [7u8; 32].into();
        let grad = gradient();
        let cid = model_cid();
        let commitment = commitment_for(1, 0, &merkle, 800, 800, &grad, 100, 42, &cid);
        assert_ok!(Pouw::commit_proof(RuntimeOrigin::signed(1), commitment));
        System::set_block_number(2);
        assert_noop!(
            Pouw::reveal_proof(
                RuntimeOrigin::signed(1),
                merkle,
                800,
                800,
                grad,
                100,
                42,
                cid,
            ),
            Error::<Test>::LossNotImproved
        );
    });
}

#[test]
fn attack_empty_gradient_rejected() {
    new_test_ext().execute_with(|| {
        assert_ok!(Pouw::register_miner(
            RuntimeOrigin::signed(1),
            VramTier::Tier1
        ));
        let merkle: sp_core::H256 = [7u8; 32].into();
        let grad = BoundedVec::<i32, ConstU32<64>>::default();
        let cid = model_cid();
        let commitment = commitment_for(1, 0, &merkle, 1_000, 800, &grad, 100, 42, &cid);
        assert_ok!(Pouw::commit_proof(RuntimeOrigin::signed(1), commitment));
        System::set_block_number(2);
        assert_noop!(
            Pouw::reveal_proof(
                RuntimeOrigin::signed(1),
                merkle,
                1_000,
                800,
                grad,
                100,
                42,
                cid,
            ),
            Error::<Test>::EmptyGradient
        );
    });
}

#[test]
fn attack_similarity_above_scale_rejected() {
    new_test_ext().execute_with(|| {
        commit_and_reveal(1);
        register_validator(2);
        assert_noop!(
            Pouw::verify_proof(
                RuntimeOrigin::signed(2),
                1,
                BoundedVec::<i32, ConstU32<64>>::default(),
            ),
            Error::<Test>::EmptyGradient
        );
    });
}

#[test]
fn attack_genesis_round_seed_is_zero_until_first_settlement() {
    new_test_ext().execute_with(|| {
        assert_ne!(
            RoundSeed::<Test>::get(),
            sp_core::H256::zero(),
            "genesis leaves RoundSeed at the default zero hash"
        );
    });
}

#[test]
fn attack_on_initialize_weight_is_constant_under_unlock_load() {
    new_test_ext().execute_with(|| {
        commit_and_reveal(1);
        verify_honest(2, 1);
        settle_round();
        let unlock_at = 50 + 100;
        System::set_block_number(unlock_at);
        let weight = Pouw::on_initialize(unlock_at);
        let declared = <() as crate::WeightInfo>::on_initialize()
            .saturating_add(Pouw::session_planning_weight());
        assert_eq!(weight, declared);
        assert_eq!(ImmatureBalance::<Test>::get(1), 0);
    });
}

#[test]
fn attack_historical_commit_reveal_storage_is_not_pruned() {
    new_test_ext().execute_with(|| {
        commit_and_reveal(1);
        assert!(Commits::<Test>::contains_key(0, 1));
        assert!(Reveals::<Test>::contains_key(0, 1));
        settle_round();
        assert!(
            Commits::<Test>::contains_key(0, 1),
            "round 0 evidence must remain during the fraud/maturity window"
        );
        System::set_block_number(151);
        Pouw::on_initialize(151);
        assert!(
            !Commits::<Test>::contains_key(0, 1),
            "round 0 commit was not pruned after maturity"
        );
        assert!(
            !Reveals::<Test>::contains_key(0, 1),
            "round 0 reveal was not pruned after maturity"
        );
        assert_eq!(MinerWork::<Test>::get(0, 1), 0);
        assert_eq!(ValidatorWork::<Test>::get(0, 2), 0);
    });
}

#[test]
fn attack_paid_task_cids_are_not_fetched_or_format_checked_on_chain() {
    new_test_ext().execute_with(|| {
        // On-chain tasks accept any non-empty CID bytes, including a .pkl filename.
        assert!(
            Pouw::submit_task(
                RuntimeOrigin::signed(1),
                cid(b"malicious-model.pkl"),
                cid(b"javascript:alert(1)"),
                VramTier::Tier1,
                10 * UNIT,
                1,
            )
            .is_err(),
            "on-chain task accepted a .pkl CID with no format check"
        );
    });
}
