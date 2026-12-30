use crate::{
    mock::*, ActiveSessionValidators, BondRequired, Call, Canary, Difficulty, Error, Event,
    FallbackActive, GenesisAuthorities, GenesisMessage, ImmatureBalance, JailedValidators,
    MinerCount, MinerIdleRounds, MinerInfo, Miners, Reveals, SlashedValidators, Tasks,
    ValidatorInfo, Validators, VramTier, CurrentRound, DEFAULT_GENESIS_MESSAGE, STORAGE_VERSION,
};
use pallet_session::SessionManager;
use crate::WeightInfo;
use frame_support::{
    assert_noop, assert_ok,
    dispatch::{GetDispatchInfo, Pays},
    traits::{
        ConstU32, Currency, GetCallIndex, GetStorageVersion, Hooks, ReservableCurrency,
        StorageVersion,
    },
    BoundedVec,
};

fn cid(bytes: &[u8]) -> BoundedVec<u8, ConstU32<128>> {
    BoundedVec::try_from(bytes.to_vec()).unwrap()
}

fn gradient() -> BoundedVec<i32, ConstU32<64>> {
    BoundedVec::try_from((0..64).map(|i| (i as i32) + 1).collect::<Vec<_>>()).unwrap()
}

fn fake_gradient() -> BoundedVec<i32, ConstU32<64>> {
    BoundedVec::try_from((0..64).map(|i| 1_000 - (i as i32) * 7).collect::<Vec<_>>()).unwrap()
}

fn short_gradient() -> BoundedVec<i32, ConstU32<64>> {
    BoundedVec::try_from(vec![1, 2, 3, 4]).unwrap()
}

fn honest_canary_gradient() -> BoundedVec<i32, ConstU32<64>> {
    let canary = Canary::<Test>::get().expect("canary");
    let mut values: Vec<i32> = canary.gradient.iter().map(|v| v.saturating_neg()).collect();
    if values.iter().all(|v| *v == 0) {
        values = (0..64).map(|i| (i as i32) + 1).collect();
    }
    BoundedVec::try_from(values).unwrap()
}

fn confirm_fraud(round: u64, miner: u64, reporter_gradient: BoundedVec<i32, ConstU32<64>>) {
    for validator in [4u64, 5u64] {
        if Balances::free_balance(validator) < 100 * UNIT {
            let _ = Balances::deposit_creating(&validator, 100 * UNIT);
        }
        register_validator(validator);
        assert_ok!(Pouw::verify_proof(
            RuntimeOrigin::signed(validator),
            miner,
            reporter_gradient.clone()
        ));
    }
    let _ = round;
}

fn model_cid() -> BoundedVec<u8, ConstU32<128>> {
    cid(b"bafy-best-model")
}

fn register_validator(who: u64) {
    if Validators::<Test>::get(who).is_none() {
        assert_ok!(Pouw::register_validator(RuntimeOrigin::signed(who)));
    }
}

fn fund_producer(who: u64) {
    if Balances::free_balance(who) < 1_000 * UNIT {
        let _ = Balances::deposit_creating(&who, 1_000 * UNIT);
    }
}

fn register_producer(who: u64) {
    fund_producer(who);
    if crate::BlockProducers::<Test>::get(who).is_none() {
        assert_ok!(Pouw::register_block_producer(RuntimeOrigin::signed(who)));
    }
}

fn register_producers(ids: &[u64]) {
    for who in ids {
        register_producer(*who);
    }
}

fn commit_and_reveal(miner: u64) {
    assert_ok!(Pouw::register_miner(
        RuntimeOrigin::signed(miner),
        VramTier::Tier1
    ));
    let merkle = [7u8; 32].into();
    let grad = gradient();
    let cid = model_cid();
    let commitment = crate::Pallet::<Test>::proof_commitment(
        &miner, 0, &merkle, 1_000, 800, &grad, 100, 42, &cid,
    );
    assert_ok!(Pouw::commit_proof(RuntimeOrigin::signed(miner), commitment));
    System::set_block_number(2);
    assert_ok!(Pouw::reveal_proof(
        RuntimeOrigin::signed(miner),
        merkle,
        1_000,
        800,
        grad,
        100,
        42,
        cid,
    ));
}

fn verify_honest(validator: u64, miner: u64) {
    register_validator(validator);
    assert_ok!(Pouw::verify_proof(
        RuntimeOrigin::signed(validator),
        miner,
        gradient()
    ));
}

fn settle_round() {
    settle_round_at(50);
}

fn settle_round_at(block: u64) {
    System::set_block_number(block);
    Pouw::on_initialize(block);
}

#[test]
fn genesis_installs_fallback_task() {
    new_test_ext().execute_with(|| {
        assert!(FallbackActive::<Test>::get());
        assert_eq!(Difficulty::<Test>::get(), 100);
        assert!(Canary::<Test>::get().is_some());
    });
}

#[test]
fn genesis_inscribes_immutable_nyt_timestamp_proof() {
    new_test_ext().execute_with(|| {
        assert_eq!(GenesisMessage::<Test>::get().as_slice(), DEFAULT_GENESIS_MESSAGE);
        assert_eq!(
            core::str::from_utf8(DEFAULT_GENESIS_MESSAGE).unwrap(),
            "NYT 22/Dec/2026: U.S. Seizes Second Oil Tanker Off Venezuela"
        );
    });
}

#[test]
fn submit_paid_task_disables_fallback() {
    new_test_ext().execute_with(|| {
        assert_ok!(Pouw::submit_task(
            RuntimeOrigin::signed(1),
            cid(b"bafy-model"),
            cid(b"bafy-data"),
            VramTier::Tier2,
            10 * UNIT,
            1,
        ));
        assert!(FallbackActive::<Test>::get());
        assert_eq!(crate::CurrentTaskId::<Test>::get(), 0);
        settle_round();
        assert!(!FallbackActive::<Test>::get());
        assert_eq!(crate::CurrentTaskId::<Test>::get(), 1);
        assert_eq!(Balances::reserved_balance(1), 10 * UNIT);
        let task = Tasks::<Test>::get(1).expect("paid task");
        assert_eq!(task.bounty, 10 * UNIT);
        assert_eq!(task.remaining_bounty, 10 * UNIT);
        assert_eq!(task.epochs, 1);
    });
}

#[test]
fn commit_reveal_and_verify_roundtrip() {
    new_test_ext().execute_with(|| {
        commit_and_reveal(1);
        verify_honest(2, 1);
    });
}

#[test]
fn reveal_in_same_block_is_rejected() {
    new_test_ext().execute_with(|| {
        assert_ok!(Pouw::register_miner(
            RuntimeOrigin::signed(1),
            VramTier::Tier1
        ));
        let merkle = [7u8; 32].into();
        let grad = gradient();
        let cid = model_cid();
        let commitment = crate::Pallet::<Test>::proof_commitment(
            &1, 0, &merkle, 1_000, 800, &grad, 100, 42, &cid,
        );
        assert_ok!(Pouw::commit_proof(RuntimeOrigin::signed(1), commitment));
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
            Error::<Test>::RevealTooEarly
        );
    });
}

#[test]
fn smooth_halving_starts_at_initial_reward() {
    new_test_ext().execute_with(|| {
        assert_eq!(crate::Pallet::<Test>::round_reward(0), 100 * UNIT);
        assert!(crate::Pallet::<Test>::round_reward(105_000) < 100 * UNIT);
        assert!(crate::Pallet::<Test>::round_reward(210_000) <= 50 * UNIT);
    });
}

#[test]
fn lazy_validator_accepting_canary_is_slashed() {
    new_test_ext().execute_with(|| {
        register_validator(2);
        let canary = Canary::<Test>::get().expect("canary");
        let before = Balances::free_balance(2);
        assert_ok!(Pouw::verify_canary(
            RuntimeOrigin::signed(2),
            canary.gradient
        ));
        assert!(SlashedValidators::<Test>::get(2));
        assert_eq!(Balances::free_balance(2), before - 10 * UNIT);
        System::assert_has_event(
            Event::CanaryAccepted {
                round: 0,
                validator: 2,
                slashed: 10 * UNIT,
            }
            .into(),
        );
    });
}

#[test]
fn honest_validator_rejecting_canary_is_rewarded_work() {
    new_test_ext().execute_with(|| {
        register_validator(2);
        assert_ok!(Pouw::verify_canary(
            RuntimeOrigin::signed(2),
            honest_canary_gradient()
        ));
        assert!(!SlashedValidators::<Test>::get(2));
        System::assert_has_event(
            Event::CanaryRejected {
                round: 0,
                validator: 2,
            }
            .into(),
        );
    });
}

#[test]
fn report_fraud_pays_reporter_half_and_burns_half() {
    new_test_ext().execute_with(|| {
        BondRequired::<Test>::put(true);
        assert_ok!(Pouw::register_miner(
            RuntimeOrigin::signed(1),
            VramTier::Tier1
        ));
        assert_eq!(Miners::<Test>::get(1).unwrap().bonded, 1 * UNIT);
        register_validator(2);

        let merkle = [7u8; 32].into();
        let grad = fake_gradient();
        let cid = model_cid();
        let commitment = crate::Pallet::<Test>::proof_commitment(
            &1, 0, &merkle, 1_000, 800, &grad, 100, 42, &cid,
        );
        assert_ok!(Pouw::commit_proof(RuntimeOrigin::signed(1), commitment));
        System::set_block_number(2);
        assert_ok!(Pouw::reveal_proof(
            RuntimeOrigin::signed(1),
            merkle,
            1_000,
            800,
            grad.clone(),
            100,
            42,
            cid,
        ));
        // Colluding validator attests the same fake sketch, so on-chain similarity is high.
        assert_ok!(Pouw::verify_proof(RuntimeOrigin::signed(2), 1, grad));
        settle_round();
        for validator in [4u64, 5u64] {
            let _ = Balances::deposit_creating(&validator, 100 * UNIT);
        }

        let reporter_before = Balances::free_balance(3);
        let issuance_before = Balances::total_issuance();
        let immature = ImmatureBalance::<Test>::get(1);
        assert_ok!(Pouw::report_fraud(
            RuntimeOrigin::signed(3),
            0,
            1,
            gradient()
        ));
        assert!(Reveals::<Test>::get(0, 1).unwrap().valid);
        confirm_fraud(0, 1, gradient());

        let seized = 1 * UNIT + immature;
        assert_eq!(Balances::free_balance(3), reporter_before + seized / 2);
        assert_eq!(
            Balances::total_issuance(),
            issuance_before - seized / 2 - 10 * UNIT
        );
        assert!(Miners::<Test>::get(1).map(|m| !m.active).unwrap_or(true));
        assert!(SlashedValidators::<Test>::get(2));
        assert!(!Reveals::<Test>::get(0, 1).unwrap().valid);
    });
}

#[test]
fn report_fraud_rejected_after_maturity_window() {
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
fn third_free_proof_in_same_block_is_rate_limited() {
    new_test_ext().execute_with(|| {
        assert_ok!(Pouw::register_miner(
            RuntimeOrigin::signed(1),
            VramTier::Tier1
        ));
        assert_ok!(Pouw::commit_proof(
            RuntimeOrigin::signed(1),
            [1u8; 32].into()
        ));
        // Failed reveals roll back storage, so fill the per-account quota explicitly and
        // assert the next feeless proof is rejected.
        crate::FreeProofsByAccount::<Test>::insert(1, (System::block_number(), 2));
        assert_noop!(
            Pouw::commit_proof(RuntimeOrigin::signed(1), [2u8; 32].into()),
            Error::<Test>::ProofRateLimited
        );
    });
}

#[test]
fn zero_balance_validator_can_register_and_verify_during_bootstrap() {
    new_test_ext().execute_with(|| {
        assert_eq!(Balances::free_balance(4), 0);
        assert_ok!(Pouw::open_miner_account(RuntimeOrigin::none(), 4));

        let registered = Pouw::register_validator(RuntimeOrigin::signed(4)).expect("register");
        assert_eq!(registered.pays_fee, Pays::No);
        assert!(Validators::<Test>::get(4).is_some());

        commit_and_reveal(1);
        let verified =
            Pouw::verify_proof(RuntimeOrigin::signed(4), 1, gradient()).expect("verify");
        assert_eq!(verified.pays_fee, Pays::No);

        let canary = Pouw::verify_canary(RuntimeOrigin::signed(4), honest_canary_gradient())
            .expect("canary");
        assert_eq!(canary.pays_fee, Pays::No);
    });
}

#[test]
fn validator_bootstrap_calls_pay_fees_after_bootstrap_window() {
    new_test_ext().execute_with(|| {
        System::set_block_number(10_000);
        Pouw::on_initialize(10_000);
        assert!(BondRequired::<Test>::get());

        let registered = Pouw::register_validator(RuntimeOrigin::signed(2)).expect("register");
        assert_eq!(registered.pays_fee, Pays::Yes);
        assert_eq!(
            Validators::<Test>::get(2).expect("validator").bonded,
            10 * UNIT
        );
    });
}

#[test]
fn failed_bootstrap_validator_calls_still_pay_fees() {
    new_test_ext().execute_with(|| {
        register_validator(2);
        let err = Pouw::register_validator(RuntimeOrigin::signed(2)).expect_err("duplicate");
        assert_eq!(err.post_info.pays_fee, Pays::Yes);
    });
}

#[test]
fn zero_balance_account_can_be_opened_and_mine() {
    new_test_ext().execute_with(|| {
        assert_eq!(Balances::free_balance(4), 0);
        assert_ok!(Pouw::open_miner_account(RuntimeOrigin::none(), 4));
        assert_ok!(Pouw::register_miner(
            RuntimeOrigin::signed(4),
            VramTier::Tier1
        ));

        let merkle = [7u8; 32].into();
        let grad = gradient();
        let cid = model_cid();
        let commitment = crate::Pallet::<Test>::proof_commitment(
            &4, 0, &merkle, 1_000, 800, &grad, 100, 42, &cid,
        );
        assert_ok!(Pouw::commit_proof(RuntimeOrigin::signed(4), commitment));
        System::set_block_number(2);
        assert_ok!(Pouw::reveal_proof(
            RuntimeOrigin::signed(4),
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

#[test]
fn round_settlement_publishes_best_model_cid() {
    new_test_ext().execute_with(|| {
        commit_and_reveal(1);
        verify_honest(2, 1);
        register_validator(2);
        assert_ok!(Pouw::verify_canary(
            RuntimeOrigin::signed(2),
            honest_canary_gradient()
        ));

        settle_round();

        System::assert_has_event(
            Event::BestModelPublished {
                round: 0,
                miner: 1,
                model_cid: model_cid(),
                work: Reveals::<Test>::get(0, 1).map(|r| r.work).unwrap_or(0),
            }
            .into(),
        );
        assert!(ImmatureBalance::<Test>::get(1) > 0);
    });
}

#[test]
fn submit_task_rejects_zero_bounty_and_invalid_epochs() {
    new_test_ext().execute_with(|| {
        assert_noop!(
            Pouw::submit_task(
                RuntimeOrigin::signed(1),
                cid(b"bafy-model"),
                cid(b"bafy-data"),
                VramTier::Tier1,
                0,
                1,
            ),
            Error::<Test>::InvalidBounty
        );
        assert_noop!(
            Pouw::submit_task(
                RuntimeOrigin::signed(1),
                cid(b"bafy-model"),
                cid(b"bafy-data"),
                VramTier::Tier1,
                10 * UNIT,
                0,
            ),
            Error::<Test>::InvalidEpochs
        );
        assert_noop!(
            Pouw::submit_task(
                RuntimeOrigin::signed(1),
                cid(b"bafy-model"),
                cid(b"bafy-data"),
                VramTier::Tier1,
                10 * UNIT,
                51,
            ),
            Error::<Test>::InvalidEpochs
        );
    });
}

#[test]
fn submit_task_requires_free_balance_for_escrow() {
    new_test_ext().execute_with(|| {
        assert_noop!(
            Pouw::submit_task(
                RuntimeOrigin::signed(4),
                cid(b"bafy-model"),
                cid(b"bafy-data"),
                VramTier::Tier1,
                10 * UNIT,
                1,
            ),
            Error::<Test>::InsufficientBounty
        );
    });
}

#[test]
fn close_task_refunds_escrowed_bounty() {
    new_test_ext().execute_with(|| {
        let before = Balances::free_balance(1);
        assert_ok!(Pouw::submit_task(
            RuntimeOrigin::signed(1),
            cid(b"bafy-model"),
            cid(b"bafy-data"),
            VramTier::Tier1,
            25 * UNIT,
            3,
        ));
        assert_eq!(Balances::reserved_balance(1), 25 * UNIT);
        assert_ok!(Pouw::close_task(RuntimeOrigin::signed(1), 1));
        assert_eq!(Balances::reserved_balance(1), 0);
        assert_eq!(Balances::free_balance(1), before);
        settle_round();
        assert!(FallbackActive::<Test>::get());
        System::assert_has_event(
            Event::TaskBountyRefunded {
                task_id: 1,
                owner: 1,
                amount: 25 * UNIT,
            }
            .into(),
        );
    });
}

#[test]
fn completed_paid_task_pays_winning_miner() {
    new_test_ext().execute_with(|| {
        assert_ok!(Pouw::submit_task(
            RuntimeOrigin::signed(1),
            cid(b"bafy-model"),
            cid(b"bafy-data"),
            VramTier::Tier1,
            40 * UNIT,
            1,
        ));
        settle_round();
        let miner_before = Balances::free_balance(3);
        let merkle = [7u8; 32].into();
        let grad = gradient();
        let cid = model_cid();
        assert_ok!(Pouw::register_miner(
            RuntimeOrigin::signed(3),
            VramTier::Tier1
        ));
        let commitment = crate::Pallet::<Test>::proof_commitment(
            &3, 1, &merkle, 1_000, 800, &grad, 100, 42, &cid,
        );
        assert_ok!(Pouw::commit_proof(RuntimeOrigin::signed(3), commitment));
        System::set_block_number(52);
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
        verify_honest(2, 3);
        settle_round_at(100);

        assert!(Balances::free_balance(3) >= miner_before + 40 * UNIT);
        assert_eq!(Balances::reserved_balance(1), 0);
        let task = Tasks::<Test>::get(1).expect("paid task");
        assert!(!task.active);
        assert_eq!(task.remaining_bounty, 0);
        System::assert_has_event(
            Event::TaskBountyPaid {
                task_id: 1,
                miner: 3,
                amount: 40 * UNIT,
            }
            .into(),
        );
    });
}

#[test]
fn unfulfilled_paid_task_refunds_owner_after_epochs() {
    new_test_ext().execute_with(|| {
        let before = Balances::free_balance(1);
        assert_ok!(Pouw::submit_task(
            RuntimeOrigin::signed(1),
            cid(b"bafy-model"),
            cid(b"bafy-data"),
            VramTier::Tier1,
            15 * UNIT,
            1,
        ));
        settle_round();
        settle_round_at(100);
        assert_eq!(Balances::reserved_balance(1), 0);
        assert_eq!(Balances::free_balance(1), before);
        let task = Tasks::<Test>::get(1).expect("paid task");
        assert!(!task.active);
        System::assert_has_event(
            Event::TaskBountyRefunded {
                task_id: 1,
                owner: 1,
                amount: 15 * UNIT,
            }
            .into(),
        );
    });
}

#[test]
fn session_manager_selects_registered_bonded_validators() {
    new_test_ext().execute_with(|| {
        register_producers(&[1, 2, 3, 4]);
        let selected = Pouw::session_validators();
        assert_eq!(selected, vec![1, 2, 3, 4]);
        assert_eq!(
            <Pouw as SessionManager<u64>>::new_session(1),
            Some(vec![1, 2, 3, 4])
        );
    });
}

#[test]
fn session_manager_falls_back_to_genesis_when_live_set_is_empty() {
    new_test_ext().execute_with(|| {
        GenesisAuthorities::<Test>::put(
            frame_support::BoundedVec::try_from(vec![42]).unwrap(),
        );
        assert!(Validators::<Test>::iter().next().is_none());
        assert_eq!(Pouw::session_validators(), vec![42]);
        assert_eq!(
            <Pouw as SessionManager<u64>>::new_session(1),
            Some(vec![42])
        );
    });
}

#[test]
fn session_manager_excludes_unbonded_validators_after_bootstrap() {
    new_test_ext().execute_with(|| {
        register_validator(1);
        register_validator(2);
        BondRequired::<Test>::put(true);
        // Account 1 posts the bond by becoming ready; account 2 stays unbonded.
        assert_ok!(Pouw::verify_canary(
            RuntimeOrigin::signed(1),
            honest_canary_gradient()
        ));
        assert_eq!(Validators::<Test>::get(1).unwrap().bonded, 10 * UNIT);
        assert_eq!(Validators::<Test>::get(2).unwrap().bonded, 0);
        // Proof-validator bonds stay isolated from Aura/GRANDPA session selection.
        assert!(Pouw::session_validators().is_empty());
    });
}

#[test]
fn equivocation_slash_jails_and_removes_validator_from_rotation() {
    new_test_ext().execute_with(|| {
        register_validator(1);
        register_validator(2);
        let slashed = Pouw::slash_equivocating_validator(&1);
        assert!(slashed > 0 || Balances::free_balance(1) < 10_000 * UNIT);
        assert!(SlashedValidators::<Test>::get(1));
        assert!(JailedValidators::<Test>::get(1));
        assert!(!Validators::<Test>::get(1).unwrap().active);
        assert!(Pouw::session_validators().is_empty());
        assert_noop!(
            Pouw::verify_canary(RuntimeOrigin::signed(1), honest_canary_gradient()),
            Error::<Test>::ValidatorSlashed
        );
    });
}

#[test]
fn canary_liveness_does_not_jail_validators_that_skip_the_honeypot() {
    new_test_ext().execute_with(|| {
        register_validator(1);
        register_validator(2);
        ActiveSessionValidators::<Test>::put(
            frame_support::BoundedVec::try_from(vec![1, 2]).unwrap(),
        );
        assert_ok!(Pouw::verify_canary(
            RuntimeOrigin::signed(1),
            honest_canary_gradient()
        ));
        settle_round();
        assert!(!JailedValidators::<Test>::get(1));
        assert!(!JailedValidators::<Test>::get(2));
        assert!(Validators::<Test>::get(2).unwrap().active);
        // Proof-validator downtime does not rewrite the block-producer set.
        assert!(Pouw::eligible_block_producers().is_empty());
    });
}

fn assert_non_empty_session_plan(session: u32) {
    match <Pouw as SessionManager<u64>>::new_session(session) {
        Some(validators) => assert!(
            !validators.is_empty(),
            "new_session must never return an empty validator set"
        ),
        None => {}
    }
    match <Pouw as SessionManager<u64>>::new_session_genesis(session) {
        Some(validators) => assert!(
            !validators.is_empty(),
            "new_session_genesis must never return an empty validator set"
        ),
        None => {}
    }
}

#[test]
fn session_manager_never_returns_empty_when_all_validators_are_jailed() {
    new_test_ext().execute_with(|| {
        register_validator(1);
        register_validator(2);
        GenesisAuthorities::<Test>::put(
            frame_support::BoundedVec::try_from(vec![1]).unwrap(),
        );
        Pouw::slash_equivocating_validator(&1);
        Pouw::slash_equivocating_validator(&2);
        assert_eq!(Pouw::session_validators(), vec![1]);
        assert_eq!(
            <Pouw as SessionManager<u64>>::new_session(1),
            Some(vec![1])
        );
        assert_non_empty_session_plan(1);
    });
}

#[test]
fn session_manager_never_returns_empty_when_all_validators_unbond() {
    new_test_ext().execute_with(|| {
        register_validator(1);
        register_validator(2);
        GenesisAuthorities::<Test>::put(
            frame_support::BoundedVec::try_from(vec![1]).unwrap(),
        );
        BondRequired::<Test>::put(true);
        assert_eq!(Validators::<Test>::get(1).unwrap().bonded, 0);
        assert_eq!(Validators::<Test>::get(2).unwrap().bonded, 0);
        assert_eq!(Pouw::session_validators(), vec![1]);
        assert_eq!(
            <Pouw as SessionManager<u64>>::new_session(2),
            Some(vec![1])
        );
        assert_non_empty_session_plan(2);
    });
}

#[test]
fn session_manager_retains_remaining_authority_when_fallback_is_unavailable() {
    new_test_ext().execute_with(|| {
        register_validator(1);
        register_validator(2);
        ActiveSessionValidators::<Test>::put(
            frame_support::BoundedVec::try_from(vec![2]).unwrap(),
        );
        Pouw::slash_equivocating_validator(&1);
        Pouw::slash_equivocating_validator(&2);
        assert!(GenesisAuthorities::<Test>::get().is_empty());
        assert_eq!(Pouw::session_validators(), vec![2]);
        assert_eq!(
            <Pouw as SessionManager<u64>>::new_session(3),
            Some(vec![2])
        );
        assert_non_empty_session_plan(3);
    });
}

#[test]
fn session_manager_returns_none_instead_of_empty_vec_when_no_authority_remains() {
    new_test_ext().execute_with(|| {
        assert!(Pouw::session_validators().is_empty());
        assert_eq!(<Pouw as SessionManager<u64>>::new_session(1), None);
        assert_ne!(
            <Pouw as SessionManager<u64>>::new_session(1),
            Some(vec![])
        );
        assert_non_empty_session_plan(1);
    });
}

#[test]
fn jailed_validator_is_removed_on_the_next_session_plan() {
    new_test_ext().execute_with(|| {
        register_producers(&[1, 2, 3, 4, 5]);
        assert_eq!(Pouw::session_validators(), vec![1, 2, 3, 4, 5]);
        assert_ok!(Pouw::unregister_block_producer(RuntimeOrigin::signed(1)));
        assert_eq!(
            <Pouw as SessionManager<u64>>::new_session(4),
            Some(vec![2, 3, 4, 5])
        );
        // Dropping below the quorum of 4 returns the fallback authority, never an empty set.
        GenesisAuthorities::<Test>::put(
            frame_support::BoundedVec::try_from(vec![2]).unwrap(),
        );
        assert_ok!(Pouw::unregister_block_producer(RuntimeOrigin::signed(5)));
        // After multi-authority mode starts, three remaining producers stay multi.
        assert_eq!(
            <Pouw as SessionManager<u64>>::new_session(5),
            Some(vec![2, 3, 4])
        );
        assert_non_empty_session_plan(5);
    });
}

#[test]
fn lazy_canary_accept_is_removed_from_the_next_session() {
    new_test_ext().execute_with(|| {
        register_validator(2);
        let canary = Canary::<Test>::get().expect("canary");
        assert_ok!(Pouw::verify_canary(
            RuntimeOrigin::signed(2),
            canary.gradient
        ));
        assert!(SlashedValidators::<Test>::get(2));
        assert!(JailedValidators::<Test>::get(2));
        assert!(Pouw::session_validators().is_empty());
    });
}

fn fund(who: u64, amount: u128) {
    let _ = Balances::deposit_creating(&who, amount);
}

fn advance_round(round_end_block: u64) {
    System::set_block_number(round_end_block);
    Pouw::on_initialize(round_end_block);
}

#[test]
fn staged_miner_bond_curve_tracks_active_miner_count() {
    new_test_ext().execute_with(|| {
        MinerCount::<Test>::put(0);
        assert_eq!(crate::Pallet::<Test>::current_miner_bond(), 1 * UNIT);
        MinerCount::<Test>::put(99);
        assert_eq!(crate::Pallet::<Test>::current_miner_bond(), 1 * UNIT);
        MinerCount::<Test>::put(100);
        assert_eq!(crate::Pallet::<Test>::current_miner_bond(), 100 * UNIT);
        MinerCount::<Test>::put(2_047);
        assert_eq!(crate::Pallet::<Test>::current_miner_bond(), 100 * UNIT);
        MinerCount::<Test>::put(2_048);
        assert_eq!(crate::Pallet::<Test>::current_miner_bond(), 1_000 * UNIT);
        MinerCount::<Test>::put(4_095);
        assert_eq!(crate::Pallet::<Test>::current_miner_bond(), 1_000 * UNIT);
    });
}

#[test]
fn register_miner_reserves_staged_bond_for_each_tier() {
    new_test_ext().execute_with(|| {
        BondRequired::<Test>::put(true);

        MinerCount::<Test>::put(99);
        fund(10, 10 * UNIT);
        assert_ok!(Pouw::register_miner(
            RuntimeOrigin::signed(10),
            VramTier::Tier1
        ));
        assert_eq!(Miners::<Test>::get(10).unwrap().bonded, 1 * UNIT);

        MinerCount::<Test>::put(100);
        fund(11, 200 * UNIT);
        assert_ok!(Pouw::register_miner(
            RuntimeOrigin::signed(11),
            VramTier::Tier1
        ));
        assert_eq!(Miners::<Test>::get(11).unwrap().bonded, 100 * UNIT);

        MinerCount::<Test>::put(2_048);
        fund(12, 2_000 * UNIT);
        assert_ok!(Pouw::register_miner(
            RuntimeOrigin::signed(12),
            VramTier::Tier1
        ));
        assert_eq!(Miners::<Test>::get(12).unwrap().bonded, 1_000 * UNIT);
    });
}

#[test]
fn early_one_btai_miner_unregisters_exact_bond_after_tier_rises() {
    new_test_ext().execute_with(|| {
        BondRequired::<Test>::put(true);
        let before = Balances::free_balance(1);
        assert_ok!(Pouw::register_miner(
            RuntimeOrigin::signed(1),
            VramTier::Tier1
        ));
        assert_eq!(Miners::<Test>::get(1).unwrap().bonded, 1 * UNIT);

        for i in 1_000..1_099 {
            fund(i, 10 * UNIT);
            assert_ok!(Pouw::register_miner(
                RuntimeOrigin::signed(i),
                VramTier::Tier1
            ));
        }
        assert_eq!(MinerCount::<Test>::get(), 100);

        fund(1_099, 200 * UNIT);
        assert_ok!(Pouw::register_miner(
            RuntimeOrigin::signed(1_099),
            VramTier::Tier1
        ));
        assert_eq!(Miners::<Test>::get(1_099).unwrap().bonded, 100 * UNIT);
        assert!(MinerCount::<Test>::get() >= 100);

        assert_ok!(Pouw::unregister_miner(RuntimeOrigin::signed(1)));
        assert!(Miners::<Test>::get(1).is_none());
        assert_eq!(Balances::reserved_balance(1), 0);
        assert_eq!(Balances::free_balance(1), before);
    });
}

#[test]
fn register_and_unregister_calls_pay_normal_fees() {
    new_test_ext().execute_with(|| {
        assert_eq!(
            Call::<Test>::register_miner {
                tier: VramTier::Tier1
            }
            .get_dispatch_info()
            .pays_fee,
            Pays::Yes
        );
        assert_eq!(
            Call::<Test>::unregister_miner {}.get_dispatch_info().pays_fee,
            Pays::Yes
        );
        assert_eq!(
            Call::<Test>::unregister_validator {}
                .get_dispatch_info()
                .pays_fee,
            Pays::Yes
        );
    });
}

#[test]
fn on_runtime_upgrade_refunds_excess_bonds_and_is_idempotent() {
    new_test_ext().execute_with(|| {
        BondRequired::<Test>::put(true);
        StorageVersion::new(1).put::<Pouw>();

        let miner_free_before = Balances::free_balance(1);
        assert_ok!(Balances::reserve(&1, 1_000 * UNIT));
        Miners::<Test>::insert(
            1,
            MinerInfo {
                tier: VramTier::Tier1,
                bonded: 1_000 * UNIT,
                active: true,
            },
        );
        MinerCount::<Test>::put(1);

        let validator_free_before = Balances::free_balance(2);
        assert_ok!(Balances::reserve(&2, 500 * UNIT));
        Validators::<Test>::insert(
            2,
            ValidatorInfo {
                bonded: 500 * UNIT,
                active: true,
            },
        );

        Pouw::on_runtime_upgrade();

        assert_eq!(Miners::<Test>::get(1).unwrap().bonded, 1 * UNIT);
        assert_eq!(Balances::reserved_balance(1), 1 * UNIT);
        assert_eq!(Balances::free_balance(1), miner_free_before - 1 * UNIT);
        assert!(Miners::<Test>::get(1).unwrap().active);

        assert_eq!(Validators::<Test>::get(2).unwrap().bonded, 10 * UNIT);
        assert_eq!(Balances::reserved_balance(2), 10 * UNIT);
        assert_eq!(
            Balances::free_balance(2),
            validator_free_before - 10 * UNIT
        );
        assert_eq!(
            Pouw::on_chain_storage_version(),
            STORAGE_VERSION
        );
        assert_eq!(MinerCount::<Test>::get(), 1);
        assert_eq!(crate::ActiveMiners::<Test>::get(), 1);

        let miner_free = Balances::free_balance(1);
        let validator_free = Balances::free_balance(2);
        Pouw::on_runtime_upgrade();
        assert_eq!(Balances::free_balance(1), miner_free);
        assert_eq!(Balances::free_balance(2), validator_free);
        assert_eq!(Miners::<Test>::get(1).unwrap().bonded, 1 * UNIT);
        assert_eq!(Validators::<Test>::get(2).unwrap().bonded, 10 * UNIT);
        assert_eq!(Balances::reserved_balance(1), 1 * UNIT);
        assert_eq!(Balances::reserved_balance(2), 10 * UNIT);
    });
}

#[test]
fn on_runtime_upgrade_handles_partial_and_zero_reserves() {
    new_test_ext().execute_with(|| {
        BondRequired::<Test>::put(true);
        StorageVersion::new(1).put::<Pouw>();

        fund(20, 200 * UNIT);
        assert_ok!(Balances::reserve(&20, 100 * UNIT));
        Miners::<Test>::insert(
            20,
            MinerInfo {
                tier: VramTier::Tier1,
                bonded: 1_000 * UNIT,
                active: true,
            },
        );
        Miners::<Test>::insert(
            21,
            MinerInfo {
                tier: VramTier::Tier1,
                bonded: 1_000 * UNIT,
                active: true,
            },
        );
        MinerCount::<Test>::put(2);

        fund(22, 50 * UNIT);
        assert_ok!(Balances::reserve(&22, 20 * UNIT));
        Validators::<Test>::insert(
            22,
            ValidatorInfo {
                bonded: 500 * UNIT,
                active: true,
            },
        );
        Validators::<Test>::insert(
            23,
            ValidatorInfo {
                bonded: 500 * UNIT,
                active: true,
            },
        );

        Pouw::on_runtime_upgrade();

        assert!(Miners::<Test>::get(20).unwrap().bonded <= 100 * UNIT);
        assert_eq!(Miners::<Test>::get(21).unwrap().bonded, 0);
        assert!(Validators::<Test>::get(22).unwrap().bonded <= 20 * UNIT);
        assert_eq!(Validators::<Test>::get(23).unwrap().bonded, 0);
        assert_eq!(Balances::reserved_balance(21), 0);
        assert_eq!(Balances::reserved_balance(23), 0);
    });
}

#[test]
fn reveal_proof_resets_inactivity_without_validator_verification() {
    new_test_ext().execute_with(|| {
        BondRequired::<Test>::put(true);
        commit_and_reveal(1);
        assert!(!Reveals::<Test>::get(0, 1).unwrap().verified);
        assert_eq!(MinerIdleRounds::<Test>::get(1), 0);

        for round in 1..=9 {
            advance_round(round * 50);
            assert!(Miners::<Test>::get(1).is_some());
        }
        // Round 0 reveal counted as activity, so 9 later idle rounds must not evict.
        assert!(Miners::<Test>::get(1).unwrap().active);
        assert!(MinerIdleRounds::<Test>::get(1) < 10);
    });
}

#[test]
fn idle_miner_is_evicted_after_ten_rounds_and_exact_bond_is_unreserved() {
    new_test_ext().execute_with(|| {
        BondRequired::<Test>::put(true);
        let before = Balances::free_balance(1);
        assert_ok!(Pouw::register_miner(
            RuntimeOrigin::signed(1),
            VramTier::Tier1
        ));
        assert_eq!(Miners::<Test>::get(1).unwrap().bonded, 1 * UNIT);
        assert_eq!(Balances::reserved_balance(1), 1 * UNIT);

        for round in 1..=9 {
            advance_round(round * 50);
            assert!(
                Miners::<Test>::get(1).is_some(),
                "miner evicted too early at round {round}"
            );
        }
        advance_round(500);
        assert!(Miners::<Test>::get(1).is_none());
        assert_eq!(MinerCount::<Test>::get(), 0);
        assert_eq!(Balances::reserved_balance(1), 0);
        assert_eq!(Balances::free_balance(1), before);
        System::assert_has_event(
            Event::MinerEvicted {
                miner: 1,
                unreserved: 1 * UNIT,
            }
            .into(),
        );
    });
}

#[test]
fn unregister_validator_unreserves_bond_without_touching_miner() {
    new_test_ext().execute_with(|| {
        BondRequired::<Test>::put(true);
        assert_ok!(Pouw::register_miner(
            RuntimeOrigin::signed(1),
            VramTier::Tier1
        ));
        assert_ok!(Pouw::register_validator(RuntimeOrigin::signed(1)));
        assert_eq!(Validators::<Test>::get(1).unwrap().bonded, 10 * UNIT);
        let miner_before = Miners::<Test>::get(1).unwrap();

        assert_ok!(Pouw::unregister_validator(RuntimeOrigin::signed(1)));
        assert!(Validators::<Test>::get(1).is_none());
        assert_eq!(Miners::<Test>::get(1).unwrap(), miner_before);
        assert_eq!(Balances::reserved_balance(1), 1 * UNIT);
        System::assert_has_event(Event::ValidatorUnregistered { validator: 1 }.into());

        assert_noop!(
            Pouw::unregister_validator(RuntimeOrigin::signed(1)),
            Error::<Test>::NotValidator
        );
    });
}

#[test]
fn on_initialize_runs_pending_bond_refund_migration() {
    new_test_ext().execute_with(|| {
        BondRequired::<Test>::put(true);
        StorageVersion::new(2).put::<Pouw>();
        let miner_free_before = Balances::free_balance(1);
        assert_ok!(Balances::reserve(&1, 1_000 * UNIT));
        Miners::<Test>::insert(
            1,
            MinerInfo {
                tier: VramTier::Tier1,
                bonded: 1_000 * UNIT,
                active: true,
            },
        );
        MinerCount::<Test>::put(0);
        crate::ActiveMiners::<Test>::put(0);

        Pouw::on_initialize(1);

        assert_eq!(Miners::<Test>::get(1).unwrap().bonded, 1 * UNIT);
        assert_eq!(Balances::reserved_balance(1), 1 * UNIT);
        assert_eq!(Balances::free_balance(1), miner_free_before - 1 * UNIT);
        assert_eq!(MinerCount::<Test>::get(), 1);
        assert_eq!(crate::ActiveMiners::<Test>::get(), 1);
        assert_eq!(Pouw::on_chain_storage_version(), STORAGE_VERSION);
    });
}

#[test]
fn inactive_miner_commit_proof_returns_not_miner() {
    new_test_ext().execute_with(|| {
        Miners::<Test>::insert(
            1,
            MinerInfo {
                tier: VramTier::Tier1,
                bonded: 0,
                active: false,
            },
        );
        assert_noop!(
            Pouw::commit_proof(RuntimeOrigin::signed(1), [1u8; 32].into()),
            Error::<Test>::NotMiner
        );
    });
}

#[test]
fn submit_task_enforces_one_btai_per_round_minimum_bounty() {
    new_test_ext().execute_with(|| {
        assert_noop!(
            Pouw::submit_task(
                RuntimeOrigin::signed(1),
                cid(b"bafy-model"),
                cid(b"bafy-data"),
                VramTier::Tier1,
                1 * UNIT - 1,
                1,
            ),
            Error::<Test>::InvalidBounty
        );
        assert_noop!(
            Pouw::submit_task(
                RuntimeOrigin::signed(1),
                cid(b"bafy-model"),
                cid(b"bafy-data"),
                VramTier::Tier1,
                2 * UNIT,
                3,
            ),
            Error::<Test>::InvalidBounty
        );
        assert_ok!(Pouw::submit_task(
            RuntimeOrigin::signed(1),
            cid(b"bafy-model"),
            cid(b"bafy-data"),
            VramTier::Tier1,
            1 * UNIT,
            1,
        ));
        assert_ok!(Pouw::close_task(RuntimeOrigin::signed(1), 1));
        assert_ok!(Pouw::submit_task(
            RuntimeOrigin::signed(1),
            cid(b"bafy-model"),
            cid(b"bafy-data"),
            VramTier::Tier1,
            3 * UNIT,
            3,
        ));
    });
}

#[test]
fn v21_rejects_short_and_one_element_gradient_vectors() {
    new_test_ext().execute_with(|| {
        assert_ok!(Pouw::register_miner(
            RuntimeOrigin::signed(1),
            VramTier::Tier1
        ));
        let merkle = [7u8; 32].into();
        let short = short_gradient();
        let one = BoundedVec::<i32, ConstU32<64>>::try_from(vec![1]).unwrap();
        let cid = model_cid();
        let commitment = crate::Pallet::<Test>::proof_commitment(
            &1, 0, &merkle, 1_000, 800, &short, 100, 42, &cid,
        );
        assert_ok!(Pouw::commit_proof(RuntimeOrigin::signed(1), commitment));
        System::set_block_number(2);
        assert_noop!(
            Pouw::reveal_proof(
                RuntimeOrigin::signed(1),
                merkle,
                1_000,
                800,
                short,
                100,
                42,
                cid.clone(),
            ),
            Error::<Test>::InvalidGradientLen
        );

        let commitment = crate::Pallet::<Test>::proof_commitment(
            &1, 0, &merkle, 1_000, 800, &one, 100, 43, &cid,
        );
        crate::Commits::<Test>::insert(
            0,
            1,
            crate::CommitRecord {
                commitment,
                block: 1,
            },
        );
        assert_noop!(
            Pouw::reveal_proof(
                RuntimeOrigin::signed(1),
                merkle,
                1_000,
                800,
                one.clone(),
                100,
                43,
                cid,
            ),
            Error::<Test>::InvalidGradientLen
        );
        assert_eq!(
            crate::Pallet::<Test>::cosine_similarity_ppm(&[1], &gradient()),
            0
        );
        assert_eq!(
            crate::Pallet::<Test>::cosine_similarity_ppm(&gradient(), &short_gradient()),
            0
        );
        assert_eq!(Canary::<Test>::get().unwrap().gradient.len(), 64);
    });
}

#[test]
fn v21_score_work_ignores_self_reported_loss_extremes() {
    new_test_ext().execute_with(|| {
        assert_ok!(Pouw::register_miner(
            RuntimeOrigin::signed(1),
            VramTier::Tier1
        ));
        let merkle = [7u8; 32].into();
        let grad = gradient();
        let cid = model_cid();
        let commitment = crate::Pallet::<Test>::proof_commitment(
            &1,
            0,
            &merkle,
            u64::MAX,
            0,
            &grad,
            100,
            42,
            &cid,
        );
        assert_ok!(Pouw::commit_proof(RuntimeOrigin::signed(1), commitment));
        System::set_block_number(2);
        assert_ok!(Pouw::reveal_proof(
            RuntimeOrigin::signed(1),
            merkle,
            u64::MAX,
            0,
            grad,
            100,
            42,
            cid,
        ));
        let reveal = Reveals::<Test>::get(0, 1).expect("reveal");
        assert_eq!(reveal.work, 100);
        verify_honest(2, 1);
        assert_eq!(crate::MinerWork::<Test>::get(0, 1), 100);
    });
}

#[test]
fn v21_single_validator_reject_does_not_slash() {
    new_test_ext().execute_with(|| {
        BondRequired::<Test>::put(true);
        commit_and_reveal(1);
        register_validator(2);
        assert_ok!(Pouw::verify_proof(
            RuntimeOrigin::signed(2),
            1,
            fake_gradient()
        ));
        let reveal = Reveals::<Test>::get(0, 1).expect("reveal");
        assert!(!reveal.verified);
        assert!(Miners::<Test>::get(1).unwrap().active);
        assert_eq!(Miners::<Test>::get(1).unwrap().bonded, 1 * UNIT);

        register_validator(3);
        assert_ok!(Pouw::verify_proof(
            RuntimeOrigin::signed(3),
            1,
            fake_gradient()
        ));
        let reveal = Reveals::<Test>::get(0, 1).expect("reveal");
        assert!(reveal.verified);
        assert!(!reveal.valid);
        assert!(!Miners::<Test>::get(1).unwrap().active);
    });
}

#[test]
fn v21_bogus_fraud_report_does_not_slash_without_quorum() {
    new_test_ext().execute_with(|| {
        BondRequired::<Test>::put(true);
        commit_and_reveal(1);
        verify_honest(2, 1);
        settle_round();

        let miner_before = Miners::<Test>::get(1).unwrap();
        assert_ok!(Pouw::report_fraud(
            RuntimeOrigin::signed(3),
            0,
            1,
            fake_gradient()
        ));
        assert!(Reveals::<Test>::get(0, 1).unwrap().valid);
        assert_eq!(Miners::<Test>::get(1).unwrap(), miner_before);
        assert!(!SlashedValidators::<Test>::get(2));

        let _ = Balances::deposit_creating(&4, 100 * UNIT);
        register_validator(4);
        assert_noop!(
            Pouw::verify_proof(RuntimeOrigin::signed(4), 1, gradient()),
            Error::<Test>::NoFraud
        );
        assert!(Miners::<Test>::get(1).unwrap().active);
    });
}

#[test]
fn v21_four_lane_canary_cannot_pass_against_full_vector() {
    new_test_ext().execute_with(|| {
        let canary = Canary::<Test>::get().expect("canary");
        assert_eq!(canary.gradient.len(), 64);
        register_validator(2);
        let four = BoundedVec::<i32, ConstU32<64>>::try_from(canary.gradient[..4].to_vec()).unwrap();
        assert_noop!(
            Pouw::verify_canary(RuntimeOrigin::signed(2), four),
            Error::<Test>::InvalidGradientLen
        );
        assert!(!SlashedValidators::<Test>::get(2));
        assert_ok!(Pouw::verify_canary(
            RuntimeOrigin::signed(2),
            honest_canary_gradient()
        ));
    });
}

#[test]
fn v21_submit_and_close_task_do_not_mutate_active_round() {
    new_test_ext().execute_with(|| {
        assert_eq!(crate::CurrentTaskId::<Test>::get(), 0);
        assert!(FallbackActive::<Test>::get());
        assert_ok!(Pouw::submit_task(
            RuntimeOrigin::signed(1),
            cid(b"bafy-model"),
            cid(b"bafy-data"),
            VramTier::Tier2,
            10 * UNIT,
            1,
        ));
        assert_eq!(crate::CurrentTaskId::<Test>::get(), 0);
        assert!(FallbackActive::<Test>::get());
        settle_round();
        assert_eq!(crate::CurrentTaskId::<Test>::get(), 1);
        assert!(!FallbackActive::<Test>::get());
        assert_ok!(Pouw::close_task(RuntimeOrigin::signed(1), 1));
        assert_eq!(crate::CurrentTaskId::<Test>::get(), 1);
        settle_round_at(100);
        assert_eq!(crate::CurrentTaskId::<Test>::get(), 0);
        assert!(FallbackActive::<Test>::get());
    });
}

#[test]
fn v21_call_index_order_keeps_unregister_validator_last() {
    new_test_ext().execute_with(|| {
        assert_eq!(
            Call::<Test>::register_miner {
                tier: VramTier::Tier1
            }
            .get_call_index(),
            0
        );
        assert_eq!(Call::<Test>::unregister_miner {}.get_call_index(), 2);
        assert_eq!(Call::<Test>::unregister_validator {}.get_call_index(), 13);
        assert_eq!(Call::<Test>::register_block_producer {}.get_call_index(), 14);
        assert_eq!(Call::<Test>::unregister_block_producer {}.get_call_index(), 15);
        assert_eq!(
            Call::<Test>::withdraw_block_producer_bond {}.get_call_index(),
            16
        );
    });
}

#[test]
fn v22_call_index_order_appends_block_producer_calls() {
    new_test_ext().execute_with(|| {
        assert_eq!(
            Call::<Test>::register_miner {
                tier: VramTier::Tier1
            }
            .get_call_index(),
            0
        );
        assert_eq!(Call::<Test>::open_miner_account { who: 1 }.get_call_index(), 10);
        assert_eq!(Call::<Test>::verify_canary { gradient: gradient() }.get_call_index(), 11);
        assert_eq!(Call::<Test>::register_validator {}.get_call_index(), 12);
        assert_eq!(Call::<Test>::unregister_validator {}.get_call_index(), 13);
        assert_eq!(Call::<Test>::register_block_producer {}.get_call_index(), 14);
        assert_eq!(Call::<Test>::unregister_block_producer {}.get_call_index(), 15);
        assert_eq!(
            Call::<Test>::withdraw_block_producer_bond {}.get_call_index(),
            16
        );
    });
}

#[test]
fn v22_quorum_sizing_keeps_fallback_until_four_producers() {
    new_test_ext().execute_with(|| {
        GenesisAuthorities::<Test>::put(
            frame_support::BoundedVec::try_from(vec![99]).unwrap(),
        );
        for count in 0..=3u64 {
            if count > 0 {
                register_producer(count);
            }
            assert_eq!(Pouw::eligible_block_producers().len() as u64, count);
            assert_eq!(Pouw::session_validators(), vec![99]);
        }
        register_producer(4);
        assert_eq!(Pouw::session_validators(), vec![1, 2, 3, 4]);
    });
}

#[test]
fn v22_quorum_activates_all_producers_up_to_twenty_and_samples_above() {
    new_test_ext().execute_with(|| {
        let twenty: Vec<u64> = (1..=20).collect();
        register_producers(&twenty);
        assert_eq!(Pouw::session_validators(), twenty);

        register_producer(21);
        register_producer(22);
        register_producer(23);
        register_producer(24);
        register_producer(25);
        let selected = Pouw::session_validators();
        assert_eq!(selected.len(), 20);
        let mut uniq = selected.clone();
        uniq.sort();
        uniq.dedup();
        assert_eq!(uniq.len(), 20);

        for who in 26..=100 {
            register_producer(who);
        }
        let selected_100 = Pouw::session_validators();
        assert_eq!(selected_100.len(), 20);
    });
}

#[test]
fn v22_shuffle_is_deterministic_and_accepts_zero_entropy() {
    new_test_ext().execute_with(|| {
        let candidates: Vec<u64> = (1..=25).collect();
        let first = Pouw::select_active_producers(candidates.clone(), 7, Default::default());
        let second = Pouw::select_active_producers(candidates.clone(), 7, Default::default());
        assert_eq!(first, second);
        assert_eq!(first.len(), 20);

        crate::RoundProofEntropy::<Test>::put(sp_core::H256::from([9u8; 32]));
        register_producers(&candidates);
        let planned = <Pouw as SessionManager<u64>>::new_session(3).expect("plan");
        assert_eq!(planned.len(), 20);
        assert_eq!(crate::RoundProofEntropy::<Test>::get(), [0u8; 32].into());
    });
}

#[test]
fn v22_verified_proof_mixes_entropy_but_unverified_reveal_does_not() {
    new_test_ext().execute_with(|| {
        register_validator(2);
        commit_and_reveal(1);
        assert_eq!(crate::RoundProofEntropy::<Test>::get(), [0u8; 32].into());
        assert_ok!(Pouw::verify_proof(
            RuntimeOrigin::signed(2),
            1,
            gradient()
        ));
        assert_ne!(crate::RoundProofEntropy::<Test>::get(), [0u8; 32].into());
    });
}

#[test]
fn v22_reward_split_pays_half_percent_author_and_half_percent_maintenance() {
    new_test_ext().execute_with(|| {
        commit_and_reveal(1);
        register_validator(2);
        assert_ok!(Pouw::verify_proof(
            RuntimeOrigin::signed(2),
            1,
            gradient()
        ));
        assert_ok!(Pouw::verify_canary(
            RuntimeOrigin::signed(2),
            honest_canary_gradient()
        ));
        Pouw::note_block_author(7);
        Pouw::note_block_author(8);
        let founder_before = Balances::free_balance(FOUNDER);
        let author7_before = Balances::free_balance(7);
        let author8_before = Balances::free_balance(8);
        settle_round();
        let founder_delta = Balances::free_balance(FOUNDER) - founder_before;
        let author_delta =
            (Balances::free_balance(7) - author7_before) + (Balances::free_balance(8) - author8_before);
        // 1% of 100 BTAI = 1 BTAI, split into 0.5 / 0.5.
        assert_eq!(founder_delta, UNIT / 2);
        assert_eq!(author_delta, UNIT / 2);
        assert_eq!(Balances::free_balance(1) - 10_000 * UNIT, 84 * UNIT);
        assert_eq!(Balances::free_balance(2) - 10_000 * UNIT, 15 * UNIT);
    });
}

#[test]
fn v22_full_session_autochill_slashes_idle_start_producers_only() {
    new_test_ext().execute_with(|| {
        register_producers(&[1, 2, 3, 4]);
        <Pouw as SessionManager<u64>>::start_session(1);
        Pouw::note_block_author(1);
        Pouw::note_block_author(2);
        Pouw::note_block_author(3);
        // Producer 4 authored nothing for the full multi-authority session.
        let reserved_before = Balances::reserved_balance(4);
        <Pouw as SessionManager<u64>>::end_session(1);
        assert!(crate::ChilledProducers::<Test>::get(4));
        assert_eq!(
            reserved_before - Balances::reserved_balance(4),
            5 * UNIT
        );
        assert!(!crate::ChilledProducers::<Test>::get(1));
    });
}

#[test]
fn v22_late_joiners_and_standby_producers_are_never_slashed() {
    new_test_ext().execute_with(|| {
        GenesisAuthorities::<Test>::put(
            frame_support::BoundedVec::try_from(vec![99]).unwrap(),
        );
        register_producers(&[1, 2, 3]);
        <Pouw as SessionManager<u64>>::start_session(1);
        <Pouw as SessionManager<u64>>::end_session(1);
        assert!(!crate::ChilledProducers::<Test>::get(1));
        assert_eq!(Balances::reserved_balance(1), 500 * UNIT);

        register_producer(4);
        <Pouw as SessionManager<u64>>::start_session(2);
        register_producer(5);
        Pouw::note_block_author(1);
        Pouw::note_block_author(2);
        Pouw::note_block_author(3);
        Pouw::note_block_author(4);
        <Pouw as SessionManager<u64>>::end_session(2);
        assert!(!crate::ChilledProducers::<Test>::get(5));
        assert_eq!(Balances::reserved_balance(5), 500 * UNIT);
    });
}

#[test]
fn v22_unbonding_requires_two_sessions_and_exit_from_active_set() {
    new_test_ext().execute_with(|| {
        register_producers(&[1, 2, 3, 4]);
        crate::ActiveSessionProducers::<Test>::put(
            frame_support::BoundedVec::try_from(vec![1, 2, 3, 4]).unwrap(),
        );
        assert_ok!(Pouw::unregister_block_producer(RuntimeOrigin::signed(1)));
        assert_noop!(
            Pouw::withdraw_block_producer_bond(RuntimeOrigin::signed(1)),
            Error::<Test>::UnbondingNotReady
        );
        System::set_block_number(50);
        assert_noop!(
            Pouw::withdraw_block_producer_bond(RuntimeOrigin::signed(1)),
            Error::<Test>::UnbondingNotReady
        );
        System::set_block_number(101);
        assert_noop!(
            Pouw::withdraw_block_producer_bond(RuntimeOrigin::signed(1)),
            Error::<Test>::ProducerStillActive
        );
        crate::ActiveSessionProducers::<Test>::put(
            frame_support::BoundedVec::try_from(vec![2, 3, 4]).unwrap(),
        );
        assert_ok!(Pouw::withdraw_block_producer_bond(RuntimeOrigin::signed(1)));
        assert_eq!(Balances::reserved_balance(1), 0);
    });
}

#[test]
fn v22_migration_captures_fallback_and_is_idempotent() {
    new_test_ext().execute_with(|| {
        crate::FallbackAuthority::<Test>::kill();
        GenesisAuthorities::<Test>::put(
            frame_support::BoundedVec::try_from(vec![42]).unwrap(),
        );
        frame_support::traits::StorageVersion::new(4).put::<Pouw>();
        Pouw::on_runtime_upgrade();
        let captured = crate::FallbackAuthority::<Test>::get().expect("fallback");
        assert_eq!(captured.account, 42);
        assert_eq!(Pouw::session_validators(), vec![42]);
        Pouw::on_runtime_upgrade();
        assert_eq!(
            crate::FallbackAuthority::<Test>::get().unwrap().account,
            42
        );
        assert_eq!(Pouw::on_chain_storage_version(), STORAGE_VERSION);
    });
}

#[test]
fn v22_register_producer_requires_bond_and_is_isolated_from_miner_validator() {
    new_test_ext().execute_with(|| {
        register_validator(1);
        assert_ok!(Pouw::register_miner(
            RuntimeOrigin::signed(1),
            VramTier::Tier1
        ));
        fund_producer(1);
        assert_ok!(Pouw::register_block_producer(RuntimeOrigin::signed(1)));
        assert_eq!(Balances::reserved_balance(1), 500 * UNIT);
        assert!(Validators::<Test>::get(1).is_some());
        assert!(Miners::<Test>::get(1).is_some());
        assert_eq!(
            crate::BlockProducers::<Test>::get(1).unwrap().bonded,
            500 * UNIT
        );
    });
}

#[test]
fn v221_c1_equivocation_chills_slashes_and_excludes_producer() {
    new_test_ext().execute_with(|| {
        register_producers(&[1, 2, 3, 4, 5]);
        let reserved_before = Balances::reserved_balance(1);
        let slashed = Pouw::slash_equivocating_validator(&1);
        assert!(slashed >= 500 * UNIT);
        assert!(crate::ChilledProducers::<Test>::get(1));
        assert!(JailedValidators::<Test>::get(1));
        assert!(SlashedValidators::<Test>::get(1));
        assert_eq!(
            reserved_before - Balances::reserved_balance(1),
            500 * UNIT
        );
        assert!(!crate::BlockProducers::<Test>::get(1).unwrap().active);
        assert!(!Pouw::eligible_block_producers().contains(&1));
        assert_eq!(
            <Pouw as SessionManager<u64>>::new_session(1),
            Some(vec![2, 3, 4, 5])
        );
        assert_noop!(
            Pouw::register_block_producer(RuntimeOrigin::signed(1)),
            Error::<Test>::AlreadyBlockProducer
        );
    });
}

#[test]
fn v221_h1_quorum_hysteresis_holds_multi_at_three_after_four() {
    new_test_ext().execute_with(|| {
        GenesisAuthorities::<Test>::put(
            frame_support::BoundedVec::try_from(vec![99]).unwrap(),
        );
        register_producers(&[1, 2, 3]);
        assert_eq!(Pouw::session_validators(), vec![99]);
        register_producer(4);
        assert_eq!(Pouw::session_validators(), vec![1, 2, 3, 4]);
        let _ = <Pouw as SessionManager<u64>>::new_session(1);
        <Pouw as SessionManager<u64>>::start_session(1);
        assert!(crate::MultiAuthorityActive::<Test>::get());

        assert_ok!(Pouw::unregister_block_producer(RuntimeOrigin::signed(4)));
        assert_eq!(Pouw::eligible_block_producers(), vec![1, 2, 3]);
        assert_eq!(Pouw::session_validators(), vec![1, 2, 3]);

        assert_ok!(Pouw::unregister_block_producer(RuntimeOrigin::signed(3)));
        assert_eq!(Pouw::eligible_block_producers(), vec![1, 2]);
        assert_eq!(Pouw::session_validators(), vec![99]);
    });
}

#[test]
fn v221_h2_eligible_index_is_o1_and_session_weight_is_bounded() {
    new_test_ext().execute_with(|| {
        register_producers(&[1, 2, 3, 4, 5]);
        assert_eq!(crate::EligibleProducerCount::<Test>::get(), 5);
        let slot = crate::EligibleProducerIndex::<Test>::get(3).expect("indexed");
        assert_eq!(Pouw::eligible_producer_at(slot), Some(3));
        let planned = TWeight::session_planning(4096);
        let smaller = TWeight::session_planning(4);
        assert!(planned.ref_time() >= smaller.ref_time());
        assert_eq!(
            Pouw::session_planning_weight(),
            TWeight::session_planning(4096)
        );
        assert_ok!(Pouw::unregister_block_producer(RuntimeOrigin::signed(3)));
        assert!(crate::EligibleProducerIndex::<Test>::get(3).is_none());
        assert_eq!(crate::EligibleProducerCount::<Test>::get(), 4);
    });
}

type TWeight = <Test as crate::Config>::WeightInfo;

#[test]
fn v221_h3_shuffle_uses_historical_hash_not_parent_hash() {
    new_test_ext().execute_with(|| {
        let producers: Vec<u64> = (1..=25).collect();
        register_producers(&producers);
        System::set_block_number(100);
        frame_system::BlockHash::<Test>::insert(95, sp_core::H256::from([1u8; 32]));
        frame_system::BlockHash::<Test>::insert(99, sp_core::H256::from([7u8; 32]));
        System::set_parent_hash(sp_core::H256::from([7u8; 32]));
        let first = Pouw::session_validators();
        assert_eq!(first.len(), 20);

        System::set_parent_hash(sp_core::H256::from([8u8; 32]));
        frame_system::BlockHash::<Test>::insert(99, sp_core::H256::from([8u8; 32]));
        let after_parent_grind = Pouw::session_validators();
        assert_eq!(first, after_parent_grind);

        frame_system::BlockHash::<Test>::insert(95, sp_core::H256::from([2u8; 32]));
        let after_historical_change = Pouw::session_validators();
        assert_ne!(first, after_historical_change);
        assert_eq!(after_historical_change.len(), 20);
    });
}

#[test]
fn v221_m1_unbonding_requires_full_100_blocks() {
    new_test_ext().execute_with(|| {
        register_producers(&[1, 2, 3, 4]);
        crate::ActiveSessionProducers::<Test>::put(
            frame_support::BoundedVec::try_from(vec![1, 2, 3, 4]).unwrap(),
        );
        System::set_block_number(10);
        assert_ok!(Pouw::unregister_block_producer(RuntimeOrigin::signed(1)));
        let (_, unlock_at) = crate::ProducerUnbonding::<Test>::get(1).expect("unbonding");
        assert_eq!(unlock_at, 110);
        System::set_block_number(109);
        crate::ActiveSessionProducers::<Test>::put(
            frame_support::BoundedVec::try_from(vec![2, 3, 4]).unwrap(),
        );
        assert_noop!(
            Pouw::withdraw_block_producer_bond(RuntimeOrigin::signed(1)),
            Error::<Test>::UnbondingNotReady
        );
        System::set_block_number(110);
        assert_ok!(Pouw::withdraw_block_producer_bond(RuntimeOrigin::signed(1)));
    });
}

#[test]
fn v221_m2_fallback_resolves_account_through_aura_key_owner() {
    new_test_ext().execute_with(|| {
        crate::FallbackAuthority::<Test>::put(crate::FallbackAuthorityRecord {
            account: 7,
            aura: [9u8; 32],
            grandpa: [8u8; 32],
        });
        crate::mock::set_mock_missing_session_keys(vec![7]);
        crate::mock::set_mock_aura_owner([9u8; 32], 42);
        assert_eq!(Pouw::session_validators(), vec![42]);
    });
}

#[test]
fn v221_m3_placeholder_fallback_recaptures_live_keys() {
    new_test_ext().execute_with(|| {
        crate::FallbackAuthority::<Test>::put(crate::FallbackAuthorityRecord {
            account: 7,
            aura: [1u8; 32],
            grandpa: [0u8; 32],
        });
        crate::mock::set_mock_live_authorities(Some((42, [3u8; 32], [4u8; 32])));
        frame_support::traits::StorageVersion::new(5).put::<Pouw>();
        Pouw::on_runtime_upgrade();
        let captured = crate::FallbackAuthority::<Test>::get().expect("fallback");
        assert_eq!(captured.account, 42);
        assert_eq!(captured.aura, [3u8; 32]);
        assert_eq!(captured.grandpa, [4u8; 32]);
        assert_eq!(Pouw::on_chain_storage_version(), STORAGE_VERSION);
    });
}

#[test]
fn v221_m1_migration_rewrites_legacy_session_unbonding() {
    new_test_ext().execute_with(|| {
        use codec::Encode;
        register_producers(&[1, 2, 3, 4]);
        assert_ok!(Pouw::unregister_block_producer(RuntimeOrigin::signed(1)));
        let hashed = crate::ProducerUnbonding::<Test>::hashed_key_for(1u64);
        let legacy = (500 * UNIT, 2u32).encode();
        frame_support::storage::unhashed::put_raw(&hashed, &legacy);
        frame_support::traits::StorageVersion::new(5).put::<Pouw>();
        System::set_block_number(20);
        Pouw::on_runtime_upgrade();
        let (_, unlock_at) = crate::ProducerUnbonding::<Test>::get(1).expect("rewritten");
        assert_eq!(unlock_at, 120);
    });
}

fn commit_and_reveal_round(miner: u64, round: u64, commit_block: u64, reveal_block: u64) {
    if Miners::<Test>::get(miner).is_none() {
        assert_ok!(Pouw::register_miner(
            RuntimeOrigin::signed(miner),
            VramTier::Tier1
        ));
    }
    let merkle = [7u8; 32].into();
    let grad = gradient();
    let cid = model_cid();
    let commitment = crate::Pallet::<Test>::proof_commitment(
        &miner, round, &merkle, 1_000, 800, &grad, 100, 42, &cid,
    );
    System::set_block_number(commit_block);
    assert_ok!(Pouw::commit_proof(RuntimeOrigin::signed(miner), commitment));
    System::set_block_number(reveal_block);
    assert_ok!(Pouw::reveal_proof(
        RuntimeOrigin::signed(miner),
        merkle,
        1_000,
        800,
        grad,
        100,
        42,
        cid,
    ));
}

#[test]
fn v222_offline_validator_is_not_jailed_and_earns_again_after_resume() {
    new_test_ext().execute_with(|| {
        register_validator(2);
        register_validator(3);
        let reserved_before = Balances::reserved_balance(3);
        let free_before = Balances::free_balance(3);

        commit_and_reveal_round(1, 0, 1, 2);
        verify_honest(2, 1);
        assert_ok!(Pouw::verify_canary(
            RuntimeOrigin::signed(2),
            honest_canary_gradient()
        ));
        settle_round_at(50);

        assert!(!JailedValidators::<Test>::get(3));
        assert!(!SlashedValidators::<Test>::get(3));
        assert!(Validators::<Test>::get(3).unwrap().active);
        assert_eq!(Balances::reserved_balance(3), reserved_before);
        assert_eq!(Balances::free_balance(3), free_before);
        assert_eq!(ImmatureBalance::<Test>::get(3), 0);
        assert!(ImmatureBalance::<Test>::get(2) > 0);

        commit_and_reveal_round(1, 1, 51, 52);
        verify_honest(2, 1);
        assert_ok!(Pouw::verify_canary(
            RuntimeOrigin::signed(2),
            honest_canary_gradient()
        ));
        settle_round_at(100);

        assert!(!JailedValidators::<Test>::get(3));
        assert_eq!(ImmatureBalance::<Test>::get(3), 0);
        assert_eq!(Balances::reserved_balance(3), reserved_before);

        commit_and_reveal_round(1, 2, 101, 102);
        assert_eq!(CurrentRound::<Test>::get(), 2);
        assert_ok!(Pouw::verify_canary(
            RuntimeOrigin::signed(3),
            honest_canary_gradient()
        ));
        assert_ok!(Pouw::verify_proof(
            RuntimeOrigin::signed(3),
            1,
            gradient()
        ));
        settle_round_at(150);

        assert!(!JailedValidators::<Test>::get(3));
        assert!(Validators::<Test>::get(3).unwrap().active);
        assert!(ImmatureBalance::<Test>::get(3) > 0);
        assert_eq!(Balances::reserved_balance(3), reserved_before);
    });
}

#[test]
fn v222_migration_clears_v221_jails_and_restores_validation() {
    new_test_ext().execute_with(|| {
        register_validator(1);
        register_validator(2);
        JailedValidators::<Test>::insert(1, true);
        Validators::<Test>::mutate(1, |maybe| {
            maybe.as_mut().expect("validator").active = false;
        });
        Pouw::slash_equivocating_validator(&2);
        assert!(JailedValidators::<Test>::get(2));
        frame_support::traits::StorageVersion::new(6).put::<Pouw>();

        let weight = Pouw::on_initialize(1);
        let max_block = frame_support::weights::Weight::from_parts(
            2 * frame_support::weights::constants::WEIGHT_REF_TIME_PER_SECOND,
            512 * 1024,
        );
        assert!(
            weight.all_lte(max_block),
            "v2.2.2 jail migration exceeded block weight: {weight:?}"
        );

        assert!(!JailedValidators::<Test>::get(1));
        assert!(!JailedValidators::<Test>::get(2));
        assert!(Validators::<Test>::get(1).unwrap().active);
        assert!(!Validators::<Test>::get(2).unwrap().active);
        assert!(SlashedValidators::<Test>::get(2));
        assert_eq!(Pouw::on_chain_storage_version(), STORAGE_VERSION);
        assert_ok!(Pouw::verify_canary(
            RuntimeOrigin::signed(1),
            honest_canary_gradient()
        ));
        assert_noop!(
            Pouw::verify_canary(RuntimeOrigin::signed(2), honest_canary_gradient()),
            Error::<Test>::ValidatorSlashed
        );

        let reserved = Balances::reserved_balance(1);
        Pouw::on_initialize(2);
        assert!(!JailedValidators::<Test>::get(1));
        assert_eq!(Balances::reserved_balance(1), reserved);
        assert_eq!(Pouw::on_chain_storage_version(), STORAGE_VERSION);
    });
}

#[test]
fn v222_malicious_canary_and_equivocation_slashing_still_jails() {
    new_test_ext().execute_with(|| {
        register_validator(2);
        register_validator(3);
        let canary = Canary::<Test>::get().expect("canary");
        let reserved_before = Balances::reserved_balance(2);
        assert_ok!(Pouw::verify_canary(
            RuntimeOrigin::signed(2),
            canary.gradient
        ));
        assert!(SlashedValidators::<Test>::get(2));
        assert!(JailedValidators::<Test>::get(2));
        assert!(!Validators::<Test>::get(2).unwrap().active);
        assert!(Balances::reserved_balance(2) < reserved_before || reserved_before == 0);

        let slashed = Pouw::slash_equivocating_validator(&3);
        assert!(slashed > 0 || Balances::free_balance(3) < 10_000 * UNIT);
        assert!(SlashedValidators::<Test>::get(3));
        assert!(JailedValidators::<Test>::get(3));
        assert_noop!(
            Pouw::verify_canary(RuntimeOrigin::signed(3), honest_canary_gradient()),
            Error::<Test>::ValidatorSlashed
        );
    });
}

#[path = "adversarial.rs"]
mod adversarial;
