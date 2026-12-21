use crate::{
    mock::*, BondRequired, Canary, Difficulty, Error, Event, FallbackActive, GenesisMessage,
    ImmatureBalance, Miners, Reveals, SlashedValidators, Tasks, Validators, VramTier,
    DEFAULT_GENESIS_MESSAGE,
};
use frame_support::{
    assert_noop, assert_ok,
    traits::{ConstU32, Hooks},
    BoundedVec,
};

fn cid(bytes: &[u8]) -> BoundedVec<u8, ConstU32<128>> {
    BoundedVec::try_from(bytes.to_vec()).unwrap()
}

fn gradient() -> BoundedVec<i32, ConstU32<64>> {
    BoundedVec::try_from(vec![1, 2, 3, 4]).unwrap()
}

fn fake_gradient() -> BoundedVec<i32, ConstU32<64>> {
    BoundedVec::try_from(vec![99, -40, 7, 1234]).unwrap()
}

fn honest_canary_gradient() -> BoundedVec<i32, ConstU32<64>> {
    let canary = Canary::<Test>::get().expect("canary");
    let mut values: Vec<i32> = canary.gradient.iter().map(|v| v.saturating_neg()).collect();
    if values.iter().all(|v| *v == 0) {
        values = vec![1, 0, 0, 0];
    }
    BoundedVec::try_from(values).unwrap()
}

fn model_cid() -> BoundedVec<u8, ConstU32<128>> {
    cid(b"bafy-best-model")
}

fn register_validator(who: u64) {
    if Validators::<Test>::get(who).is_none() {
        assert_ok!(Pouw::register_validator(RuntimeOrigin::signed(who)));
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
    System::set_block_number(50);
    Pouw::on_initialize(50);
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
            "NYT 21/Dec/2026: Cancer Research Has Been Disrupted Under Trump — bitAI Fair Launch Genesis"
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
        assert!(!FallbackActive::<Test>::get());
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
        assert_eq!(Balances::free_balance(2), before - 500 * UNIT);
        System::assert_has_event(
            Event::CanaryAccepted {
                round: 0,
                validator: 2,
                slashed: 500 * UNIT,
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
        assert_eq!(Miners::<Test>::get(1).unwrap().bonded, 1_000 * UNIT);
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

        let reporter_before = Balances::free_balance(3);
        let issuance_before = Balances::total_issuance();
        let immature = ImmatureBalance::<Test>::get(1);
        assert_ok!(Pouw::report_fraud(
            RuntimeOrigin::signed(3),
            0,
            1,
            gradient()
        ));

        let seized = 1_000 * UNIT + immature;
        assert_eq!(Balances::free_balance(3), reporter_before + seized / 2);
        assert_eq!(
            Balances::total_issuance(),
            issuance_before - seized / 2 - 500 * UNIT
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
        let miner_before = Balances::free_balance(3);
        commit_and_reveal(3);
        verify_honest(2, 3);
        settle_round();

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

#[path = "adversarial.rs"]
mod adversarial;
