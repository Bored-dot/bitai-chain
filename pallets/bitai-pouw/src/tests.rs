use crate::{
	mock::*, BondRequired, Canary, Difficulty, Error, Event, FallbackActive, ImmatureBalance,
	Miners, Reveals, SlashedValidators, VramTier,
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

fn model_cid() -> BoundedVec<u8, ConstU32<128>> {
	cid(b"bafy-best-model")
}

fn commit_and_reveal(miner: u64) {
	assert_ok!(Pouw::register_miner(RuntimeOrigin::signed(miner), VramTier::Tier1));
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

#[test]
fn genesis_installs_fallback_task() {
	new_test_ext().execute_with(|| {
		assert!(FallbackActive::<Test>::get());
		assert_eq!(Difficulty::<Test>::get(), 100);
		assert!(Canary::<Test>::get().is_some());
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
		));
		assert!(!FallbackActive::<Test>::get());
	});
}

#[test]
fn commit_reveal_and_verify_roundtrip() {
	new_test_ext().execute_with(|| {
		commit_and_reveal(1);
		assert_ok!(Pouw::verify_proof(RuntimeOrigin::signed(2), 1, 996_000));
	});
}

#[test]
fn reveal_in_same_block_is_rejected() {
	new_test_ext().execute_with(|| {
		assert_ok!(Pouw::register_miner(RuntimeOrigin::signed(1), VramTier::Tier1));
		let merkle = [7u8; 32].into();
		let grad = gradient();
		let cid = model_cid();
		let commitment =
			crate::Pallet::<Test>::proof_commitment(&1, 0, &merkle, 1_000, 800, &grad, 100, 42, &cid);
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
		let before = Balances::free_balance(2);
		assert_ok!(Pouw::verify_canary(RuntimeOrigin::signed(2), 996_000));
		assert!(SlashedValidators::<Test>::get(2));
		assert_eq!(Balances::free_balance(2), before - 500 * UNIT);
		System::assert_has_event(
			Event::CanaryAccepted { round: 0, validator: 2, slashed: 500 * UNIT }.into(),
		);
	});
}

#[test]
fn honest_validator_rejecting_canary_is_rewarded_work() {
	new_test_ext().execute_with(|| {
		assert_ok!(Pouw::verify_canary(RuntimeOrigin::signed(2), 100_000));
		assert!(!SlashedValidators::<Test>::get(2));
		System::assert_has_event(Event::CanaryRejected { round: 0, validator: 2 }.into());
	});
}

#[test]
fn report_fraud_pays_reporter_half_and_burns_half() {
	new_test_ext().execute_with(|| {
		BondRequired::<Test>::put(true);
		assert_ok!(Pouw::register_miner(RuntimeOrigin::signed(1), VramTier::Tier1));
		assert_eq!(Miners::<Test>::get(1).unwrap().bonded, 1_000 * UNIT);

		let merkle = [7u8; 32].into();
		let grad = gradient();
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
			grad,
			100,
			42,
			cid,
		));
		assert_ok!(Pouw::verify_proof(RuntimeOrigin::signed(2), 1, 996_000));

		let reporter_before = Balances::free_balance(3);
		let issuance_before = Balances::total_issuance();
		assert_ok!(Pouw::report_fraud(RuntimeOrigin::signed(3), 0, 1, 100_000));

		assert_eq!(Balances::free_balance(3), reporter_before + 500 * UNIT);
		// 50% of the 1_000 BTAI miner bond is burned; the approving validator also loses 500 BTAI.
		assert_eq!(Balances::total_issuance(), issuance_before - 1_000 * UNIT);
		assert!(Miners::<Test>::get(1).map(|m| !m.active).unwrap_or(true));
		assert!(SlashedValidators::<Test>::get(2));
		assert!(!Reveals::<Test>::get(0, 1).unwrap().valid);
	});
}

#[test]
fn report_fraud_rejected_after_maturity_window() {
	new_test_ext().execute_with(|| {
		commit_and_reveal(1);
		assert_ok!(Pouw::verify_proof(RuntimeOrigin::signed(2), 1, 996_000));

		System::set_block_number(50);
		Pouw::on_initialize(50);

		System::set_block_number(151);
		assert_noop!(
			Pouw::report_fraud(RuntimeOrigin::signed(3), 0, 1, 100_000),
			Error::<Test>::FraudWindowClosed
		);
	});
}

#[test]
fn third_free_proof_in_same_block_is_rate_limited() {
	new_test_ext().execute_with(|| {
		assert_ok!(Pouw::register_miner(RuntimeOrigin::signed(1), VramTier::Tier1));
		assert_ok!(Pouw::commit_proof(RuntimeOrigin::signed(1), [1u8; 32].into()));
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
		assert_ok!(Pouw::register_miner(RuntimeOrigin::signed(4), VramTier::Tier1));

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
		assert_ok!(Pouw::verify_proof(RuntimeOrigin::signed(2), 1, 996_000));

		System::set_block_number(50);
		Pouw::on_initialize(50);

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
