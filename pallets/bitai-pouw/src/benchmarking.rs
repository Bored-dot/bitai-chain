//! Benchmarking setup for pallet-bitai-pouw

use super::*;

#[allow(unused)]
use crate::Pallet as Pouw;
use frame_benchmarking::v2::*;
use frame_system::RawOrigin;

#[benchmarks]
mod benchmarks {
	use super::*;

	#[benchmark]
	fn register_miner() {
		let caller: T::AccountId = whitelisted_caller();
		#[extrinsic_call]
		register_miner(RawOrigin::Signed(caller), VramTier::Tier1);
	}

	#[benchmark]
	fn post_miner_bond() {
		let caller: T::AccountId = whitelisted_caller();
		let _ = Pallet::<T>::register_miner(RawOrigin::Signed(caller.clone()).into(), VramTier::Tier1);
		#[extrinsic_call]
		post_miner_bond(RawOrigin::Signed(caller));
	}

	#[benchmark]
	fn unregister_miner() {
		let caller: T::AccountId = whitelisted_caller();
		let _ = Pallet::<T>::register_miner(RawOrigin::Signed(caller.clone()).into(), VramTier::Tier1);
		#[extrinsic_call]
		unregister_miner(RawOrigin::Signed(caller));
	}

	#[benchmark]
	fn submit_task() {
		let caller: T::AccountId = whitelisted_caller();
		let model: Cid<T> = b"bafy-model".to_vec().try_into().unwrap();
		let data: Cid<T> = b"bafy-data".to_vec().try_into().unwrap();
		#[extrinsic_call]
		submit_task(RawOrigin::Signed(caller), model, data, VramTier::Tier1);
	}

	#[benchmark]
	fn close_task() {
		let caller: T::AccountId = whitelisted_caller();
		let model: Cid<T> = b"bafy-model".to_vec().try_into().unwrap();
		let data: Cid<T> = b"bafy-data".to_vec().try_into().unwrap();
		let _ = Pallet::<T>::submit_task(
			RawOrigin::Signed(caller.clone()).into(),
			model,
			data,
			VramTier::Tier1,
		);
		#[extrinsic_call]
		close_task(RawOrigin::Signed(caller), 1);
	}

	#[benchmark]
	fn activate_fallback_task() {
		let caller: T::AccountId = whitelisted_caller();
		#[extrinsic_call]
		activate_fallback_task(RawOrigin::Signed(caller));
	}

	#[benchmark]
	fn commit_proof() {
		let caller: T::AccountId = whitelisted_caller();
		let _ = Pallet::<T>::register_miner(RawOrigin::Signed(caller.clone()).into(), VramTier::Tier1);
		let commitment = T::Hash::default();
		#[extrinsic_call]
		commit_proof(RawOrigin::Signed(caller), commitment);
	}

	#[benchmark]
	fn reveal_proof() {
		let caller: T::AccountId = whitelisted_caller();
		#[extrinsic_call]
		reveal_proof(
			RawOrigin::Signed(caller),
			T::Hash::default(),
			1_000,
			900,
			Default::default(),
			1,
			0,
			Default::default(),
		);
	}

	#[benchmark]
	fn verify_proof() {
		let caller: T::AccountId = whitelisted_caller();
		let miner: T::AccountId = whitelisted_caller();
		#[extrinsic_call]
		verify_proof(RawOrigin::Signed(caller), miner, 996_000);
	}

	#[benchmark]
	fn report_fraud() {
		let caller: T::AccountId = whitelisted_caller();
		let miner: T::AccountId = whitelisted_caller();
		#[extrinsic_call]
		report_fraud(RawOrigin::Signed(caller), 0, miner, 0);
	}

	#[benchmark]
	fn open_miner_account() {
		let who: T::AccountId = whitelisted_caller();
		#[extrinsic_call]
		open_miner_account(RawOrigin::None, who);
	}

	#[benchmark]
	fn verify_canary() {
		let caller: T::AccountId = whitelisted_caller();
		#[extrinsic_call]
		verify_canary(RawOrigin::Signed(caller), 0);
	}

	impl_benchmark_test_suite!(Pouw, crate::mock::new_test_ext(), crate::mock::Test);
}
