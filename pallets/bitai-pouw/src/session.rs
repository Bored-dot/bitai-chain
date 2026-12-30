//! Anti-grinding session rotation, quorum hysteresis, and equivocation handling.

use super::*;
use alloc::vec::Vec;
use codec::{Decode, Encode};
use frame_support::{
    pallet_prelude::*,
    traits::{Currency, Imbalance},
};
use frame_system::pallet_prelude::*;
use sp_runtime::traits::{Hash, Saturating, Zero};

impl<T: Config> Pallet<T> {
    pub(crate) fn slash_validator(who: &T::AccountId) -> BalanceOf<T> {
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

    pub(crate) fn should_use_multi_authority(eligible_len: u32) -> bool {
        if MultiAuthorityActive::<T>::get() || SessionStartedMultiAuthority::<T>::get() {
            eligible_len >= T::MultiAuthorityExitQuorum::get()
        } else {
            eligible_len >= T::MinMultiAuthorityQuorum::get()
        }
    }

    pub(crate) fn plan_session_producers(session: u32, entropy: T::Hash) -> Vec<T::AccountId> {
        let eligible = Self::eligible_block_producers();
        let planned = if !Self::should_use_multi_authority(eligible.len() as u32) {
            Self::fallback_authority_account()
                .map(|account| alloc::vec![account])
                .unwrap_or_default()
        } else {
            Self::select_active_producers(eligible, session, entropy)
        };
        Self::ensure_non_empty_authority_set(planned)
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
                let bounded = BoundedVec::<T::AccountId, T::MaxActiveBlockProducers>::truncate_from(
                    alloc::vec![account.clone(),],
                );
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

    pub(crate) fn migrate_v221_indexes_and_unbonding() -> Weight {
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
            let rewritten = if unlock < unlock_at {
                unlock_at
            } else {
                unlock
            };
            if raw != (bond, rewritten).encode() {
                ProducerUnbonding::<T>::insert(&who, (bond, rewritten));
            }
        }
        T::DbWeight::get().reads_writes(
            writes.saturating_add(T::MaxRegisteredBlockProducers::get() as u64),
            writes.saturating_add(T::MaxRegisteredBlockProducers::get() as u64),
        )
    }

    pub(crate) fn planned_session_validators(session: u32) -> Option<Vec<T::AccountId>> {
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

    pub(crate) fn decode_producer_unbonding(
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

    pub(crate) fn producer_holds_required_bond(info: &BlockProducerInfo<BalanceOf<T>>) -> bool {
        info.active && info.bonded >= T::BlockProducerBond::get()
    }

    pub(crate) fn is_producer_eligible(
        who: &T::AccountId,
        info: &BlockProducerInfo<BalanceOf<T>>,
    ) -> bool {
        Self::producer_holds_required_bond(info)
            && !ChilledProducers::<T>::get(who)
            && !JailedValidators::<T>::get(who)
            && !SlashedValidators::<T>::get(who)
            && !ProducerUnbonding::<T>::contains_key(who)
            && T::SessionKeyOwner::has_session_keys(who)
    }

    pub(crate) fn insert_eligible_producer(who: &T::AccountId) {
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

    pub(crate) fn remove_eligible_producer(who: &T::AccountId) {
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

    pub(crate) fn resolve_fallback_account(
        record: &FallbackAuthorityRecord<T::AccountId>,
    ) -> T::AccountId {
        if T::SessionKeyOwner::has_session_keys(&record.account) {
            return record.account.clone();
        }
        T::ConsensusBridge::account_for_aura_key(record.aura)
            .unwrap_or_else(|| record.account.clone())
    }

    pub(crate) fn fallback_authority_account() -> Option<T::AccountId> {
        if let Some(record) = FallbackAuthority::<T>::get() {
            return Some(Self::resolve_fallback_account(&record));
        }
        GenesisAuthorities::<T>::get()
            .into_iter()
            .next()
            .or_else(|| ActiveSessionProducers::<T>::get().into_iter().next())
            .or_else(|| ActiveSessionValidators::<T>::get().into_iter().next())
    }

    pub(crate) fn ensure_non_empty_authority_set(planned: Vec<T::AccountId>) -> Vec<T::AccountId> {
        if !planned.is_empty() {
            return planned;
        }
        Self::fallback_authority_account()
            .map(|account| alloc::vec![account])
            .unwrap_or_default()
    }

    pub(crate) fn historical_seed_hash() -> T::Hash {
        let now = frame_system::Pallet::<T>::block_number();
        let lookback = BlockNumberFor::<T>::from(SESSION_SEED_LOOKBACK);
        let historical = now.saturating_sub(lookback);
        frame_system::Pallet::<T>::block_hash(historical)
    }

    pub(crate) fn shuffle_seed(session: u32, entropy: T::Hash) -> T::Hash {
        // Mix a historical hash from earlier in the session so the last-block
        // author cannot grind `parent_hash`. Session keys stay Aura + GRANDPA.
        let historical = Self::historical_seed_hash();
        T::Hashing::hash_of(&(historical, session, entropy))
    }

    pub(crate) fn next_u64(seed: &T::Hash, nonce: &mut u64) -> u64 {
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

    pub(crate) fn slash_producer_liveness(who: &T::AccountId) {
        Self::chill_and_slash_producer(who, T::ProducerLivenessSlash::get());
    }

    pub(crate) fn slash_equivocating_producer(who: &T::AccountId) -> BalanceOf<T> {
        let bond = BlockProducers::<T>::get(who)
            .map(|producer| producer.bonded)
            .unwrap_or_else(BalanceOf::<T>::zero);
        if bond.is_zero() && !BlockProducers::<T>::contains_key(who) {
            return BalanceOf::<T>::zero();
        }
        Self::chill_and_slash_producer(who, bond)
    }

    pub(crate) fn chill_and_slash_producer(
        who: &T::AccountId,
        slash_amount: BalanceOf<T>,
    ) -> BalanceOf<T> {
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

    pub(crate) fn enforce_producer_liveness() {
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
        let multi = Self::should_use_multi_authority(Self::eligible_block_producers().len() as u32)
            && (producers.len() as u32) >= T::MultiAuthorityExitQuorum::get();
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

    fn new_session_genesis(new_index: sp_staking::SessionIndex) -> Option<Vec<(T::AccountId, ())>> {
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
