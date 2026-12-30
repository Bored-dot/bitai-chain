//! Round lifecycle, settlement, validator auto-resume, and storage cleanup.

use super::*;
use alloc::vec::Vec;
use frame_support::{
    pallet_prelude::*,
    traits::{
        Currency, ExistenceRequirement, GetStorageVersion, LockableCurrency, StorageVersion,
        WithdrawReasons,
    },
};
use frame_system::pallet_prelude::*;
use sp_runtime::{
    traits::{Hash, Saturating, UniqueSaturatedFrom, UniqueSaturatedInto, Zero},
    DispatchError,
};

impl<T: Config> Pallet<T> {
    pub(crate) fn ensure_miner_ready(
        who: &T::AccountId,
    ) -> Result<MinerInfo<BalanceOf<T>>, DispatchError> {
        let miner = Miners::<T>::get(who).ok_or(Error::<T>::NotMiner)?;
        ensure!(miner.active, Error::<T>::NotMiner);
        if BondRequired::<T>::get() {
            ensure!(!miner.bonded.is_zero(), Error::<T>::BondRequired);
        }
        Ok(miner)
    }

    pub(crate) fn ensure_validator_ready(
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

    pub(crate) fn do_register_validator(origin: OriginFor<T>) -> DispatchResult {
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

    pub(crate) fn do_commit_proof(origin: OriginFor<T>, commitment: T::Hash) -> DispatchResult {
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

    pub(crate) fn do_reveal_proof(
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

    pub(crate) fn miner_has_open_obligations(who: &T::AccountId) -> bool {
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

    pub(crate) fn genesis_round_seed() -> T::Hash {
        let parent = frame_system::Pallet::<T>::parent_hash();
        let state = frame_system::Pallet::<T>::block_hash(BlockNumberFor::<T>::zero());
        T::Hashing::hash_of(&(b"bitai-genesis-round-seed".as_slice(), parent, state))
    }

    /// Default NYT genesis timestamp proof used when genesis omits a custom message.
    pub fn default_genesis_message() -> BoundedVec<u8, ConstU32<MAX_GENESIS_MESSAGE_LEN>> {
        BoundedVec::truncate_from(DEFAULT_GENESIS_MESSAGE.to_vec())
    }

    pub(crate) fn consume_free_proof_slot(who: &T::AccountId) -> DispatchResult {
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

    pub(crate) fn reset_rate_limit_if_needed(n: BlockNumberFor<T>) {
        if RateLimitBlock::<T>::get() != n {
            RateLimitBlock::<T>::put(n);
            FreeProofsInBlock::<T>::put(0);
        }
    }

    pub(crate) fn fraud_window_open(round: u64) -> bool {
        let now = frame_system::Pallet::<T>::block_number();
        if let Some(settled) = RoundSettledAt::<T>::get(round) {
            now >= settled && now <= settled.saturating_add(T::CoinbaseMaturity::get())
        } else {
            false
        }
    }

    pub(crate) fn cid_from_bytes(bytes: &[u8]) -> Cid<T> {
        Cid::<T>::truncate_from(bytes.to_vec())
    }

    pub(crate) fn cid_is_safe(cid: &Cid<T>) -> bool {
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

    pub(crate) fn install_fallback_task() {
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

    pub(crate) fn assign_round_task() {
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

    pub(crate) fn install_canary() {
        let seed = RoundSeed::<T>::get();
        let hashed = T::Hashing::hash_of(&(b"bitai-canary", seed, CurrentRound::<T>::get()));
        let bytes = hashed.as_ref();
        let loss_before = 1_000u64.saturating_add(bytes.first().copied().unwrap_or(1) as u64);
        // Invalid honeypot: reported loss does not improve.
        let loss_after = loss_before.saturating_add(1 + bytes.get(1).copied().unwrap_or(1) as u64);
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

    pub(crate) fn maybe_activate_bond(n: BlockNumberFor<T>) {
        if !BondRequired::<T>::get() && n >= T::BootstrapBlocks::get() {
            BondRequired::<T>::put(true);
            Self::deposit_event(Event::BondRequirementActivated { block: n });
        }
    }

    pub(crate) fn start_next_round(n: BlockNumberFor<T>) {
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

    pub(crate) fn prune_round(round: u64) {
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

    pub(crate) fn prune_expired_rounds(n: BlockNumberFor<T>) {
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

    pub(crate) fn finalize_round() {
        let round = CurrentRound::<T>::get();
        if RoundSettledAt::<T>::contains_key(round) {
            return;
        }
        let now = frame_system::Pallet::<T>::block_number();
        RoundSettledAt::<T>::insert(round, now);
        Self::note_round_activity_and_evict_idle(round);

        let mut miners: Vec<(T::AccountId, u128)> = MinerWork::<T>::iter_prefix(round).collect();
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
        let validators: Vec<(T::AccountId, u32)> = ValidatorWork::<T>::iter_prefix(round).collect();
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

    pub(crate) fn best_model_of_round(
        round: u64,
        miners: &[(T::AccountId, u128)],
    ) -> (Option<T::AccountId>, u128, Option<Cid<T>>) {
        let Some((miner, work)) = miners.first() else {
            return (None, 0, None);
        };
        let cid = Reveals::<T>::get(round, miner).map(|r| r.model_cid);
        (Some(miner.clone()), *work, cid)
    }

    pub(crate) fn adjust_difficulty(round: u64) {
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

    pub(crate) fn mint_immature(who: &T::AccountId, amount: BalanceOf<T>) {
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

        let unlock_at =
            frame_system::Pallet::<T>::block_number().saturating_add(T::CoinbaseMaturity::get());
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

    pub(crate) fn unlock_matured(n: BlockNumberFor<T>) {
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

    pub(crate) fn refund_remaining_bounty(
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

    pub(crate) fn ensure_account_exists(who: &T::AccountId) {
        let account = frame_system::Account::<T>::get(who);
        if account.providers.is_zero() && account.sufficients.is_zero() {
            let _ = frame_system::Pallet::<T>::inc_sufficients(who);
        }
    }

    pub(crate) fn pay_from_escrow(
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
        if T::Currency::transfer(owner, miner, unlocked, ExistenceRequirement::AllowDeath).is_err()
        {
            let _ = T::Currency::reserve(owner, unlocked);
            return BalanceOf::<T>::zero();
        }
        unlocked
    }

    pub(crate) fn distribute_bounty(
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
    pub(crate) fn note_round_activity_and_evict_idle(round: u64) {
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

    pub(crate) fn evict_idle_miner(who: &T::AccountId) {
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

    pub(crate) fn increment_active_miners() {
        MinerCount::<T>::mutate(|c| *c = c.saturating_add(1));
        ActiveMiners::<T>::put(MinerCount::<T>::get());
    }

    pub(crate) fn decrement_active_miners() {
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

    /// Idempotent v2.1 migration: refund excess miner/validator bonds and bump storage.
    pub fn migrate_v2_refund_excess_bonds() -> Weight {
        let on_chain = Pallet::<T>::on_chain_storage_version();
        if on_chain >= StorageVersion::new(4) {
            return T::DbWeight::get().reads(1);
        }

        Self::sync_active_miner_counts();
        let miner_target = Self::current_miner_bond();
        let miners: Vec<(T::AccountId, MinerInfo<BalanceOf<T>>)> = Miners::<T>::iter().collect();
        let mut writes = 1u64;
        for (who, mut miner) in miners {
            writes = writes.saturating_add(1);
            if miner.bonded > miner_target {
                let new_bonded = Self::refund_excess_bond(&who, miner.bonded, miner_target);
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
                let new_bonded = Self::refund_excess_bond(&who, validator.bonded, validator_target);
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
    pub(crate) fn refund_excess_bond(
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

    pub(crate) fn settle_paid_task(miners: &[(T::AccountId, u128)]) {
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

            if !miners.is_empty() && !task.remaining_bounty.is_zero() && task.remaining_epochs > 0 {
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

    pub(crate) fn pay_round_authors(round: u64, author_pool: BalanceOf<T>) {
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
        let share = author_pool / BalanceOf::<T>::unique_saturated_from(authors.len() as u128);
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
}
