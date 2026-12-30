//! Deterministic fixed-point math, cosine-similarity verification, and reward shares.

use super::*;
use frame_support::{
    pallet_prelude::*,
    traits::{Currency, Imbalance},
};
use frame_system::pallet_prelude::*;
use sp_runtime::{
    traits::{Hash, SaturatedConversion, Saturating, UniqueSaturatedFrom, Zero},
    DispatchError,
};

impl<T: Config> Pallet<T> {
    /// Smooth emission: reward interpolates linearly toward the next halving.
    pub fn round_reward(round: u64) -> BalanceOf<T> {
        let initial = T::InitialRoundReward::get();
        let interval = T::HalvingIntervalRounds::get().max(1);
        let halvings = round / interval;
        if halvings >= 64 {
            return BalanceOf::<T>::zero();
        }

        let base = initial >> (halvings as u32);
        let remainder = round % interval;
        let half = base >> 1;
        let decay_span = base.saturating_sub(half);
        let decay = decay_span.saturating_mul(BalanceOf::<T>::unique_saturated_from(remainder))
            / BalanceOf::<T>::unique_saturated_from(interval);
        base.saturating_sub(decay)
    }

    pub fn proof_commitment(
        who: &T::AccountId,
        round: u64,
        merkle_root: &T::Hash,
        loss_before: u64,
        loss_after: u64,
        gradient: &Gradient<T>,
        iterations: u64,
        nonce: u64,
        model_cid: &Cid<T>,
    ) -> T::Hash {
        T::Hashing::hash_of(&(
            who,
            round,
            merkle_root,
            loss_before,
            loss_after,
            gradient,
            iterations,
            nonce,
            model_cid,
            RoundSeed::<T>::get(),
        ))
    }

    /// Objective work score from on-chain difficulty and the miner's registered GPU tier.
    /// Self-reported loss and iteration counts cannot inflate this value.
    pub(crate) fn score_work(tier: VramTier) -> u128 {
        let difficulty = Difficulty::<T>::get().max(1) as u128;
        difficulty.saturating_mul(tier.work_multiplier() as u128)
    }

    pub(crate) fn ensure_exact_gradient(gradient: &Gradient<T>) -> DispatchResult {
        ensure!(!gradient.is_empty(), Error::<T>::EmptyGradient);
        ensure!(
            gradient.len() as u32 == T::MaxGradientLen::get(),
            Error::<T>::InvalidGradientLen
        );
        Ok(())
    }

    /// 1 BTAI, derived from the configured top-tier `MinerBond` of 1,000 BTAI.
    pub fn one_btai() -> BalanceOf<T> {
        T::MinerBond::get() / BalanceOf::<T>::unique_saturated_from(1_000u128)
    }

    /// Staged miner bond for the current active miner count.
    ///
    /// - `0–99` miners: `1 * BTAI`
    /// - `100–2,047` miners: `100 * BTAI`
    /// - `2,048–4,095` miners: `1,000 * BTAI`
    pub fn current_miner_bond() -> BalanceOf<T> {
        let active = MinerCount::<T>::get();
        let unit = Self::one_btai();
        if active < MINER_BOND_TIER_MID_MINERS {
            unit
        } else if active < MINER_BOND_TIER_HIGH_MINERS {
            unit.saturating_mul(BalanceOf::<T>::unique_saturated_from(100u128))
        } else {
            T::MinerBond::get()
        }
    }

    pub(crate) fn reserve_bond(who: &T::AccountId) -> Result<BalanceOf<T>, DispatchError> {
        let bond = Self::current_miner_bond();
        T::Currency::reserve(who, bond).map_err(|_| Error::<T>::InsufficientBond)?;
        Ok(bond)
    }

    /// Unreserve a previously stored bond. Never panics: leftover reserve is ignored.
    pub(crate) fn unreserve_stored_bond(who: &T::AccountId, amount: BalanceOf<T>) -> BalanceOf<T> {
        if amount.is_zero() {
            return BalanceOf::<T>::zero();
        }
        let leftover = T::Currency::unreserve(who, amount);
        amount.saturating_sub(leftover)
    }

    pub(crate) fn reserve_validator_bond(
        who: &T::AccountId,
    ) -> Result<BalanceOf<T>, DispatchError> {
        let bond = T::ValidatorBond::get();
        T::Currency::reserve(who, bond).map_err(|_| Error::<T>::InsufficientBond)?;
        Ok(bond)
    }

    pub(crate) fn do_verify_proof(
        origin: OriginFor<T>,
        miner: T::AccountId,
        gradient: Gradient<T>,
    ) -> DispatchResult {
        let validator = ensure_signed(origin)?;
        Self::ensure_validator_ready(&validator)?;
        ensure!(validator != miner, Error::<T>::SelfVerification);
        Self::ensure_exact_gradient(&gradient)?;

        let current = CurrentRound::<T>::get();
        let oldest = current.saturating_sub(8);
        for fraud_round in oldest..=current {
            if !Self::fraud_window_open(fraud_round) {
                continue;
            }
            if let Some(reveal) = Reveals::<T>::get(fraud_round, &miner) {
                if reveal.verified
                    && reveal.valid
                    && PendingFraud::<T>::contains_key(fraud_round, &miner)
                {
                    return Self::confirm_fraud_claim(fraud_round, miner, validator, gradient);
                }
            }
        }

        let round = current;
        Reveals::<T>::try_mutate(round, &miner, |maybe| -> DispatchResult {
            let reveal = maybe.as_mut().ok_or(Error::<T>::CannotVerify)?;
            ensure!(!reveal.verified, Error::<T>::CannotVerify);
            Self::ensure_exact_gradient(&reveal.gradient)?;

            let mut rejectors = ProofRejectors::<T>::get(round, &miner);
            ensure!(
                !rejectors.iter().any(|who| who == &validator),
                Error::<T>::AlreadyVoted
            );

            let similarity_ppm = Self::cosine_similarity_ppm(&reveal.gradient, &gradient);
            let loss_ok = reveal.loss_after < reveal.loss_before;
            let similar = similarity_ppm >= T::SimilarityThresholdPpm::get();

            if loss_ok && similar {
                reveal.verified = true;
                reveal.valid = true;
                MinerWork::<T>::insert(round, &miner, reveal.work);
                ValidatorWork::<T>::mutate(round, &validator, |c| *c = c.saturating_add(1));
                CumulativeUsefulWork::<T>::mutate(|w| *w = w.saturating_add(reveal.work));
                ProofApprover::<T>::insert(round, &miner, validator.clone());
                Self::mix_round_proof_entropy(&reveal.merkle_root);
                Self::deposit_event(Event::ProofVerified {
                    round,
                    miner: miner.clone(),
                    validator: validator.clone(),
                    similarity_ppm,
                });
                return Ok(());
            }

            rejectors
                .try_push(validator.clone())
                .map_err(|_| Error::<T>::Overflow)?;
            let reject_count = rejectors.len() as u32;
            ProofRejectors::<T>::insert(round, &miner, rejectors);
            Self::deposit_event(Event::ProofRejectRecorded {
                round,
                miner: miner.clone(),
                validator: validator.clone(),
                reject_count,
            });

            if reject_count >= PROOF_REJECT_QUORUM {
                reveal.verified = true;
                reveal.valid = false;
                Self::slash_miner(&miner, None);
                Self::deposit_event(Event::ProofRejected {
                    round,
                    miner: miner.clone(),
                    validator,
                });
            }
            Ok(())
        })
    }

    pub(crate) fn confirm_fraud_claim(
        round: u64,
        miner: T::AccountId,
        validator: T::AccountId,
        gradient: Gradient<T>,
    ) -> DispatchResult {
        ensure!(
            Self::fraud_window_open(round),
            Error::<T>::FraudWindowClosed
        );
        let claim = PendingFraud::<T>::get(round, &miner).ok_or(Error::<T>::NoPendingFraud)?;
        ensure!(validator != claim.reporter, Error::<T>::SelfVerification);
        let reveal = Reveals::<T>::get(round, &miner).ok_or(Error::<T>::NoFraud)?;
        ensure!(reveal.verified && reveal.valid, Error::<T>::NoFraud);
        Self::ensure_exact_gradient(&claim.gradient)?;
        Self::ensure_exact_gradient(&reveal.gradient)?;

        let matches_reporter = Self::cosine_similarity_ppm(&claim.gradient, &gradient)
            >= T::SimilarityThresholdPpm::get();
        let matches_miner = Self::cosine_similarity_ppm(&reveal.gradient, &gradient)
            >= T::SimilarityThresholdPpm::get();
        ensure!(matches_reporter && !matches_miner, Error::<T>::NoFraud);

        let mut confirmers = FraudConfirmers::<T>::get(round, &miner);
        ensure!(
            !confirmers.iter().any(|who| who == &validator),
            Error::<T>::AlreadyVoted
        );
        confirmers
            .try_push(validator.clone())
            .map_err(|_| Error::<T>::Overflow)?;
        let confirm_count = confirmers.len() as u32;
        FraudConfirmers::<T>::insert(round, &miner, confirmers);
        ValidatorWork::<T>::mutate(round, &validator, |c| *c = c.saturating_add(1));
        Self::deposit_event(Event::FraudClaimConfirmed {
            round,
            miner: miner.clone(),
            validator,
            confirm_count,
        });

        if confirm_count < FRAUD_CONFIRM_QUORUM {
            return Ok(());
        }

        Self::finalize_fraud_slash(round, miner, claim.reporter)
    }

    pub(crate) fn finalize_fraud_slash(
        round: u64,
        miner: T::AccountId,
        reporter: T::AccountId,
    ) -> DispatchResult {
        Reveals::<T>::try_mutate(round, &miner, |maybe| -> DispatchResult {
            let reveal = maybe.as_mut().ok_or(Error::<T>::NoFraud)?;
            reveal.valid = false;
            Ok(())
        })?;
        MinerWork::<T>::remove(round, &miner);
        PendingFraud::<T>::remove(round, &miner);
        FraudReported::<T>::insert(round, &miner, true);

        if let Some(approver) = ProofApprover::<T>::take(round, &miner) {
            Self::slash_validator(&approver);
        }

        let (reporter_reward, burned) = Self::slash_miner(&miner, Some(&reporter));
        Self::deposit_event(Event::FraudReported {
            round,
            miner,
            reporter,
            reporter_reward,
            burned,
        });
        Ok(())
    }

    pub(crate) fn do_verify_canary(origin: OriginFor<T>, gradient: Gradient<T>) -> DispatchResult {
        let validator = ensure_signed(origin)?;
        Self::ensure_validator_ready(&validator)?;
        Self::ensure_exact_gradient(&gradient)?;

        let canary = Canary::<T>::get().ok_or(Error::<T>::NoCanary)?;
        ensure!(canary.active, Error::<T>::NoCanary);
        Self::ensure_exact_gradient(&canary.gradient)?;

        let round = CurrentRound::<T>::get();
        ensure!(
            !CanaryVotes::<T>::get(round, &validator),
            Error::<T>::CanaryAlreadyVoted
        );
        CanaryVotes::<T>::insert(round, &validator, true);

        let similarity_ppm = Self::cosine_similarity_ppm(&canary.gradient, &gradient);
        let accepted = similarity_ppm >= T::SimilarityThresholdPpm::get();
        if accepted {
            let slashed = Self::slash_validator(&validator);
            Self::deposit_event(Event::CanaryAccepted {
                round,
                validator,
                slashed,
            });
        } else {
            ValidatorWork::<T>::mutate(round, &validator, |c| *c = c.saturating_add(1));
            Self::deposit_event(Event::CanaryRejected { round, validator });
        }
        Ok(())
    }

    /// Integer cosine similarity in parts-per-million, clamped to `[0, 1_000_000]`.
    /// Both sketches must be exactly `MaxGradientLen`; short or mismatched vectors score 0.
    pub fn cosine_similarity_ppm(left: &[i32], right: &[i32]) -> u32 {
        let expected = T::MaxGradientLen::get() as usize;
        if left.len() != expected || right.len() != expected {
            return 0;
        }
        let n = left.len();
        let mut dot: i128 = 0;
        let mut norm_l: u128 = 0;
        let mut norm_r: u128 = 0;
        for i in 0..n {
            let a = left[i] as i128;
            let b = right[i] as i128;
            dot = dot.saturating_add(a.saturating_mul(b));
            norm_l = norm_l.saturating_add((a.saturating_mul(a)) as u128);
            norm_r = norm_r.saturating_add((b.saturating_mul(b)) as u128);
        }
        if norm_l == 0 || norm_r == 0 {
            return if left[..n] == right[..n] {
                SIMILARITY_SCALE
            } else {
                0
            };
        }
        if dot <= 0 {
            return 0;
        }
        let denom = Self::isqrt_u128(norm_l).saturating_mul(Self::isqrt_u128(norm_r));
        if denom == 0 {
            return 0;
        }
        let ppm = (dot as u128).saturating_mul(SIMILARITY_SCALE as u128) / denom;
        ppm.min(SIMILARITY_SCALE as u128) as u32
    }

    pub(crate) fn isqrt_u128(n: u128) -> u128 {
        if n < 2 {
            return n;
        }
        let mut x0 = n / 2;
        let mut x1 = (x0 + n / x0) / 2;
        while x1 < x0 {
            x0 = x1;
            x1 = (x0 + n / x0) / 2;
        }
        x0
    }

    /// Slash a miner. When `reporter` is set, 50% of the seized amount is paid to the
    /// reporter and the rest is burned. Otherwise the whole amount is burned.
    pub(crate) fn slash_miner(
        who: &T::AccountId,
        reporter: Option<&T::AccountId>,
    ) -> (BalanceOf<T>, BalanceOf<T>) {
        let mut seized = BalanceOf::<T>::zero();
        if let Some(mut miner) = Miners::<T>::get(who) {
            let amount = miner.bonded;
            if !amount.is_zero() {
                let (imbalance, _) = T::Currency::slash_reserved(who, amount);
                seized = seized.saturating_add(imbalance.peek());
                Self::distribute_slash(imbalance, reporter);
                miner.bonded = BalanceOf::<T>::zero();
                Self::deposit_event(Event::MinerSlashed {
                    miner: who.clone(),
                    amount,
                });
            }
            if miner.active {
                miner.active = false;
                Self::decrement_active_miners();
            }
            Miners::<T>::insert(who, miner);
        }

        let immature = ImmatureBalance::<T>::get(who);
        if !immature.is_zero() {
            let (imbalance, _) = T::Currency::slash(who, immature);
            seized = seized.saturating_add(imbalance.peek());
            Self::distribute_slash(imbalance, reporter);
            ImmatureBalance::<T>::insert(who, BalanceOf::<T>::zero());
            T::Currency::remove_lock(COINBASE_LOCK_ID, who);
        }

        Self::split_slash_amounts(seized, reporter.is_some())
    }

    pub(crate) fn slash_false_reporter(who: &T::AccountId) {
        if Validators::<T>::contains_key(who) {
            Self::slash_validator(who);
            return;
        }
        let bond = T::ValidatorBond::get();
        let free = T::Currency::free_balance(who);
        let amount = bond.min(free);
        if !amount.is_zero() {
            let (imbalance, _) = T::Currency::slash(who, amount);
            drop(imbalance);
        }
    }

    pub(crate) fn distribute_slash(
        imbalance: <T::Currency as Currency<T::AccountId>>::NegativeImbalance,
        reporter: Option<&T::AccountId>,
    ) {
        if let Some(reporter) = reporter {
            let total = imbalance.peek();
            let share = T::ReporterSharePercent::get().min(100);
            let reporter_cut = total
                .saturating_mul(BalanceOf::<T>::unique_saturated_from(share as u128))
                / BalanceOf::<T>::unique_saturated_from(100u128);
            let (to_reporter, to_burn) = imbalance.split(reporter_cut);
            T::Currency::resolve_creating(reporter, to_reporter);
            drop(to_burn);
        } else {
            drop(imbalance);
        }
    }

    pub(crate) fn split_slash_amounts(
        seized: BalanceOf<T>,
        has_reporter: bool,
    ) -> (BalanceOf<T>, BalanceOf<T>) {
        if !has_reporter || seized.is_zero() {
            return (BalanceOf::<T>::zero(), seized);
        }
        let share = T::ReporterSharePercent::get().min(100);
        let reporter_cut = seized
            .saturating_mul(BalanceOf::<T>::unique_saturated_from(share as u128))
            / BalanceOf::<T>::unique_saturated_from(100u128);
        (reporter_cut, seized.saturating_sub(reporter_cut))
    }

    pub(crate) fn capped_reward(requested: BalanceOf<T>) -> BalanceOf<T> {
        let issuance = T::Currency::total_issuance();
        let remaining = T::MaxSupply::get().saturating_sub(issuance);
        requested.min(remaining)
    }

    pub(crate) fn percent(amount: BalanceOf<T>, pct: u32) -> BalanceOf<T> {
        amount.saturating_mul(BalanceOf::<T>::unique_saturated_from(pct as u128))
            / BalanceOf::<T>::unique_saturated_from(100u128)
    }

    pub(crate) fn proportion(amount: BalanceOf<T>, part: u128, total: u128) -> BalanceOf<T> {
        if total == 0 {
            return BalanceOf::<T>::zero();
        }
        let amount_u: u128 = amount.saturated_into();
        let share = amount_u.saturating_mul(part) / total;
        BalanceOf::<T>::unique_saturated_from(share)
    }

    pub(crate) fn split_maintenance_reward(
        founder_pool: BalanceOf<T>,
    ) -> (BalanceOf<T>, BalanceOf<T>) {
        let maintenance = founder_pool / BalanceOf::<T>::unique_saturated_from(2u128);
        let authors = founder_pool.saturating_sub(maintenance);
        (authors, maintenance)
    }
}
