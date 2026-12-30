//! SCALE-encoded types shared by bitAI PoUW storage, events, and clients.

use codec::{Decode, DecodeWithMemTracking, Encode, MaxEncodedLen};
use scale_info::TypeInfo;
use sp_runtime::Debug;

/// VRAM hardware class advertised by a miner or required by a task.
#[derive(
    Clone,
    Copy,
    Encode,
    Decode,
    DecodeWithMemTracking,
    Eq,
    PartialEq,
    Debug,
    TypeInfo,
    MaxEncodedLen,
)]
pub enum VramTier {
    /// 4–6 GB VRAM: small models and LoRA adapters.
    Tier1,
    /// 8–12 GB VRAM: medium models with quantization.
    Tier2,
    /// 16–24+ GB VRAM: large models.
    Tier3,
}

impl VramTier {
    /// Relative work multiplier used when scoring confirmed training.
    pub fn work_multiplier(self) -> u32 {
        match self {
            Self::Tier1 => 1,
            Self::Tier2 => 2,
            Self::Tier3 => 4,
        }
    }
}

/// Registered GPU miner.
#[derive(
    Clone, Encode, Decode, DecodeWithMemTracking, Eq, PartialEq, Debug, TypeInfo, MaxEncodedLen,
)]
pub struct MinerInfo<Balance> {
    pub tier: VramTier,
    pub bonded: Balance,
    pub active: bool,
}

/// Registered proof validator.
#[derive(
    Clone, Encode, Decode, DecodeWithMemTracking, Eq, PartialEq, Debug, TypeInfo, MaxEncodedLen,
)]
pub struct ValidatorInfo<Balance> {
    pub bonded: Balance,
    pub active: bool,
}

/// Live Aura/GRANDPA authority captured at the v2.2 upgrade.
#[derive(
    Clone, Encode, Decode, DecodeWithMemTracking, Eq, PartialEq, Debug, TypeInfo, MaxEncodedLen,
)]
pub struct FallbackAuthorityRecord<AccountId> {
    pub account: AccountId,
    pub aura: [u8; 32],
    pub grandpa: [u8; 32],
}

/// Registered Aura/GRANDPA block producer.
#[derive(
    Clone, Encode, Decode, DecodeWithMemTracking, Eq, PartialEq, Debug, TypeInfo, MaxEncodedLen,
)]
pub struct BlockProducerInfo<Balance> {
    pub bonded: Balance,
    pub active: bool,
}

/// AI training task published to miners.
#[derive(
    Clone, Encode, Decode, DecodeWithMemTracking, Eq, PartialEq, Debug, TypeInfo, MaxEncodedLen,
)]
#[scale_info(skip_type_params(MaxCidLen))]
pub struct TaskInfo<AccountId, Balance, MaxCidLen: frame_support::traits::Get<u32>> {
    pub owner: Option<AccountId>,
    pub model_cid: frame_support::BoundedVec<u8, MaxCidLen>,
    pub data_cid: frame_support::BoundedVec<u8, MaxCidLen>,
    pub tier: VramTier,
    pub paid: bool,
    pub active: bool,
    /// Original bounty escrowed from the submitter.
    pub bounty: Balance,
    /// Bounty still reserved for unpaid epochs or a later refund.
    pub remaining_bounty: Balance,
    /// Requested training rounds for this paid task.
    pub epochs: u32,
    /// Training rounds still assigned to this task.
    pub remaining_epochs: u32,
}

/// Hidden proof submitted in the commit phase.
#[derive(
    Clone, Encode, Decode, DecodeWithMemTracking, Eq, PartialEq, Debug, TypeInfo, MaxEncodedLen,
)]
pub struct CommitRecord<Hash, BlockNumber> {
    pub commitment: Hash,
    pub block: BlockNumber,
}

/// Opened training proof.
#[derive(
    Clone, Encode, Decode, DecodeWithMemTracking, Eq, PartialEq, Debug, TypeInfo, MaxEncodedLen,
)]
#[scale_info(skip_type_params(MaxGradientLen, MaxCidLen))]
pub struct RevealRecord<
    Hash,
    MaxGradientLen: frame_support::traits::Get<u32>,
    MaxCidLen: frame_support::traits::Get<u32>,
> {
    pub merkle_root: Hash,
    pub loss_before: u64,
    pub loss_after: u64,
    pub gradient: frame_support::BoundedVec<i32, MaxGradientLen>,
    pub iterations: u64,
    pub work: u128,
    pub verified: bool,
    pub valid: bool,
    pub model_cid: frame_support::BoundedVec<u8, MaxCidLen>,
}

/// Coinbase output waiting for maturity.
#[derive(
    Clone, Encode, Decode, DecodeWithMemTracking, Eq, PartialEq, Debug, TypeInfo, MaxEncodedLen,
)]
pub struct ImmatureOutput<AccountId, Balance> {
    pub who: AccountId,
    pub amount: Balance,
}

/// Random invalid honeypot proof used to catch lazy validators.
#[derive(
    Clone, Encode, Decode, DecodeWithMemTracking, Eq, PartialEq, Debug, TypeInfo, MaxEncodedLen,
)]
#[scale_info(skip_type_params(MaxGradientLen))]
pub struct CanaryChallenge<Hash, MaxGradientLen: frame_support::traits::Get<u32>> {
    pub merkle_root: Hash,
    pub loss_before: u64,
    pub loss_after: u64,
    pub gradient: frame_support::BoundedVec<i32, MaxGradientLen>,
    pub active: bool,
}

/// Pending fraud claim waiting for an independent validator quorum.
#[derive(
    Clone, Encode, Decode, DecodeWithMemTracking, Eq, PartialEq, Debug, TypeInfo, MaxEncodedLen,
)]
#[scale_info(skip_type_params(MaxGradientLen))]
pub struct FraudClaim<AccountId, MaxGradientLen: frame_support::traits::Get<u32>> {
    pub reporter: AccountId,
    pub gradient: frame_support::BoundedVec<i32, MaxGradientLen>,
}
