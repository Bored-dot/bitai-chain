// This file is part of Substrate.

// Copyright (C) Parity Technologies (UK) Ltd.
// SPDX-License-Identifier: Apache-2.0

// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// 	http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use crate::{
	AccountId, BalancesConfig, RuntimeGenesisConfig, SessionConfig, SessionKeys, SudoConfig,
	GENESIS_MESSAGE,
};
use alloc::{vec, vec::Vec};
use frame_support::{build_struct_json_patch, BoundedVec};
use serde_json::Value;
use sp_consensus_aura::sr25519::AuthorityId as AuraId;
use sp_consensus_grandpa::AuthorityId as GrandpaId;
use sp_core::{crypto::Ss58Codec, ed25519, sr25519};
use sp_genesis_builder::{self, PresetId};
use sp_keyring::Sr25519Keyring;

fn session_keys(aura: AuraId, grandpa: GrandpaId) -> SessionKeys {
	SessionKeys { aura, grandpa }
}

// Returns the genesis config presets populated with given parameters.
fn testnet_genesis(
	initial_authorities: Vec<(AccountId, AuraId, GrandpaId)>,
	endowed_accounts: Vec<AccountId>,
	root: AccountId,
) -> Value {
	let validators: Vec<AccountId> = initial_authorities.iter().map(|x| x.0.clone()).collect();
	build_struct_json_patch!(RuntimeGenesisConfig {
		balances: BalancesConfig {
			balances: endowed_accounts
				.iter()
				.cloned()
				.map(|k| (k, 1u128 << 60))
				.collect::<Vec<_>>(),
		},
		// Aura and GRANDPA authorities are installed by `pallet_session` from the session keys.
		// Leaving these lists empty avoids the genesis double-init assertions.
		aura: pallet_aura::GenesisConfig { authorities: vec![] },
		grandpa: pallet_grandpa::GenesisConfig { authorities: vec![] },
		session: SessionConfig {
			keys: initial_authorities
				.iter()
				.map(|(account, aura, grandpa)| {
					(
						account.clone(),
						account.clone(),
						session_keys(aura.clone(), grandpa.clone()),
					)
				})
				.collect::<Vec<_>>(),
			..Default::default()
		},
		sudo: SudoConfig { key: Some(root) },
		bitai_pouw: pallet_bitai_pouw::GenesisConfig {
			validators: validators.clone(),
			genesis_authorities: validators,
			..Default::default()
		},
	})
}

/// Return the development genesis config.
pub fn development_config_genesis() -> Value {
	testnet_genesis(
		vec![(
			sp_keyring::Sr25519Keyring::Alice.to_account_id(),
			sp_keyring::Sr25519Keyring::Alice.public().into(),
			sp_keyring::Ed25519Keyring::Alice.public().into(),
		)],
		vec![
			Sr25519Keyring::Alice.to_account_id(),
			Sr25519Keyring::Bob.to_account_id(),
			Sr25519Keyring::AliceStash.to_account_id(),
			Sr25519Keyring::BobStash.to_account_id(),
		],
		sp_keyring::Sr25519Keyring::Alice.to_account_id(),
	)
}

/// Return the local genesis config preset.
pub fn local_config_genesis() -> Value {
	testnet_genesis(
		vec![
			(
				sp_keyring::Sr25519Keyring::Alice.to_account_id(),
				sp_keyring::Sr25519Keyring::Alice.public().into(),
				sp_keyring::Ed25519Keyring::Alice.public().into(),
			),
			(
				sp_keyring::Sr25519Keyring::Bob.to_account_id(),
				sp_keyring::Sr25519Keyring::Bob.public().into(),
				sp_keyring::Ed25519Keyring::Bob.public().into(),
			),
		],
		Sr25519Keyring::iter()
			.filter(|v| v != &Sr25519Keyring::One && v != &Sr25519Keyring::Two)
			.map(|v| v.to_account_id())
			.collect::<Vec<_>>(),
		Sr25519Keyring::Alice.to_account_id(),
	)
}

/// Mainnet genesis preset identifier.
pub const MAINNET_RUNTIME_PRESET: &str = "mainnet";

/// Mainnet Aura authority SS58: `5DSLbBQPxFFyDKwKqwXQsd7egwtXGpyKKEihjf6demKVXg4L`
fn mainnet_aura_authority() -> AuraId {
	sr25519::Public::from_raw([
		0x3c, 0xbc, 0x0a, 0x85, 0x49, 0x24, 0x0c, 0x21, 0xc1, 0x0a, 0xb7, 0x66, 0xcb, 0xa1, 0x0c,
		0x79, 0x17, 0xa7, 0xaa, 0x75, 0xce, 0x4f, 0xaa, 0xa2, 0x7a, 0xdf, 0xf7, 0xcf, 0xeb, 0x08,
		0x92, 0x34,
	])
	.into()
}

/// Mainnet GRANDPA authority SS58: `5HnMw77M83Rwq3zoTfrggW8QCddGtCg5x3QsD5nUY3N7GTyb`
fn mainnet_grandpa_authority() -> GrandpaId {
	ed25519::Public::from_raw([
		0xfc, 0xf2, 0x67, 0xe1, 0xf7, 0xea, 0x50, 0xad, 0xa2, 0xa1, 0x03, 0x62, 0xfe, 0xa1, 0x45,
		0xc3, 0x88, 0x3c, 0x2f, 0x2b, 0x08, 0xcc, 0x40, 0x2c, 0xac, 0x6f, 0x29, 0x3f, 0x15, 0xb9,
		0x38, 0x05,
	])
	.into()
}

/// Mainnet validator account. The Aura session key is also the controller AccountId.
fn mainnet_validator_account() -> AccountId {
	AccountId::from_ss58check("5DSLbBQPxFFyDKwKqwXQsd7egwtXGpyKKEihjf6demKVXg4L")
		.expect("mainnet Aura session key is a valid SS58 account")
}

/// Fair Launch genesis for bitAI mainnet: 0 pre-mine, no sudo key, production authorities.
///
/// Token issuance starts at 0 BTAI. The NYT genesis timestamp proof is inscribed
/// in `pallet-bitai-pouw`. Session keys for the initial Pi 5 validator are registered
/// so Aura and GRANDPA can rotate permissionlessly after launch.
pub fn mainnet_config_genesis() -> Value {
	let validator = mainnet_validator_account();
	build_struct_json_patch!(RuntimeGenesisConfig {
		balances: BalancesConfig { balances: vec![] },
		// Aura and GRANDPA authorities are installed by `pallet_session` from the Pi 5 session keys.
		aura: pallet_aura::GenesisConfig { authorities: vec![] },
		grandpa: pallet_grandpa::GenesisConfig { authorities: vec![] },
		session: SessionConfig {
			keys: vec![(
				validator.clone(),
				validator.clone(),
				session_keys(mainnet_aura_authority(), mainnet_grandpa_authority()),
			)],
			..Default::default()
		},
		sudo: SudoConfig { key: None },
		bitai_pouw: pallet_bitai_pouw::GenesisConfig {
			genesis_message: BoundedVec::truncate_from(GENESIS_MESSAGE.as_bytes().to_vec()),
			validators: vec![validator.clone()],
			genesis_authorities: vec![validator],
			..Default::default()
		},
	})
}

/// Provides the JSON representation of predefined genesis config for given `id`.
pub fn get_preset(id: &PresetId) -> Option<Vec<u8>> {
	let patch = match id.as_ref() {
		sp_genesis_builder::DEV_RUNTIME_PRESET => development_config_genesis(),
		sp_genesis_builder::LOCAL_TESTNET_RUNTIME_PRESET => local_config_genesis(),
		MAINNET_RUNTIME_PRESET => mainnet_config_genesis(),
		_ => return None,
	};
	Some(
		serde_json::to_string(&patch)
			.expect("serialization to json is expected to work. qed.")
			.into_bytes(),
	)
}

/// List of supported presets.
pub fn preset_names() -> Vec<PresetId> {
	vec![
		PresetId::from(sp_genesis_builder::DEV_RUNTIME_PRESET),
		PresetId::from(sp_genesis_builder::LOCAL_TESTNET_RUNTIME_PRESET),
		PresetId::from(MAINNET_RUNTIME_PRESET),
	]
}
