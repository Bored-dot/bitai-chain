"""Network constants, magic bytes, regexes, suffixes, and reward parameters."""

from __future__ import annotations

import logging
import re
import threading
from pathlib import Path
from typing import Optional

LOG = logging.getLogger("bitai-miner")
ACCEPTED_LEVEL = 25
logging.addLevelName(ACCEPTED_LEVEL, "ACCEPTED")

DASHBOARD: Optional["MinerDashboard"] = None
INTENSITY: Optional["IntensityController"] = None
DEBUG_MODE = False



DEFAULT_URL = "wss://rpc.bitaichain.org"
LOCAL_AUTHOR_HTTP = "http://127.0.0.1:9944"
SESSION_KEYS_PATH = Path(__file__).resolve().parent.parent / ".session-keys.env"
PALLET = "BitaiPouw"
MINERS_STORAGE = "Miners"
ZERO_BALANCE_REGISTER_HINT = (
    "Account has 0 BTAI to pay registration gas fee — fund this wallet with at least 1 BTAI or use your funded wallet"
)
BLOCKS_PER_ROUND = 50
MAX_GRADIENT_LEN = 64
LOSS_SCALE = 1_000_000_000
GRAD_SCALE = 1_000_000
SIMILARITY_THRESHOLD_PPM = 995_000
SIMILARITY_SCALE = 1_000_000
ROUND_ABORT_ELAPSED_BLOCKS = 46  # abort when current_block >= round_start + 46
VERIFY_JITTER_MIN_S = 0.1
VERIFY_JITTER_MAX_S = 1.2
SS58_FORMAT = 42
FORBIDDEN_MODEL_SUFFIXES = {".pkl", ".pickle", ".pt", ".pth", ".ckpt", ".joblib", ".bin"}
ALLOWED_MODEL_SUFFIX = ".safetensors"
FORBIDDEN_DATASET_SUFFIXES = set(FORBIDDEN_MODEL_SUFFIXES)
ALLOWED_DATASET_SUFFIXES = {".safetensors", ".parquet", ".jsonl", ".json", ".txt", ".csv"}
PARQUET_MAGIC = b"PAR1"
PICKLE_MAGIC_PREFIXES = (b"\x80\x02", b"\x80\x03", b"\x80\x04", b"\x80\x05", b"\x80\x06")
ARTIFACT_ROOT = Path(__file__).resolve().parent.parent / "artifacts"
CLIENT_ROOT = Path(__file__).resolve().parent.parent
WALLET_ENV_PATH = CLIENT_ROOT / ".wallet.env"
WALLET_CONFIRMATION = "START"
MNEMONIC_WORD_COUNTS = {12, 15, 18, 21, 24}
DEFAULT_IPFS_GATEWAYS = (
    "http://127.0.0.1:8080/ipfs",
    "https://gateway.pinata.cloud/ipfs",
    "https://ipfs.io/ipfs",
    "https://cloudflare-ipfs.com/ipfs",
    "https://dweb.link/ipfs",
)
DEFAULT_IPFS_API = "http://127.0.0.1:5001"
PINATA_PIN_URL = "https://api.pinata.cloud/pinning/pinFileToIPFS"
DEFAULT_IPFS_MAX_BYTES = 500 * 1024 * 1024
DEFAULT_IPFS_TIMEOUT_S = 30.0
DEFAULT_IPFS_WALL_CLOCK_S = 45.0
LOCAL_IPFS_TIMEOUT_S = 3.0
VRAM_BYTES_PER_PARAM = 4
VRAM_TRAINING_COPIES = 4  # weights + gradients + Adam first/second moments
VRAM_SAFETY_MARGIN = 0.10
PINATA_UPLOAD_TIMEOUT_S = 120.0
IPFS_CHUNK_BYTES = 64 * 1024
IPFS_USER_AGENT = (
    "Mozilla/5.0 (compatible; bitAI-miner/1.0; +https://github.com/Bored-dot/bitai-chain)"
)
IPFS_429_RETRIES = 2
IPFS_429_BACKOFF_S = 0.75
CID_SAFE_RE = re.compile(r"^[A-Za-z0-9]{10,128}$")
CIDV0_RE = re.compile(r"^Qm[1-9A-HJ-NP-Za-km-z]{44}$")
CIDV1_RE = re.compile(r"^baf(?:ybei|krei)[a-z2-7]{52}$")
CONTENT_HASH_CID_RE = re.compile(r"^bafy[0-9a-f]{56}$")
# Built-in fallback task CIDs from pallet-bitai-pouw. They are public IPFS
# placeholders (the well-known "hello world" object and a sibling hash), not
# trained .safetensors checkpoints.
FALLBACK_PLACEHOLDER_CIDS = {
    "bafybeigdyrzt5sfp7udm7hu76uh7y26nf3efuylqabf3oclgtqy55fbzdi",
    "bafybeihdwdcefgh4dqkjv67uzcmw7ojee6xedzdetojuzjevtenxquvyku",
}
# prajjwal1/bert-tiny currently publishes model.safetensors on the conversion
# revision; keep the user-facing main URL first so a later merge still works.
DEFAULT_BASELINE_MODEL_URLS = (
    "https://huggingface.co/prajjwal1/bert-tiny/resolve/main/model.safetensors",
    "https://huggingface.co/prajjwal1/bert-tiny/resolve/refs%2Fpr%2F13/model.safetensors",
)
DEFAULT_BASELINE_MODEL_FILENAME = "default_baseline_bert_tiny.safetensors"
DEFAULT_BASELINE_MODEL_SHA256 = "6b2bd012806ff8d9039974d3c3dea015c7c53b8b00573eceb712227898fff8dc"
DEFAULT_BASELINE_MODEL_MAX_BYTES = 32 * 1024 * 1024
DEFAULT_BASELINE_DOWNLOAD_TIMEOUT_S = 60.0
DEFAULT_BASELINE_LOAD_LOG = "loaded default baseline Hugging Face model (bert-tiny .safetensors)"
OUTPUT_KEEP_COUNT = 10
OUTPUT_CHECKPOINT_RE = re.compile(r"^round_\d+_[A-Za-z0-9]+\.(?:safetensors|bitai\.enc)$")
BITAI_ENC_MAGIC = b"BITAIENC"
BITAI_ENCRYPT_TO_META = "bitai_encrypt_to"
BITAI_ENC_SUFFIX = ".bitai.enc"
X25519_KEY_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
KUBO_VERSION = "v0.43.2"
KUBO_SHA256 = {
    "linux-amd64": "94b3199660350530438be8bebf51e1e995d0bfae57184294c2f35b9a128378ca",
    "linux-arm64": "5a9115f2d2ce64c60c3a9d0743c3e47d723bcd9b0fff76af730eab0b49c0be62",
    "linux-riscv64": "0ffcfc4a0730e9dcae78a7d6b1ed6487cca37fc3ee6165cd2c2f3b7405a7f924",
    "darwin-amd64": "134fd3c2923936ff0b725986a86123d7d735fc6847cfc0f9a14881207f03a169",
    "darwin-arm64": "62a0d2cdfdc831bb9e21b89d8d6c7cd1f3187ab42efc8a359482e7d9be75679a",
}
KUBO_DOWNLOAD_TIMEOUT_S = 120.0
IPFS_DAEMON_WAIT_S = 45.0
DATASET_FEATURE_KEYS = ("x", "features", "inputs", "data", "X")
DATASET_LABEL_KEYS = ("y", "labels", "targets", "Y")
HF_TEXT_COLUMN = "text"
HF_PROMPT_COMPLETION_COLUMNS = ("prompt", "completion")
HF_INSTRUCTION_OUTPUT_COLUMNS = ("instruction", "output")
HF_INPUT_OUTPUT_COLUMNS = ("input", "output")
TEXT_DATASET_FEATURE_DIM = 32
LORA_METADATA_KEYS = ("base_model", "lora_r", "lora_alpha", "target_modules", "learning_rate")
HF_REPO_ID_RE = re.compile(r"^[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+$")
LORA_TARGET_MODULE_RE = re.compile(r"^[A-Za-z0-9_.]+$")
LORA_TOKEN_VOCAB = 256
LORA_TOKEN_LENGTH = 32
HF_FROM_PRETRAINED_KWARGS = {
    "use_safetensors": True,
    "trust_remote_code": False,
}
HF_SAFETENSORS_CANDIDATES = (
    "model.safetensors",
    "adapter_model.safetensors",
)
HF_DATASET_FILE_CANDIDATES = (
    "train.parquet",
    "data/train.parquet",
    "train.jsonl",
    "data/train.jsonl",
    "train.csv",
    "data.csv",
    "dataset.safetensors",
    "train.safetensors",
)
HF_ALLOWED_HOST_SUFFIXES = (".huggingface.co", ".hf.co")
HF_DATASET_SUFFIXES = (".parquet", ".jsonl", ".json", ".csv", ".txt", ".safetensors")
SURI_CLI_DISABLED_MESSAGE = (
    "`--suri` is disabled. Set BITAI_SURI in the environment so the secret never appears in process argv."
)

TIER_ORDER = {"Tier1": 1, "Tier2": 2, "Tier3": 3}
SHUTDOWN_UNREGISTER_TIMEOUT_S = 8.0
PRIORITY_RETRY_BACKOFF_S = 1.5
VALIDATOR_JAIL_GUIDANCE = (
    "This account is jailed for validation. Create a fresh sub-account with 15 BTAI to validate."
)
_VALIDATOR_UNREGISTER_DONE = threading.Event()

UNIT = 1_000_000_000_000
DEFAULT_MINER_SLOTS = 4_096
INITIAL_ROUND_REWARD = 100 * UNIT
MINER_BOND_TIER_MID_MINERS = 100
MINER_BOND_TIER_HIGH_MINERS = 2_048
VALIDATOR_BOND_BTAI = 10
NOT_MINER_BACKOFF_BASE_S = 6.0
NOT_MINER_BACKOFF_MAX_S = 60.0
HALVING_INTERVAL_ROUNDS = 210_000
MINER_REWARD_PERCENT = 84
VALIDATOR_REWARD_PERCENT = 15

INTENSITY_MODES = ("light", "medium", "high", "auto")
INTENSITY_SLEEP_S = {
    "high": 0.0,
    "medium": 0.018,
    "light": 0.052,
}
INTENSITY_MEMORY_FRACTION = {
    "high": 1.0,
    "medium": 0.92,
    "light": 0.85,
}
DEADLINE_GUARD_BLOCKS = 12
AUTO_POLL_INTERVAL_S = 2.0
AUTO_TEMP_THROTTLE_C = 74.0
AUTO_FAN_THROTTLE_PCT = 78.0
AUTO_POWER_THROTTLE_PCT = 88.0
AUTO_TEMP_RAMP_C = 66.0
AUTO_FAN_RAMP_PCT = 65.0
AUTO_SLEEP_MIN_S = 0.0
AUTO_SLEEP_MAX_S = 0.055
AUTO_SLEEP_STEP_S = 0.004
HOTKEY_TO_INTENSITY = {"1": "light", "2": "medium", "3": "high", "4": "auto"}

TINY_MLP_KEY_RE = re.compile(r"^net\.\d+\.(weight|bias)$")
