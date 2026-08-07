import dataclasses
import enum
import hashlib
import logging
import socket
from typing import Literal

import tyro

from mme_vla_suite.policies import policy as _policy
from mme_vla_suite.policies import policy_config as _policy_config
from mme_vla_suite.serving import stateless_batched_websocket_server
from mme_vla_suite.serving import websocket_policy_server
from mme_vla_suite.training import config as _config

from pathlib import Path


class EnvMode(enum.Enum):
    """Supported environments."""

    HISTORY_BENCH = "history_bench"


@dataclasses.dataclass
class Checkpoint:
    """Load a policy from a trained checkpoint."""

    # Training config name (e.g., "pi0_aloha_sim").
    config: str
    # Checkpoint directory (e.g., "checkpoints/pi0_aloha_sim/exp/10000").
    dir: str
    
    def __post_init__(self):
        self.dir = Path(self.dir)


@dataclasses.dataclass
class Default:
    """Use the default policy for the given environment."""


@dataclasses.dataclass
class Args:
    """Arguments for the serve_policy script."""

    # Environment to serve the policy for. This is only used when serving default policies.
    env: EnvMode = EnvMode.HISTORY_BENCH

    # If provided, will be used in case the "prompt" key is not present in the data, or if the model doesn't have a default
    # prompt.
    default_prompt: str | None = None

    # Port to serve the policy on.
    port: int = 8000
    # Record the policy's behavior for debugging.
    record: bool = False
    seed: int = 42

    serving_mode: Literal["legacy", "stateless-batched"] = "legacy"
    max_batch_size: int = 2
    max_wait_ms: float = 100.0
    max_queue_size: int = 256
    batch_buckets: tuple[int, ...] = (1, 2, 4)
    encode_max_batch_size: int = 1
    encode_max_wait_ms: float = 0.0
    encode_max_total_frames: int = 128
    legacy_exact_encode: bool = False
    prewarm_only: bool = False

    # Specifies how to load the policy. If not provided, the default policy for the environment will be used.
    policy: Checkpoint | Default = dataclasses.field(default_factory=Default)


# Default checkpoints that should be used for each environment.
DEFAULT_CHECKPOINT: dict[EnvMode, Checkpoint] = {
    EnvMode.HISTORY_BENCH: Checkpoint(
        config="mme_vla_suite",
        dir="gs://openpi-assets/checkpoints/pi05_base",
    )
}


def create_default_policy(env: EnvMode, *, default_prompt: str | None = None) -> _policy.MME_VLA_Policy:
    """Create a default policy for the given environment."""
    if checkpoint := DEFAULT_CHECKPOINT.get(env):
        return _policy_config.create_trained_policy(
            _config.get_config(checkpoint.config), checkpoint.dir, default_prompt=default_prompt
        )
    raise ValueError(f"Unsupported environment mode: {env}")


def _checkpoint_fingerprint(checkpoint: Checkpoint, seed: int) -> str:
    checkpoint_dir = checkpoint.dir.resolve()
    history_path = checkpoint_dir.parent / "history_config.txt"
    history_config = history_path.read_text() if history_path.exists() else ""
    payload = "\n".join(
        [
            "robomme-stateless-protocol-v2",
            checkpoint.config,
            str(checkpoint_dir),
            history_config,
            str(seed),
        ]
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def create_policy(args: Args):
    """Create a policy from the given arguments."""
    match args.policy:
        case Checkpoint():
            stateless = args.serving_mode == "stateless-batched"
            return _policy_config.create_trained_policy(
                _config.get_config(args.policy.config), args.policy.dir, default_prompt=args.default_prompt,
                seed=args.seed,
                stateless=stateless,
                model_fingerprint=(
                    _checkpoint_fingerprint(args.policy, args.seed)
                    if stateless
                    else None
                ),
                max_encode_frames=args.encode_max_total_frames,
                legacy_exact_encode=args.legacy_exact_encode,
            )
        case Default():
            if args.serving_mode == "stateless-batched":
                raise ValueError(
                    "stateless-batched serving requires an explicit checkpoint"
                )
            return create_default_policy(args.env, default_prompt=args.default_prompt)


def main(args: Args) -> None:
    policy = create_policy(args)
    policy_metadata = policy.metadata

    if args.prewarm_only:
        if args.serving_mode != "stateless-batched":
            raise ValueError("prewarm-only requires stateless-batched serving")
        if not args.batch_buckets or max(args.batch_buckets) < args.max_batch_size:
            raise ValueError("batch-buckets must cover max-batch-size")
        # Compile every bucket reachable by a logical batch no larger than the
        # configured maximum. For max_batch_size=3 and buckets=(1,2,4), bucket
        # 4 is reachable and must be warmed even though 4 > max_batch_size.
        largest_reachable = min(
            size for size in args.batch_buckets if size >= args.max_batch_size
        )
        batch_sizes = tuple(
            size for size in args.batch_buckets if size <= largest_reachable
        )
        logging.info("Prewarming stateless policy batch sizes %s", batch_sizes)
        policy.warmup(batch_sizes)
        logging.info("Prewarm complete")
        return

    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logging.info("Creating server (host: %s, ip: %s)", hostname, local_ip)

    if args.serving_mode == "stateless-batched":
        server = stateless_batched_websocket_server.StatelessBatchedWebsocketPolicyServer(
            policy=policy,
            host="0.0.0.0",
            port=args.port,
            max_batch_size=args.max_batch_size,
            max_wait_ms=args.max_wait_ms,
            max_queue_size=args.max_queue_size,
            batch_buckets=args.batch_buckets,
            encode_max_batch_size=args.encode_max_batch_size,
            encode_max_wait_ms=args.encode_max_wait_ms,
            encode_max_total_frames=args.encode_max_total_frames,
        )
    else:
        server = websocket_policy_server.WebsocketPolicyServer(
            policy=policy,
            host="0.0.0.0",
            port=args.port,
            metadata=policy_metadata,
        )
    server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
