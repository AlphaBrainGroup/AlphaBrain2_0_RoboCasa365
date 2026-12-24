# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License").
"""V2 batch policy websocket entry point.

Legacy/OpenPI/external adapter backends are intentionally not included.
"""

import argparse
import json
import logging


def build_argparser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy_backend", choices=("v2",), default="v2")
    parser.add_argument("--ckpt_path", required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--build-report", default=None)
    parser.add_argument("--benchmark", default="libero")
    parser.add_argument("--normalization-stats", dest="normalization_stats", default=None)
    parser.add_argument(
        "--camera-roles",
        dest="camera_roles",
        default=None,
        help="JSON object mapping agentview and wrist to training camera keys",
    )
    parser.add_argument(
        "--allow-unverified-goal-frame",
        dest="allow_unverified_goal_frame",
        action="store_true",
        help="Accept external 3D goal poses when the checkpoint's action frame cannot be verified "
        "(refused by default)",
    )
    parser.add_argument(
        "--prompt-only-context",
        dest="prompt_only_context",
        action="store_true",
        help="Generate no subtask answer: the DiT reads the prompt alone, as training reads a row "
        "without a subtask annotation (off by default)",
    )
    parser.add_argument(
        "--gripper-invert",
        dest="gripper_invert",
        choices=("auto", "on", "off"),
        default="auto",
        help="Negate the model's action gripper back before denormalizing: auto follows the checkpoint's "
        "gripper_action_invert, on/off force it",
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=10093)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--idle_timeout", type=int, default=1800)
    parser.add_argument("--max_batch_size", type=int, default=8)
    parser.add_argument("--max_wait_ms", type=float, default=5.0)
    parser.add_argument("--max_pending_requests", type=int, default=1024)
    parser.add_argument("--request_timeout_s", type=float, default=120.0)
    parser.add_argument("--ready_file", default=None)
    return parser


def main(args):
    if args.policy_backend != "v2":
        raise ValueError("Only --policy_backend v2 is supported")
    from scripts.v2.infer.batch_policy import BatchPolicy

    from .tools.websocket_policy_server import WebsocketPolicyServer

    camera_roles = json.loads(args.camera_roles) if args.camera_roles else None
    policy = BatchPolicy(
        args.ckpt_path,
        config=args.config,
        build_report=getattr(args, "build_report", None),
        benchmark=args.benchmark,
        normalization_stats=args.normalization_stats,
        camera_roles=camera_roles,
        device=args.device,
        allow_unverified_goal_frame=args.allow_unverified_goal_frame,
        prompt_only_context=args.prompt_only_context,
        gripper_invert=args.gripper_invert,
    )
    metadata = dict(policy.metadata)
    policy.warmup(args.max_batch_size)
    metadata.update({"max_batch_size": args.max_batch_size, "ready_after_bind": True})
    server = WebsocketPolicyServer(
        policy,
        host=args.host,
        port=args.port,
        idle_timeout=args.idle_timeout,
        metadata=metadata,
        ready_file=args.ready_file,
        max_batch_size=args.max_batch_size,
        max_wait_ms=args.max_wait_ms,
        max_pending_requests=args.max_pending_requests,
        request_timeout_s=args.request_timeout_s,
    )
    logging.info("serving V2 policy on %s:%s", args.host, args.port)
    server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(build_argparser().parse_args())
