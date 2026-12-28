"""Main bot loop for automated match-three gameplay.

Integrates DeviceController, VisionEngine, LogicSolver, FrameStabilizer,
UiDetector, VlmFallbackClient, SafetyGuard, and GameStateMachine into a
complete auto-play system with safe shutdown.
"""

from __future__ import annotations

import argparse
import time
import traceback
from pathlib import Path
from typing import TYPE_CHECKING, Any

from config_loader import load_config, normalize_config
from device_controller import DeviceController, create_device_controller
from frame_stabilizer import FrameStabilizer
from logic_solver import LogicSolver
from safety_guard import SafetyGuard
from state_machine import BotState, GameStateMachine
from ui_detector import UiDetector
from vision_engine import VisionEngine
from vlm_fallback import VlmFallbackClient

if TYPE_CHECKING:
    import numpy as np


class BotLoop:
    """Main auto-play loop for match-three game backed by GameStateMachine."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        config_path: str | Path = "config.json",
        *,
        controller: Any | None = None,
        vision: VisionEngine | None = None,
        solver: LogicSolver | None = None,
        stabilizer: FrameStabilizer | None = None,
        ui_detector: UiDetector | None = None,
        vlm_client: VlmFallbackClient | None = None,
        safety_guard: SafetyGuard | None = None,
        load_templates: bool = True,
    ) -> None:
        raw_cfg = config if config is not None else load_config(config_path)
        self.config = normalize_config(raw_cfg)

        self.controller = controller if controller is not None else create_device_controller(self.config)
        self.vision = vision if vision is not None else VisionEngine(self.config)
        solver_cfg = self.config["solver"]
        self.solver = (
            solver
            if solver is not None
            else LogicSolver(
                allow_swap_empty=solver_cfg["allow_swap_empty"],
                search_depth=solver_cfg["search_depth"],
                cascade_weight=solver_cfg["cascade_weight"],
                ply2_discount=solver_cfg["ply2_discount"],
                max_cascade_depth=solver_cfg["max_cascade_depth"],
                ply2_top_k=solver_cfg["ply2_top_k"],
            )
        )

        if load_templates:
            self.vision.load_templates(self.config["templates"]["dir"])

        self.fsm = GameStateMachine(
            config=self.config,
            controller=self.controller,
            vision=self.vision,
            solver=self.solver,
            stabilizer=stabilizer,
            ui_detector=ui_detector,
            vlm_client=vlm_client,
            safety_guard=safety_guard,
        )

    @property
    def stats(self) -> dict[str, Any]:
        return self.fsm.stats

    @property
    def banned_moves(self) -> set[tuple[tuple[int, int], tuple[int, int]]]:
        return self.fsm.banned_moves

    @property
    def last_move(self) -> tuple[tuple[int, int], tuple[int, int]] | None:
        return self.fsm.last_move

    @property
    def state(self) -> BotState:
        return self.fsm.state

    def _process_frame(self, frame: np.ndarray, now: float | None = None) -> BotState:
        return self.fsm.step(frame, now=now)

    def run(self, fps: float = 10.0, backend: str | None = None) -> None:
        """Run the main bot loop until interrupted or paused by escalation."""
        if fps <= 0:
            raise ValueError("fps must be greater than zero")

        print("=" * 60)
        print("Starting automated match-three bot loop (Phase 5 FSM)")
        print("=" * 60)

        self.stats["start_time"] = time.time()

        try:
            transport = self.config["device"]["transport"]
            target_backend = "http" if transport == "http" else (backend or self.config["device"]["stream_backend"])
            print(
                f"[System] Starting video stream (transport={transport}, backend={target_backend}, "
                f"fps={fps:g}, stabilizer={self.fsm.stabilizer.enabled}, vlm={self.fsm.vlm_client.enabled})..."
            )
            for frame in self.controller.iter_video_frames(fps=fps, backend=backend):
                state = self._process_frame(frame)
                if state == BotState.PAUSED:
                    print("[System] FSM entered PAUSED state; stopping loop safely.")
                    break
        except KeyboardInterrupt:
            print("\n[System] Interrupted by user, shutting down...")
        except Exception as e:
            print(f"\n[Error] Unexpected error: {e}")
            traceback.print_exc()
        finally:
            self._cleanup()

    def _cleanup(self) -> None:
        """Cleanup resources and print statistics."""
        print("\n" + "=" * 60)
        print("Bot shutdown complete")
        print("=" * 60)

        if hasattr(self.controller, "stop_video_stream"):
            self.controller.stop_video_stream()

        elapsed = time.time() - self.stats["start_time"] if self.stats["start_time"] else 0.0
        total = max(self.stats["total_frames"], 1)
        print("\nStatistics:")
        print(f"  Final state: {self.state.value}")
        print(f"  Total frames processed: {self.stats['total_frames']}")
        print(f"  Settling wait frames: {self.stats['settled_wait_frames']}")
        print(f"  Valid frames: {self.stats['valid_frames']} ({self.stats['valid_frames']/total*100:.1f}%)")
        print(f"  Invalid frames: {self.stats['invalid_frames']} ({self.stats['invalid_frames']/total*100:.1f}%)")
        print(f"  Dead frames: {self.stats['dead_frames']} ({self.stats['dead_frames']/total*100:.1f}%)")
        print(f"  Moves executed: {self.stats['moves_executed']}")
        print(f"  UI actions executed: {self.stats['ui_actions_executed']}")
        print(f"  VLM fallback calls: {self.stats['vlm_calls']}")
        print(f"  Safety guard blocks: {self.stats['safety_blocks']}")
        print(f"  Runtime: {elapsed:.1f}s")
        print(f"  Moves per second: {self.stats['moves_executed']/max(elapsed, 0.1):.1f}")
        print("\n[System] Bot stopped gracefully")


def main() -> None:
    """Entry point for the bot."""
    parser = argparse.ArgumentParser(
        description="Automated match-three game bot with Phase 5 FSM & VLM fallback"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.json",
        help="Path to configuration file (default: config.json)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=10.0,
        help="Target frame rate (default: 10.0)",
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=["auto", "scrcpy", "adb"],
        default=None,
        help="Override device.stream_backend from config.json",
    )
    parser.add_argument(
        "--vlm",
        action="store_true",
        help="Force-enable System-2 VLM fallback for this run",
    )
    parser.add_argument(
        "--no-stabilizer",
        action="store_true",
        help="Disable FrameStabilizer settling gate and use fixed post_swipe_wait",
    )
    parser.add_argument(
        "--transport",
        type=str,
        choices=["adb", "http"],
        default=None,
        help="Override device.transport (adb or http wireless APK bridge)",
    )
    parser.add_argument(
        "--phone-ip",
        type=str,
        default=None,
        help="Override device.phone_ip when using --transport http",
    )
    parser.add_argument(
        "--http-port",
        type=int,
        default=None,
        help="Override device.http_port (default 8765)",
    )
    parser.add_argument(
        "--http-token",
        type=str,
        default=None,
        help="Override device.http_token pairing token",
    )

    args = parser.parse_args()
    if args.fps <= 0:
        parser.error("--fps must be greater than zero")

    try:
        cfg = load_config(args.config)
        if args.vlm:
            cfg["vlm"]["enabled"] = True
        if args.no_stabilizer:
            cfg["stabilizer"]["enabled"] = False
        if args.transport is not None:
            cfg["device"]["transport"] = args.transport
        if args.phone_ip is not None:
            cfg["device"]["phone_ip"] = args.phone_ip
        if args.http_port is not None:
            cfg["device"]["http_port"] = args.http_port
        if args.http_token is not None:
            cfg["device"]["http_token"] = args.http_token
        bot = BotLoop(config=cfg)
        bot.run(fps=args.fps, backend=args.backend)
    except Exception as e:
        print(f"[Fatal] Failed to start bot: {e}")
        traceback.print_exc()
        raise SystemExit(1)


if __name__ == "__main__":
    main()
