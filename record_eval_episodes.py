"""
将若干局「与 evaluate.py 相同环境设置」的对战录成视频。

复用 watch_agent.AgentViewer 的绘制与动画队列；每帧保存 PNG，若系统 PATH 中有 ffmpeg 则自动合成 H.264 MP4。

典型用法（与「无 freeze + scripted 移动15候选 + 射击默认1候选」、便于对照零胜率实验）：

    python record_eval_episodes.py --run-dir runs/ppo_from1m_vs_scripted_frozen_v2 \\
        --opponent-policy scripted --scripted-move-search-size 15 \\
        --scripted-attack-search-size 1 --seed 2000 --record-episodes 3 \\
        --output-dir recordings/zero_win_scripted15
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pygame

from watch_agent import AgentViewer


class RecordingViewer(AgentViewer):
    """在父类逻辑上增加：逐帧导出 PNG，局末调用 ffmpeg。"""

    def __init__(
        self,
        *,
        record_episodes: int,
        output_dir: Path,
        record_fps: int,
        **kwargs,
    ) -> None:
        self._recording = True
        self.record_episodes_target = int(record_episodes)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.record_fps = int(record_fps)
        self._ep_done_count = 0
        self._current_ep_dir: Path | None = None
        self._frame_in_ep = 0
        super().__init__(**kwargs)

    def reset_episode(self) -> None:
        self._current_ep_dir = self.output_dir / f"ep{self.episode_idx:03d}_seed{self.seed + self.episode_idx}"
        self._current_ep_dir.mkdir(parents=True, exist_ok=True)
        self._frame_in_ep = 0
        super().reset_episode()

    def _save_frame(self) -> None:
        if self._current_ep_dir is None:
            return
        path = self._current_ep_dir / f"f_{self._frame_in_ep:05d}.png"
        pygame.image.save(self.screen, str(path))
        self._frame_in_ep += 1

    def _encode_episode(self, ep_dir: Path, out_mp4: Path) -> None:
        pattern = ep_dir / "f_%05d.png"
        if not ep_dir.exists() or not any(ep_dir.glob("f_*.png")):
            print(f"[record] 无帧可编码，跳过: {ep_dir}")
            return
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            print(f"[record] 未找到 ffmpeg，已保留 PNG 序列: {ep_dir}")
            print("  可手动执行: ffmpeg -y -framerate {fps} -i {pat} -c:v libx264 -pix_fmt yuv420p out.mp4".format(
                fps=self.record_fps,
                pat=str(pattern).replace("\\", "/"),
            ))
            return
        cmd = [
            ffmpeg,
            "-y",
            "-framerate",
            str(self.record_fps),
            "-i",
            str(pattern),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(out_mp4),
        ]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print(f"[record] ffmpeg 失败 (code={r.returncode}): {r.stderr[:500]}")
        else:
            print(f"[record] 已写入 {out_mp4}")

    def _advance_after_episode(self) -> None:
        ep_dir = self._current_ep_dir
        if ep_dir is None:
            return
        tag = f"ep{self.episode_idx:03d}_seed{self.seed + self.episode_idx}"
        out_mp4 = self.output_dir / f"{tag}.mp4"
        self._encode_episode(ep_dir, out_mp4)
        self._ep_done_count += 1
        if self._ep_done_count >= self.record_episodes_target:
            pygame.quit()
            sys.exit(0)
        self.episode_idx += 1
        self.reset_episode()

    def run(self) -> None:
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.quit()
                if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    self.quit()

            now = time.time()
            if self.current_animation is not None or self.animation_queue or self.explosion_frames > 0:
                self.update_animation()
            elif not self.done and now - self.last_step_time >= self.step_delay:
                self.step_agent()
                self.last_step_time = now
            elif self.done:
                if (
                    self.current_animation is None
                    and not self.animation_queue
                    and self.explosion_frames <= 0
                ):
                    self._advance_after_episode()
                    continue

            self.draw()
            self._save_frame()
            self.clock.tick(self.record_fps)


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="录制若干局 PPO vs 对手（与 evaluate 环境一致）为 PNG/MP4。")
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="若未指定 --run-dir 则使用此 zip。",
    )
    parser.add_argument("--seed", type=int, default=2000, help="与 evaluate 一致：第 k 局 reset(seed + k)。")
    parser.add_argument("--record-episodes", type=int, default=3, help="录制局数。")
    parser.add_argument("--output-dir", type=Path, required=True, help="输出目录（PNG 子目录 + MP4）。")
    parser.add_argument("--record-fps", type=int, default=30, help="写入视频的帧率（亦为 pygame tick 上限）。")
    parser.add_argument("--step-delay", type=float, default=0.0, help="步间等待秒数；录屏建议 0。")
    parser.add_argument(
        "--blue-policy",
        choices=["ppo", "random"],
        default="ppo",
        help="Blue agent policy: 'ppo' loads the trained model, 'random' samples random actions.",
    )
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument(
        "--opponent-policy",
        default="scripted",
        choices=["random", "scripted", "selfplay"],
    )
    parser.add_argument("--opponent-randomness", type=float, default=0.0)
    parser.add_argument("--scripted-move-search-size", type=int, default=15)
    parser.add_argument("--scripted-attack-search-size", type=int, default=1)
    parser.add_argument("--freeze-attack-model", type=Path, default=None)
    parser.add_argument("--swap-sides", action="store_true")
    parser.add_argument("--opponent-moves-first", action="store_true")
    parser.add_argument("--show-projectile-blockers", action="store_true")
    args = parser.parse_args()

    if args.blue_policy == "random":
        model_path = None
    elif args.run_dir is not None:
        model_path = args.run_dir / "models" / "ppo_jump_tactics_duel.zip"
    elif args.model_path is not None:
        model_path = args.model_path
    else:
        model_path = project_dir / "models" / "ppo_jump_tactics_duel.zip"

    from env import FULL_STAGE, SHOOTING_SCENARIO_MIXED, LONG_RANGE_DIRECTION_RANDOM

    RecordingViewer(
        model_path=model_path,
        step_delay=args.step_delay,
        seed=args.seed,
        stochastic=args.stochastic,
        opponent_policy=args.opponent_policy,
        opponent_randomness=args.opponent_randomness,
        training_stage=FULL_STAGE,
        shooting_scenario=SHOOTING_SCENARIO_MIXED,
        long_range_ratio=0.0,
        long_range_direction=LONG_RANGE_DIRECTION_RANDOM,
        show_projectile_blockers=args.show_projectile_blockers,
        auto_episodes=1,
        freeze_attack_model=args.freeze_attack_model,
        swap_sides=args.swap_sides,
        opponent_moves_first=args.opponent_moves_first,
        scripted_move_search_size=args.scripted_move_search_size,
        scripted_attack_search_size=args.scripted_attack_search_size,
        blue_policy=args.blue_policy,
        record_episodes=args.record_episodes,
        output_dir=args.output_dir,
        record_fps=args.record_fps,
    ).run()


if __name__ == "__main__":
    main()
