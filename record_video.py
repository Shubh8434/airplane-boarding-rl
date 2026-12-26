"""Record a trained MaskablePPO agent boarding the plane to an MP4.

Runs headlessly (no desktop window needed) by rendering the pygame view to an
offscreen surface via the env's 'rgb_array' render mode.

Usage:
    python record_video.py
    python record_video.py --model MaskablePPO/best_model.zip --out media/boarding.mp4
"""
import argparse
import os

import gymnasium as gym
import imageio
import numpy as np
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.utils import get_action_masks

import aero_boarding  # noqa: F401 (registers aeroplane-boarding-v0)
from agent import NUM_OF_ROWS, SEATS_PER_ROWS, DEVICE


def record(model_name, out_path, fps=4, hold_last=8):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    env = gym.make(
        "aeroplane-boarding-v0",
        render_mode="rgb_array",
        num_of_rows=NUM_OF_ROWS,
        seats_per_rows=SEATS_PER_ROWS,
    )
    model = MaskablePPO.load(f"models/{model_name}", env=env, device=DEVICE)

    frames = []
    unwrapped = env.unwrapped
    obs, _ = env.reset()
    # reset() renders the initial empty plane; capture it.
    frames.append(unwrapped.render())

    total_reward = 0
    terminated = False
    while not terminated:
        action_masks = get_action_masks(env)
        action, _ = model.predict(obs, deterministic=True, action_masks=action_masks)
        # Each step may run several internal _move()s (especially the final
        # drain). The env records every one of those into frame_buffer.
        unwrapped.frame_buffer = []
        obs, reward, terminated, _, _ = env.step(action)
        total_reward += reward
        frames.extend(unwrapped.frame_buffer)

    env.close()

    # The window height changes as the aisle queue grows/shrinks, so frames
    # have different sizes. Pad every frame (top-left anchored) to the max
    # H x W so the video has a constant resolution.
    max_h = max(f.shape[0] for f in frames)
    max_w = max(f.shape[1] for f in frames)

    def pad(f):
        canvas = np.full((max_h, max_w, 3), 245, dtype=np.uint8)  # match bg colour
        canvas[: f.shape[0], : f.shape[1]] = f
        return canvas

    frames = [pad(f) for f in frames]

    # Hold the final frame so the finished plane is visible at the end.
    frames.extend([frames[-1]] * hold_last)

    # High-quality MP4: higher bitrate + yuv420p for broad player support.
    imageio.mimsave(
        out_path, frames, fps=fps, codec="libx264",
        quality=9, output_params=["-pix_fmt", "yuv420p"],
    )

    # Crisp GIF: our art is flat colours, so disable dithering (the main source
    # of the grainy look) via the pillow backend. GitHub autoplays GIFs inline.
    gif_path = os.path.splitext(out_path)[0] + ".gif"
    imageio.mimsave(
        gif_path, frames, format="GIF", fps=fps, loop=0,
        subrectangles=True,
    )

    print(f"Saved {len(frames)} frames | total reward: {total_reward}")
    print(f"  video: {out_path}")
    print(f"  gif:   {gif_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="MaskablePPO/best_model.zip")
    p.add_argument("--out", default="media/boarding_demo.mp4")
    p.add_argument("--fps", type=int, default=4)
    args = p.parse_args()
    record(args.model, args.out, fps=args.fps)
