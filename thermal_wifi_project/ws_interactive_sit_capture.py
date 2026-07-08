#!/usr/bin/env python3
"""Interactive capture menu for thermal action and fall-detection experiments."""

import argparse
from types import SimpleNamespace

from ws_thermal_capture import DEFAULT_OUTPUT, capture_sequence
from ws_thermal_net import DEFAULT_PORT


ACTIONS = {
    "1": {
        "label": "empty",
        "title": "empty background",
        "note": "empty top-down background",
        "prompt": "Leave the scene empty.",
    },
    "2": {
        "label": "stand",
        "title": "static standing",
        "note": "standing still",
        "prompt": "Stand still in the target area for the whole clip.",
    },
    "3": {
        "label": "sit_down",
        "title": "sit-down",
        "note": "standing to sitting, mixed fast and slow speeds",
        "prompt": "Start standing, then sit down after capture begins. Mix fast and slow speeds across samples.",
    },
    "4": {
        "label": "sitting",
        "title": "static sitting",
        "note": "sitting still",
        "prompt": "Sit still in the target area for the whole clip.",
    },
    "5": {
        "label": "walk",
        "title": "walking / normal motion",
        "note": "normal walking or repositioning motion",
        "prompt": "Walk normally through or inside the target area.",
    },
    "6": {
        "label": "lie_down",
        "title": "intentional lie-down",
        "note": "controlled standing/sitting to lying down, not a fall",
        "prompt": "Lie down intentionally and smoothly after capture begins.",
    },
    "7": {
        "label": "lying",
        "title": "static lying",
        "note": "lying still",
        "prompt": "Lie still in the target area for the whole clip.",
    },
    "8": {
        "label": "fall",
        "title": "fall event",
        "note": "controlled fall-like transition to ground",
        "prompt": "Use a mat and a safe controlled motion. Start upright, then fall after capture begins.",
    },
    "9": {
        "label": "post_fall",
        "title": "post-fall stillness",
        "note": "lying still after a fall-like event",
        "prompt": "Start already lying on the ground as if after a fall, then remain still.",
    },
}

ACTION_ORDER = ["1", "2", "3", "4", "5", "6", "7", "8", "9"]


def build_capture_args(args, label, note):
    return SimpleNamespace(
        label=label,
        host=args.host,
        port=args.port,
        mode=args.mode,
        output=args.output,
        seconds=args.seconds,
        fps=args.fps,
        delay=args.delay,
        connect_timeout=args.connect_timeout,
        frame_timeout=args.frame_timeout,
        warmup_frames=args.warmup_frames,
        preview_every=args.preview_every,
        drain=args.drain,
        no_start=args.no_start,
        no_stop=args.no_stop,
        person_id=args.person_id,
        distance_m=args.distance_m,
        angle=args.angle,
        room=args.room,
        note=note,
        verbose=args.verbose,
    )


def print_menu(args):
    print("")
    print("Thermal action capture menu")
    print(f"host={args.host}:{args.port} seconds={args.seconds} fps={args.fps} delay={args.delay}s")
    for key in ACTION_ORDER:
        item = ACTIONS[key]
        print(f"  {key}. {item['title']} -> {item['label']}")
    print("  c. custom label")
    print("  q. quit")


def prompt(msg):
    return input(msg).strip()


def run_action(args, label, note, prompt_text):
    print("")
    print(prompt_text)
    print(f"After you press ENTER, capture starts after {args.delay:.1f}s.")
    answer = prompt("Ready? ")
    if answer.lower() == "q":
        return False

    for idx in range(args.count):
        if args.count > 1:
            print("")
            print(f"sample {idx + 1}/{args.count} for {label}")
            answer = prompt("Press ENTER for this sample, s to skip, q to quit: ")
            if answer.lower() == "q":
                return False
            if answer.lower() == "s":
                print("skipped")
                continue

        capture_args = build_capture_args(args, label, note)
        capture_sequence(capture_args)

    return True


def main():
    parser = argparse.ArgumentParser(description="Prompted capture for thermal action data.")
    parser.add_argument("--host", required=True, help="thermal module IP address")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--mode", choices=["auto", "gfra", "raw_u16"], default="auto")
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--delay", type=float, default=3.0)
    parser.add_argument("--count", type=int, default=1, help="samples to collect after each menu choice")
    parser.add_argument("--connect-timeout", type=float, default=5.0)
    parser.add_argument("--frame-timeout", type=float, default=3.0)
    parser.add_argument("--warmup-frames", type=int, default=8)
    parser.add_argument("--preview-every", type=int, default=8)
    parser.add_argument("--drain", action="store_true")
    parser.add_argument("--no-start", action="store_true")
    parser.add_argument("--no-stop", action="store_true")
    parser.add_argument("--person-id", default="")
    parser.add_argument("--distance-m", type=float, default=0.0)
    parser.add_argument("--angle", default="top_down_2.4m")
    parser.add_argument("--room", default="lab")
    parser.add_argument("--note-prefix", default="")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    if args.count <= 0:
        raise SystemExit("--count must be positive")
    if args.fps <= 0:
        raise SystemExit("--fps must be positive")
    if args.seconds <= 0:
        raise SystemExit("--seconds must be positive")

    while True:
        print_menu(args)
        choice = prompt("Select: ").lower()
        if choice == "q":
            print("quit")
            return

        if choice == "c":
            label = prompt("custom label: ")
            if not label:
                print("empty label ignored")
                continue
            note = prompt("note: ")
            prompt_text = f"Prepare custom action: {label}"
        elif choice in ACTIONS:
            item = ACTIONS[choice]
            label = item["label"]
            note = item["note"]
            prompt_text = item["prompt"]
        else:
            print("unknown choice")
            continue

        if args.note_prefix:
            note = f"{args.note_prefix}; {note}"

        if not run_action(args, label, note, prompt_text):
            print("quit")
            return


if __name__ == "__main__":
    main()
