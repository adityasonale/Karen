from controller import run
import argparse

def main(mode):
    # print("Starting Karen... (type 'exit' to quit)")
    print("💻 Initializing system... Please hold on.")
    run(mode)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Karen in Online mode or discord mode")
    parser.add_argument(
        "--mode",
        type=str,
        choices=['online', 'chat', 'api'],
        default="online",
        help="Choose the mode to run Karen: 'online', 'chat' "
    )

    args = parser.parse_args()
    main(args.mode)
