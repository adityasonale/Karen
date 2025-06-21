<<<<<<< HEAD
import argparse
from settings import *
from discordwebhook import Discord # type: ignore
from modules.discord_bot import DiscordBot
from controller import start_karen, update_dataset, train_model, run_discord_bot
from dotenv import load_dotenv

load_dotenv()

def main():

    parser = argparse.ArgumentParser(description="Karen AI Command Line Interface")
    parser.add_argument('action', choices=['update-dataset', 'train', 'online', 'bot-online'], help='Action to perform')
    parser.add_argument('--model', choices=['multi-head','self-attention'], help='Model type.')
    parser.add_argument('--model-name', type=str, help='Name of the model')
    parser.add_argument('--load-model', type=str, help='Path to the pre-trained model to load (optional)')

    args = parser.parse_args()

    if args.action == 'update-dataset':
        update_dataset()

    elif args.action == 'train':
        if args.model == 'multi-head':
            train_model(model_name=args.model_name,model_type='multi-head')
        elif args.model == 'self-attention':
            train_model(model_name=args.model_name, model_type='self-attention')
        else:
            train_model(model_name=args.model_name)
        discord = Discord(url=os.getenv('DISCORD_URL'))
        discord.post(content="Karen v2.1 Training Complete.")
        
    elif args.action == 'online':
        start_karen(model_name=args.load_model)

    elif args.action == 'bot-online':
        run_discord_bot(model_name=args.load_model)

    else:
        print("Invalid argument. Use 'update_dataset', 'train', or 'online'.")

if __name__ == "__main__":
    main()
=======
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
        choices=['online', 'chat'],
        default="online",
        help="Choose the mode to run Karen: 'online', 'chat' "
    )

    args = parser.parse_args()
    main(args.mode)
>>>>>>> v3-dev
