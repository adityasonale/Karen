import argparse
from core.container import AppContainer
from core.ecosystem import start_ecosystem
from settings import CONFIG
from utils.logger import get_logger

logger = get_logger(__name__)

def main(mode):
    logger.info("Initializing system... Please hold on.")
    start_ecosystem(CONFIG.get("ecosystem", []))
    container = AppContainer(CONFIG, mode=mode)
    container.init_mcp()
    container.build()

    if mode == 'online':
        from interface.cli.cli_controller import CLIInterface
        cli_interface = CLIInterface(container)
        cli_interface.run()

    elif mode == 'chat':
        from interface.discord.bot import DiscordBot
        discord_bot = DiscordBot(container)
        discord_bot.run()

    elif mode == 'api':
        from interface.api.server import APIInterface
        server = APIInterface(container)
        server.run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="online -- cli, chat -- discord mode, api -- server")
    parser.add_argument(
        "--mode",
        type=str,
        choices=['online', 'chat', 'api'],
        default="online",
        help="Choose the mode to run Karen: 'online', 'chat' "
    )

    args = parser.parse_args()
    main(args.mode)
