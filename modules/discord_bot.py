import discord
from settings import SystemConfig
from modules.function_module import FunctionExecution
from karen import Karen, run

client = discord.Client(intents=discord.Intents.default())
chatbot = Karen(model_path='./saved_models/first_model_98_self-attention.pth')

@client.event
async def on_ready():
    print('Hello {0.user} !'.format(client))
    await client.change_presence(activity=discord.Game('_scan help'))

@client.event
async def on_message(message):
    # Ignore messages from the bot itself to prevent loops
    if message.author == client.user:
        return
        
    query = message.content
    message_author = message.author
    
    if query.lower() in ['exit', 'quit']:
        print("Exiting Karen...")
        await client.close()  # Close the bot gracefully
        return
    
    intent, functional = chatbot.predict_intent(query)
    response = chatbot.get_intent_response(intent)

    print(f"Karen : {response}")
    await message.channel.send(response)

    if intent == 'deactivate_bot_mode':
        await client.close()
        run(model_name='first_model_98_self-attention')
        return
    
    elif intent == 'switch_to_bot_mode':
        await message.channel.send("Already on Bot Mode")
        functional = False

    if functional:
        response_functional = FunctionExecution(intent)
        if response_functional is not None:
            await message.channel.send(response_functional)

def run_bot():
    client.run(SystemConfig.DISCORD_BOT_TOKEN) 