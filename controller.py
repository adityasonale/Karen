from llm.model import load_llm
from llm.chains import conversation_chain, conversation_with_content_chain
from llm.document_loader import DocumentLoader

from modules.response_module import Speak
from modules.speech_recognition_module import Listen
from utils import preprocess_response
from modules.discord_bot import DiscordBot


from langgraph_module.builders import build_graph
from langgraph_module.nodes import initialize_nodes
from langgraph_module.state import GraphState

from api import create_karen_app

import uvicorn
import yaml

with open("config.yaml", "r") as file:
    data = yaml.safe_load(file)


def run(mode="online", session_id="1"):
    print("Loading LLM...")
    model = load_llm('distill-qwen')

    # print("Loading intent classification model...")
    # intent_classification_model = load_llm('roberta-intent')

    print("LLM Loading Successful...")

    conv_chain = conversation_chain(model)
    content_llm_chain = conversation_with_content_chain(model)
    is_awake = True

    chains = {
        'content_chain': content_llm_chain,
        'conversation_chain': conv_chain
    }

    document_me = data['document_paths']['me']
    vdb_me = data["document_paths"]["vdb_dir"]

    loader = DocumentLoader(directory_path=document_me, index_path=vdb_me)

    vector_store = loader.create_or_load_vector_store()

    # initialise nodes
    initialize_nodes(
        chains=chains,
        vstore=vector_store,
        threshold=data['similarity_threshold']
    )
    
    if mode == 'online':
        # Build graph
        graph = build_graph(prod=False)

        while True:
            try:
                query = Listen()
                # query = input("User: ")

                if query == "":
                    continue

                elif query.lower() in data['wakeup_commands']:
                    is_awake = True
                    Speak("Now awake!")
                    continue

                elif query.lower() in data['sleep_commands']:
                    is_awake = False
                    Speak("Going to sleep")

                # Exit condition
                elif is_awake and query.lower() in ['exit', 'quit']:
                    print("Exiting Karen...")
                    # Speak("Goodbye Sir...")
                    break
                
                # Generating Response
                if is_awake:
                    graph.invoke(
                        config={"thread_id": "session-001"},
                        input={"query": query}
                    )

            except Exception as e:
                print(f"Error: {e}")
    
    elif mode == 'chat':
        print("Starting Karen in Discord bot mode...")
        graph = build_graph(prod=False, mode='chat')
        bot = DiscordBot(graph) # Initialize the discord bot
        bot.run()

    elif mode == 'api':
        graph = build_graph(prod=False, mode='chat')
        app = create_karen_app(graph=graph)
        uvicorn.run(app, host="0.0.0.0", port=8000)
