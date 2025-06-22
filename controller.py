from llm.model import load_llm
from llm.chains import conversation_chain, intent_classification_chain, conversation_with_content_chain
from llm.document_loader import DocumentLoader

from modules.response_module import Speak
from modules.speech_recognition_module import Listen
from utils import preprocess_response
from modules.discord_bot import DiscordBot

import yaml

with open("config.yaml", "r") as file:
    data = yaml.safe_load(file)


def run(mode="online", session_id="1"):
    print("Loading LLM...")
    model = load_llm()
    print("Loading intent classification model...")
    intent_classification_model = load_llm('roberta-intent')
    print("LLM Loading Successful...")
    llm_chain = conversation_chain(model)
    content_llm_chain = conversation_with_content_chain(model)
    is_awake = True

    document_me = data['document_paths']['me']
    vdb_me = data["document_paths"]["vdb_dir"]

    loader = DocumentLoader(directory_path=document_me, index_path=vdb_me)

    vector_store = loader.create_or_load_vector_store()
    
    if mode == 'online':
        while True:
            try:
                # query = Listen()
                query = input("User: ")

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

                    # Lower score = more similar
                    docs = vector_store.similarity_search_with_score(query, k=3)
                    content = ''

                    for doc, score in docs:
                        cosine_similarity = 1 - score  # Convert distance to similarity
                        print(f"Cosine Similarity: {cosine_similarity:.2f}")
                        print(doc.page_content)
                        if cosine_similarity > data['similarity_threshold']:
                            content += f"\n\n{doc.page_content}"

                    # Combine retrieved chunks into a single context string
                    context = "\n\n".join([doc.page_content for doc, _ in docs])
                    
                    response = content_llm_chain.invoke({"query": query, "content":context})
                    response = preprocess_response(response)
                    Speak(response)
                    # print("Karen : ", response)
                    
                    # Intent classification
                    intent = intent_classification_model(query)

                    print("Intent : ", intent)

            except Exception as e:
                print(f"Error: {e}")
    
    elif mode == 'chat':
        print("Starting Karen in Discord bot mode...")
        bot = DiscordBot() # Initialize the discord bot
        bot.run()
