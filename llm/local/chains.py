from langchain.schema.runnable import RunnableSequence, RunnablePassthrough
from langchain.memory import ConversationBufferWindowMemory
from langchain_core.chat_history import InMemoryChatMessageHistory

from llm.prompts import KarenPrompts

def get_session_history(session_id:str, store:dict={}) -> InMemoryChatMessageHistory:
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
        return store[session_id]
    
    memory = ConversationBufferWindowMemory(
        chat_memory=store[session_id],
        k=3,
        return_messages=True,
    )

    assert len(memory.memory_variables) == 1
    key = memory.memory_variables[0]
    messages = memory.load_memory_variables({})[key]
    store[session_id] = InMemoryChatMessageHistory(messages=messages)
    return store[session_id]

def conversation_chain(llm):

    # use a prompt template from prompts.py
    prompt_template_v2 = KarenPrompts().get_prompt_v2()

    # memory = ConversationBufferMemory(memory_key="memory")

    # chain = LLMChain(llm=llm, prompt=prompt_template_v1, memory=memory)

    chain = RunnableSequence(prompt_template_v2 | llm)
    return chain

def intent_classification_chain(llm):

    intent_recognition_template = KarenPrompts().get_intent_prompt_v1()
    chain = RunnableSequence(intent_recognition_template | llm | RunnablePassthrough())
    return chain

def conversation_with_content_chain(llm):

    conv_with_cont_prompt_template = KarenPrompts().get_content_prompt_v2()
    
    chain = RunnableSequence(conv_with_cont_prompt_template | llm | RunnablePassthrough()) # RunnablePassthrough() — simply passes its input directly to the output without any changes.
    return chain

def reminder_content_chain(llm):
    reminder_content_prompt_template = KarenPrompts().get_karen_reminder_extraction_prompt()
    chain = RunnableSequence(reminder_content_prompt_template | llm | RunnablePassthrough()) # RunnablePassthrough() — simply passes its input directly to the output without any changes.
    return chain

def intent_gate_chain(llm):
    intent_gate_prompt_template = KarenPrompts().get_intent_gate_prompt()
    chain = RunnableSequence(intent_gate_prompt_template | llm | RunnablePassthrough())
    return chain