from app.memory import ConversationMemory, SessionMemoryStore


def test_memory_records_turns_in_order():
    memory = ConversationMemory(window=5)
    memory.add_user_message("What is RAG?")
    memory.add_ai_message("Retrieval-Augmented Generation.")
    messages = memory.as_messages()
    assert messages[0].content == "What is RAG?"
    assert messages[1].content == "Retrieval-Augmented Generation."


def test_memory_window_evicts_oldest_turns():
    memory = ConversationMemory(window=2)
    for i in range(5):
        memory.add_user_message(f"q{i}")
        memory.add_ai_message(f"a{i}")
    # window=2 -> maxlen=4 messages retained
    assert len(memory) == 4
    contents = [m.content for m in memory.as_messages()]
    assert contents == ["q3", "a3", "q4", "a4"]


def test_session_store_isolates_sessions():
    store = SessionMemoryStore(window=3)
    mem_a = store.get("session-a")
    mem_b = store.get("session-b")
    mem_a.add_user_message("hello from a")
    assert len(mem_b) == 0
    assert len(mem_a) == 1


def test_session_store_reset():
    store = SessionMemoryStore()
    mem = store.get("s1")
    mem.add_user_message("hi")
    store.reset("s1")
    assert len(store.get("s1")) == 0
