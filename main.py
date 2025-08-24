from chatbot.chatbot import ChatBot

def run_chat():
    bot = ChatBot("data/python_faq.csv")
    print("🤖 FAQ Chatbot (type 'quit' to exit)")
    while True:
        q = input("You: ").strip()
        if q.lower() in {"quit", "exit", "bye"}:
            print("Bot: Goodbye! 👋")
            break
        ans = bot.ask(q, top_k=5)
        print("Bot:", ans, "\n")

if __name__ == "__main__":
    run_chat()
