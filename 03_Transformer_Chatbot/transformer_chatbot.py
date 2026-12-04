"""
Aim: Creating a chatbot using advanced techniques like transformer models.
"""

from transformers import pipeline


def main() -> None:
    chatbot = pipeline("text-generation", model="microsoft/DialoGPT-medium")
    eos_token_id = chatbot.tokenizer.eos_token_id

    print("Chatbot: Hello! I'm here to chat with you. Type 'exit' to end the conversation.")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nChatbot: Goodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in {"exit", "quit"}:
            print("Chatbot: Goodbye!")
            break

        response = chatbot(
            user_input,
            max_new_tokens=50,
            num_return_sequences=1,
            pad_token_id=eos_token_id,
            truncation=True,
        )
        reply = response[0]["generated_text"]
        if reply.startswith(user_input):
            reply = reply[len(user_input):].strip()
        print("Chatbot:", reply if reply else "...")


if __name__ == "__main__":
    main()
