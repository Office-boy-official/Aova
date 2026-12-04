from transformers import pipeline

chatbot = pipeline("text-generation", model="microsoft/DialoGPT-medium")

print("Chatbot: Hello! I'm here to chat with you. Type 'exit' to end the conversation.")

while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        print("Chatbot: Goodbye!")
        break

    response = chatbot(user_input, max_new_tokens=30, num_return_sequences=1,
                       pad_token_id=50256, return_full_text=False)
    print("Chatbot:", response[0]['generated_text'])
