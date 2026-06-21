from collections import deque

class ConversationManager:

    def __init__(self, window_size=5):

        self.messages = []

        self.recent_window = deque(
            maxlen=window_size
        )

        self.summary = ""


    # ======================================
    # ADD MESSAGE
    # ======================================

    def add_message(self, role, content):

        message = {
            "role": role,
            "content": content
        }

        self.messages.append(message)

        self.recent_window.append(message)


    # ======================================
    # FULL CHAT HISTORY
    # ======================================

    def get_messages(self):

        return self.messages


    # ======================================
    # RECENT WINDOW
    # ======================================

    def get_recent_context(self):

        formatted_messages = []

        for msg in self.recent_window:

            formatted_messages.append(
                f"{msg['role']}: {msg['content']}"
            )

        return "\n".join(formatted_messages)


    # ======================================
    # SUMMARY MEMORY
    # ======================================

    def get_summary(self):

        return self.summary


    def update_summary(self, summary_text):

        self.summary = summary_text