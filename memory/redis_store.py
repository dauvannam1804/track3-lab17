import redis
import json
import os

class RedisLongTermMemory:
    def __init__(self):
        self.client = redis.Redis(
            host=os.getenv("REDIS_HOST", "localhost"),
            port=int(os.getenv("REDIS_PORT", 6379)),
            db=int(os.getenv("REDIS_DB", 0)),
            decode_responses=True
        )

    def set_user_preference(self, user_id: str, key: str, value: str):
        """Lưu sở thích người dùng. VD: 'language_preference': 'Python'"""
        self.client.hset(f"user:{user_id}:prefs", key, value)

    def get_user_preferences(self, user_id: str):
        """Lấy toàn bộ sở thích người dùng."""
        return self.client.hgetall(f"user:{user_id}:prefs")

    def update_preferences_from_text(self, user_id: str, text: str):
        """Giả lập logic trích xuất preference từ text (thực tế nên dùng LLM)."""
        # Logic đơn giản để minh họa Lab:
        if "thích python" in text.lower():
            self.set_user_preference(user_id, "coding_language", "Python")
        if "không thích java" in text.lower():
            self.set_user_preference(user_id, "disliked_language", "Java")
