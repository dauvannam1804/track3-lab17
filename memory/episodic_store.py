import json
import os
from datetime import datetime

class EpisodicMemory:
    def __init__(self):
        self.file_path = os.getenv("EPISODIC_LOG_PATH", "./episodic_memory.json")
        if not os.path.exists(self.file_path):
            with open(self.file_path, 'w', encoding='utf-8') as f:
                json.dump([], f)

    def add_episode(self, user_id: str, event_description: str):
        """Lưu lại một 'episode' quan trọng trong trải nghiệm người dùng."""
        episode = {
            "timestamp": datetime.now().isoformat(),
            "user_id": user_id,
            "event": event_description
        }
        
        with open(self.file_path, 'r+', encoding='utf-8') as f:
            data = json.load(f)
            data.append(episode)
            f.seek(0)
            json.dump(data, f, indent=4, ensure_ascii=False)
            f.truncate()

    def get_recent_episodes(self, user_id: str, limit: int = 5):
        """Lấy các episode gần nhất của user."""
        with open(self.file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            user_episodes = [e for e in data if e['user_id'] == user_id]
            return user_episodes[-limit:]
