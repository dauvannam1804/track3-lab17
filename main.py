import os
from dotenv import load_dotenv
from agent import MultiMemoryAgent

# Load environment variables
load_dotenv()

def run_demo():
    agent = MultiMemoryAgent()
    user_id = "user_123"
    
    print("--- SESSION 1: Thiết lập sở thích ---")
    resp1 = agent.run(user_id, "Chào bạn, tôi là Nam. Tôi rất thích lập trình Python, nhưng tôi không thích Java chút nào.", thread_id="session_1")
    print(f"AI: {resp1}\n")

    print("--- SESSION 2: Kiểm tra khả năng nhớ Preferences (Proactive Suggestion) ---")
    # Giả lập session mới bằng cách dùng thread_id khác hoặc khởi tạo lại
    resp2 = agent.run(user_id, "Tôi muốn xây dựng một ứng dụng web đơn giản, bạn gợi ý dùng ngôn ngữ gì?", thread_id="session_2")
    print(f"AI: {resp2}\n")

    print("--- SESSION 3: Kiểm tra Episodic Memory (Recall confusion) ---")
    # Đầu tiên tạo một tình huống gây bối rối
    agent.run(user_id, "Tôi đang học về async/await trong Python nhưng thấy nó bối rối quá, không hiểu luồng chạy thế nào.", thread_id="session_3_part1")
    
    # Sau đó hỏi lại liên quan đến chủ đề đó trong tương lai
    resp3 = agent.run(user_id, "Hôm nay tôi muốn tiếp tục học về lập trình bất đồng bộ.", thread_id="session_3_part2")
    print(f"AI: {resp3}\n")

if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("LỖI: Vui lòng cấu hình OPENAI_API_KEY trong file .env")
    else:
        run_demo()
