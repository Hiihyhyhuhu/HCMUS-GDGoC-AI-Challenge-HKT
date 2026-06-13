import sys
import os
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

sys.stdout.reconfigure(encoding='utf-8')

import random
from tqdm import tqdm

from engine import BomberEnv, Player
from agent import (
    SimpleRuleAgent, TacticalRuleAgent, GeniusRuleAgent
)
from q_tabular_agent import TabularQAgent, calculate_custom_reward

def train_advanced():
    seed = 86 
    max_steps = 500
    # Tổng cộng 3500 episodes theo lộ trình của bạn
    num_episodes = 3500 
    
    env = BomberEnv(width=13, height=13, max_steps=max_steps, seed=seed)
    agent_id = 0
    agent = TabularQAgent(agent_id=agent_id)
    
    model_path = "ckpts/q_learning_model.pkl"
    if os.path.exists(model_path):
        agent.load(model_path)
        print(f"Tiếp tục train từ Q-Table: {len(agent.q_table)} trạng thái.")
    
    epsilon_min = 0.05
    epsilon_decay = 0.99
    
    # Khởi tạo đội ngũ đối thủ
    simple_bots = {1: SimpleRuleAgent(1), 2: SimpleRuleAgent(2), 3: SimpleRuleAgent(3)}
    tactical_bots = {1: TacticalRuleAgent(1), 2: TacticalRuleAgent(2), 3: TacticalRuleAgent(3)}
    genius_bots = {1: GeniusRuleAgent(1), 2: GeniusRuleAgent(2), 3: GeniusRuleAgent(3)}

    print("\n BẮT ĐẦU HUẤN LUYỆN CHIẾN THẦN (3500 EPISODES) ")
    
    with tqdm(total=num_episodes) as pbar:
        for ep in range(num_episodes):
            # Phase phân cấp
            if ep < 500:
                phase = "PHASE_1_SIMPLE"
                agent.epsilon = 0.5
                opponents = simple_bots
            elif ep < 1500:
                phase = "PHASE_2_TACTICAL"
                agent.epsilon = 0.3
                # 1 Tactical + 2 Simple
                opponents = {1: tactical_bots[1], 2: simple_bots[2], 3: simple_bots[3]}
            else:
                phase = "PHASE_3_GENIUS"
                agent.epsilon = 0.1
                # 1 Genius + 2 Tactical
                opponents = {1: genius_bots[1], 2: tactical_bots[2], 3: tactical_bots[3]}

            obs = env.reset(seed=random.randint(0, 100000))
            done = False
            total_reward = 0

            for step in range(max_steps):
                actions = [Player.STOP] * 4
                actions[agent_id] = agent.act(obs, epsilon=agent.epsilon)
                
                for pid in range(1, 4):
                    if obs["players"][pid][2]:
                        actions[pid] = opponents[pid].act(obs)

                next_obs, terminated, truncated = env.step(actions)
                done = terminated or truncated
                r = calculate_custom_reward(obs, next_obs, agent_id)
                total_reward += r
                agent.learn(obs, actions[agent_id], r, next_obs, done)
                obs = next_obs
                if done: break

            if ep % 20 == 0:  # In mỗi 20 trận để không làm chậm máy
                alive = bool(obs["players"][agent_id][2])
                print(
                    f"Episode={ep} | "
                    f"Alive={alive} | "
                    f"Reward={total_reward:.1f} | "
                    f"Q_States={len(agent.q_table)}"
                )

            agent.epsilon = max(epsilon_min, agent.epsilon * epsilon_decay)
            pbar.update(1)

    agent.save(model_path)
    print(f"\n Hoàn tất! Q-Table: {len(agent.q_table)} trạng thái.")

# ... (Phần code bên trên và hàm train_advanced() giữ nguyên) ...

def evaluate_agent(episodes=50):
    env = BomberEnv(width=13, height=13, max_steps=500) # Bỏ seed đi để map ra ngẫu nhiên thực sự
    agent = TabularQAgent(agent_id=0)
    agent.load("ckpts/q_learning_model.pkl")
    
    # Ép Epsilon về 0 TUYỆT ĐỐI: 100% Exploit, 0% Explore
    agent.epsilon = 0.0 
    
    # Khởi tạo đối thủ mạnh nhất
    genius_bots = {1: GeniusRuleAgent(1), 2: GeniusRuleAgent(2), 3: GeniusRuleAgent(3)}
    
    wins = 0
    print("\n--- BẮT ĐẦU BÀI KIỂM TRA ĐÁNH GIÁ (EPSILON = 0.0) ---")
    for ep in range(episodes):
        obs = env.reset()
        done = False
        while not done:
            actions = [Player.STOP] * 4
            actions[0] = agent.act(obs, epsilon=0.0) # Khai thác tối đa Q-Table
            
            for pid in range(1, 4):
                if obs["players"][pid][2]:
                    actions[pid] = genius_bots[pid].act(obs)
                    
            obs, terminated, truncated = env.step(actions)
            done = terminated or truncated
            
        alive = bool(obs["players"][0][2])
        if alive:
            wins += 1
        print(f"Trận {ep + 1}/{episodes}: Sống sót = {alive}")
            
    print(f"\nKết quả Test Nghiêm Túc: Sống sót {wins}/{episodes} trận trước 3 Genius Bot!")

if __name__ == "__main__":
    # Bạn có thể comment dòng train_advanced() lại nếu chỉ muốn chạy test mô hình đã lưu
    train_advanced() 
    
    # Chạy bài test 50 trận
    evaluate_agent(episodes=50)
